"""
evaluation/eval_utils.py — shared infrastructure for all RQ evaluation scripts.

Provides runtime constants, shared file paths, JSON helpers, T4 oracle wrapper,
seed library builder, parameterised runtime builder, metric extractors, and
the _PureBOPolicy baseline.  All RQ scripts import from here; none import from
each other or from the legacy study* files.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------

_HERE = Path(__file__).parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT / "src"))

from planing_hull_agent.agent.policy import PolicyDecision
from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
from planing_hull_agent.agent.registry import RegistryConfig, ToolRegistry
from planing_hull_agent.agent.runtime import DeterministicRuntime
from planing_hull_agent.agent.weighted_policy import WeightedToolPolicy
from planing_hull_agent.data_loader import load_state_from_processed
from planing_hull_agent.memory.case_library import CaseLibrary
from planing_hull_agent.state import DesignConfig, Observation
from planing_hull_agent.tools.t1_case_retrieval import retrieve_cases
from planing_hull_agent.tools.t2_savitsky import estimate as _savitsky_estimate
from planing_hull_agent.tools.t2_openplaning import estimate_openplaning as _op_estimate
from planing_hull_agent.tools.t3_bo_assistant import suggest
from planing_hull_agent.tools.t4_orca3d_oracle import query_oracle
from planing_hull_agent.tools.t5_reflection import reflect

# ---------------------------------------------------------------------------
# Shared experiment constants
# ---------------------------------------------------------------------------

SPEED_KN:             float = 30.0
DISPLACEMENT_KG:      float = 7000.0
BEAM_M:               float = 3.4
RHO_KG_M3:            float = 997.56
LCG_M:                float = 3.571
VCG_M:                float = 0.708
LOA_M:                float = 11.9
KAPPA:                float = 0.5
EARLY_STOP_PATIENCE:  int   = 2
MAX_STEPS:            int   = 60

# Speeds that form the historical reference database (T1 context, resistance stripped).
# Excludes 45 kn (test target — oracle leakage) and 34 kn (only 2 angles — too sparse).
DATABASE_SPEEDS: set[float] = {26.0, 28.0, 30.0, 32.0}

# Speeds used to seed the case library for T1 long-term memory — same as DATABASE_SPEEDS.
DEFAULT_SEED_SPEEDS: set[float] = {26.0, 28.0, 30.0, 32.0}

# ---------------------------------------------------------------------------
# Shared file paths
# ---------------------------------------------------------------------------

_DEADRISE_CSV   = _ROOT / "data" / "processed" / "Deadrise_study_clean_4.csv"
_LITERATURE_CSV = _ROOT / "data" / "processed" / "literature_benchmark.csv"
_METRICS_DIR    = _ROOT / "experiments" / "metrics"
_TRACES_DIR     = _ROOT / "experiments" / "traces"
_FIGS_DIR       = _ROOT / "figs"

# ---------------------------------------------------------------------------
# Display metadata (used across multiple RQ scripts)
# ---------------------------------------------------------------------------

METHOD_LABELS: dict[str, str] = {
    "exhaustive":        "Exhaustive sweep",
    "pure-bo":           "Pure BO",
    "weighted-memory":   "Weighted agent",
    "real-llm-memory":   "LLM-guided agent",
    # Legacy cold-start keys — kept for backward compatibility with study* scripts
    "weighted":          "Weighted (cold)",
    "real-llm":          "Real-LLM (cold)",
    "weighted-cold":     "Weighted (cold)",
    "real-llm-cold":     "Real-LLM (cold)",
}

METHOD_COLORS: dict[str, str] = {
    "exhaustive":        "#7f7f7f",
    "pure-bo":           "#ff7f0e",
    "weighted-memory":   "#1f77b4",
    "real-llm-memory":   "#d62728",
    # Legacy cold-start keys
    "weighted":          "#aec7e8",
    "real-llm":          "#ffb6b6",
    "weighted-cold":     "#aec7e8",
    "real-llm-cold":     "#ffb6b6",
}

METHOD_LINESTYLES: dict[str, str] = {
    "exhaustive":        "--",
    "pure-bo":           "-",
    "weighted":          "-",
    "weighted-memory":   "-",
    "real-llm":          "-",
    "real-llm-memory":   "-",
}

# ---------------------------------------------------------------------------
# JSON serialiser
# ---------------------------------------------------------------------------

def _safe_serialize(obj):
    """
    Return a JSON-serializable form of obj.

    1. If already serializable, return as-is.
    2. Recurse into dicts/lists so only leaf values that fail get coerced.
    3. Try float() for numpy scalars.
    4. Fall back to repr().
    """
    try:
        json.dumps(obj)
        return obj
    except (TypeError, ValueError):
        pass
    if isinstance(obj, dict):
        return {str(k): _safe_serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_serialize(v) for v in obj]
    try:
        return float(obj)
    except (TypeError, ValueError):
        return repr(obj)


# ---------------------------------------------------------------------------
# T4 wrapper — records Observation in state on success
# ---------------------------------------------------------------------------

def _t4_with_obs(state, *, deadrise_deg: float, speed_kn: float, **kwargs) -> dict:
    result = query_oracle(state, deadrise_deg=deadrise_deg, speed_kn=speed_kn, **kwargs)
    if result.get("status") == "ok":
        obs = Observation(
            iteration    = state.current_iteration + 1,
            deadrise_deg = result["deadrise_deg"],
            speed_kn     = result["speed_kn"],
            resistance   = result["resistance_N"],
            trim_deg     = result.get("trim_deg"),
            heave        = result.get("heave_m"),
            tool_name    = "t4_orca3d_oracle",
            status       = "ok",
        )
        state.add_observation(obs)
    return result


# ---------------------------------------------------------------------------
# Seed library builder
# ---------------------------------------------------------------------------

def build_seed_library(tmp_path: Path, seed_speeds: set[float], tag: str = "seed") -> Path:
    """
    Build a CaseLibrary CSV containing only the given speed campaigns.

    Each speed is written as a separate campaign so campaign_id is distinct,
    enabling cross-speed similarity scoring in the campaign prior.
    Records with None resistance are excluded.

    Parameters
    ----------
    tmp_path   : writable scratch directory
    seed_speeds: set of speed values (kn) to include
    tag        : short label used in the CSV filename

    Returns
    -------
    Path to the newly written library CSV.
    """
    state_all = load_state_from_processed(
        deadrise_csv=_DEADRISE_CSV,
        design_brief="Seed: historical campaigns.",
    )

    by_speed: dict[float, list] = defaultdict(list)
    for r in state_all.oracle_records:
        if r.speed_kn in seed_speeds and r.resistance is not None:
            by_speed[r.speed_kn].append(r)

    lib_path = tmp_path / f"library_{tag}.csv"
    total_written = 0

    for speed, records in sorted(by_speed.items()):
        observations = [
            Observation(
                iteration    = i,
                deadrise_deg = r.deadrise_deg,
                speed_kn     = r.speed_kn,
                resistance   = r.resistance,
                trim_deg     = r.trim_deg,
                heave        = r.heave,
                tool_name    = "t4_orca3d_oracle",
                status       = "ok",
            )
            for i, r in enumerate(records)
        ]
        n = CaseLibrary.append(
            path            = lib_path,
            observations    = observations,
            displacement_kg = DISPLACEMENT_KG,
            beam_m          = BEAM_M,
            speed_kn        = speed,
            lcg_m           = LCG_M,
            vcg_m           = VCG_M,
            loa_m           = LOA_M,
        )
        total_written += n

    print(
        f"  [library/{tag}] {total_written} records across "
        f"{len(by_speed)} campaign(s) (speeds: {sorted(by_speed.keys())})"
    )
    return lib_path


# ---------------------------------------------------------------------------
# Pure-BO policy (T3 → T4 only; no T1/T2/T5)
# ---------------------------------------------------------------------------

class _PureBOPolicy:
    """
    Minimal Bayesian Optimisation policy: T3 → T4 only.

    The seed is injected via RegistryConfig.random_state and propagated
    to every internal T3 dispatch automatically.  No T1 case retrieval,
    no T2 physics prior, no T5 reflection.
    """

    def next_action(self, registry: ToolRegistry) -> PolicyDecision:
        state  = registry.state
        config = registry.config

        if not state.unevaluated_angles():
            return PolicyDecision(
                tool_name="", args={},
                reason="Pure BO: all candidates evaluated.",
            )

        response = registry.dispatch("t3_bo_assistant", {"speed_kn": config.speed_kn})

        if response.get("status") == "complete":
            return PolicyDecision(
                tool_name="", args={},
                reason="Pure BO: T3 search space exhausted.",
            )
        if response.get("status") != "ok":
            return PolicyDecision(
                tool_name="", args={},
                reason=f"Pure BO: T3 error — {response.get('message', 'unknown')}",
            )

        suggestion = response.get("suggestion", {})
        deg        = suggestion.get("deadrise_deg")
        t3_reason  = suggestion.get("reason", "BO suggestion")

        return PolicyDecision(
            tool_name="t4_orca3d_oracle",
            args={"deadrise_deg": deg, "speed_kn": config.speed_kn},
            reason=f"Pure BO: T3 suggests {deg}° ({t3_reason})",
        )


# ---------------------------------------------------------------------------
# Runtime builder
# ---------------------------------------------------------------------------

def build_runtime(
    policy_name:     str,
    seed_library:    Path | None,
    speed_kn:        float | None = None,
    database_speeds: set[float] | None = None,
    **policy_kwargs,
) -> DeterministicRuntime:
    """
    Wire a fully-configured DeterministicRuntime for the given policy.

    Parameters
    ----------
    policy_name     : "exhaustive", "pure-bo", "weighted", or "real-llm"
    seed_library    : path to a CaseLibrary CSV, or None for cold-start
    speed_kn        : override the target speed (defaults to SPEED_KN)
    database_speeds : override the historical reference speeds (defaults to DATABASE_SPEEDS)
    **policy_kwargs : forwarded to RealLLMPolicy
    """
    _speed   = speed_kn        if speed_kn        is not None else SPEED_KN
    _db_spds = database_speeds if database_speeds is not None else DATABASE_SPEEDS

    state = load_state_from_processed(
        deadrise_csv    = _DEADRISE_CSV,
        literature_csv  = _LITERATURE_CSV,
        design_brief    = "Minimise resistance at target speed.",
        database_speeds = _db_spds,
        test_speed_kn   = _speed,
    )

    if seed_library is not None:
        for r in CaseLibrary.load(seed_library):
            state.add_case(r)

    design = DesignConfig(
        displacement_kg = DISPLACEMENT_KG,
        beam_m          = BEAM_M,
        rho_kg_m3       = RHO_KG_M3,
        lcg_m           = LCG_M,
        vcg_m           = VCG_M,
        loa_m           = LOA_M,
    )
    config = RegistryConfig(
        speed_kn            = _speed,
        design              = design,
        kappa               = KAPPA,
        early_stop_patience = EARLY_STOP_PATIENCE,
    )

    registry = ToolRegistry(state=state, config=config)
    registry.register("t1_case_retrieval", retrieve_cases)
    registry.register("t2_savitsky",       lambda s, **kw: _savitsky_estimate(**kw))
    registry.register("t2_openplaning",    lambda s, **kw: _op_estimate(**kw))
    registry.register("t3_bo_assistant",   suggest)
    registry.register("t4_orca3d_oracle",  _t4_with_obs)
    registry.register("t5_reflection",     reflect)

    if policy_name == "pure-bo":
        policy = _PureBOPolicy()
    elif policy_name == "weighted":
        policy = WeightedToolPolicy(use_literature_prior=False)
    elif policy_name == "real-llm":
        policy = RealLLMPolicy(**policy_kwargs)
    else:
        raise ValueError(f"Unknown policy: {policy_name!r}")

    return DeterministicRuntime(registry=registry, policy=policy, max_steps=MAX_STEPS)


# ---------------------------------------------------------------------------
# Metric extractors
# ---------------------------------------------------------------------------

def extract_agent_metrics(runtime: DeterministicRuntime, result) -> dict:
    """Extract per-run summary metrics from a completed DeterministicRuntime."""
    state = runtime.registry.state
    oracle_calls = sum(
        1 for s in result.steps
        if s.tool_name == "t4_orca3d_oracle" and s.result_status == "ok"
    )
    best = state.best_observation()
    selected_sequence = [
        s.args.get("deadrise_deg")
        for s in result.steps
        if s.tool_name == "t4_orca3d_oracle" and s.result_status == "ok"
    ]
    return {
        "oracle_calls":      oracle_calls,
        "best_deadrise":     best.deadrise_deg if best else None,
        "best_resistance":   best.resistance   if best else None,
        "best_trim_deg":     best.trim_deg     if best else None,
        "best_heave_m":      best.heave        if best else None,
        "stopping_reason":   result.termination_reason,
        "selected_sequence": selected_sequence,
    }


def build_convergence_trace(result, state) -> list[dict]:
    """Build oracle-call convergence rows from a completed RuntimeResult."""
    rows: list[dict] = []
    best_so_far: float | None = None
    oracle_idx = 0
    for step in result.steps:
        if step.tool_name == "t4_orca3d_oracle" and step.result_status == "ok":
            oracle_idx += 1
            deadrise = step.args.get("deadrise_deg")
            obs = min(
                (o for o in state.observations
                 if o.deadrise_deg == deadrise and o.resistance is not None),
                key=lambda o: o.resistance,
                default=None,
            )
            resistance = obs.resistance if obs else None
            if resistance is not None:
                best_so_far = (
                    min(best_so_far, resistance) if best_so_far is not None else resistance
                )
            rows.append({
                "oracle_call":  oracle_idx,
                "deadrise_deg": deadrise,
                "resistance":   resistance,
                "best_so_far":  best_so_far,
            })
    return rows


def build_steps_trace(result) -> list[dict]:
    """Serialise RuntimeStep records into a JSON-safe list."""
    rows = []
    for step in result.steps:
        rows.append({
            "index":                   step.step_index,
            "tool_name":               step.tool_name,
            "result_status":           step.result_status,
            "args":                    _safe_serialize(step.args),
            "reason":                  step.reason,
            "result_payload":          _safe_serialize(step.result_payload),
            "episodic_memory_excerpt": step.episodic_memory_excerpt,
        })
    return rows


def calls_to_best(convergence_trace: list[dict], best_resistance: float | None) -> int | None:
    """Return the oracle_call index at which best_resistance was first reached."""
    if best_resistance is None:
        return None
    for row in convergence_trace:
        if row["best_so_far"] == best_resistance:
            return row["oracle_call"]
    return None


def stats(values: list) -> tuple[float, float]:
    """Return (mean, std) for a list of numbers, ignoring None and NaN."""
    import math
    nums = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not nums:
        return float("nan"), float("nan")
    mu = sum(nums) / len(nums)
    sigma = (sum((v - mu) ** 2 for v in nums) / len(nums)) ** 0.5
    return mu, sigma
