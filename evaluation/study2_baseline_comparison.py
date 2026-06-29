"""
evaluation/study2_baseline_comparison.py — Study 2: Baseline comparison.

Compares four methods on the same 30 kn deadrise optimisation task:

  1. Exhaustive sweep   — reference only (evaluates every candidate in order)
  2. Pure BO            — T3 Bayesian Optimisation, no T1/T2/LLM
  3. Weighted policy    — deterministic T1+T2+T3 combination
  4. Real-LLM agent     — proposed method; falls back gracefully if IDUN unavailable

For weighted and real-LLM the case library is seeded with 26, 28, and 32 kn
campaigns (same hull geometry, non-target speeds) to give T1 cross-speed memory.
34 kn is excluded (sparse: only 2 angles).  30 kn is excluded to prevent
target-speed oracle leakage.  Pure BO and exhaustive sweep receive no memory.

Outputs
-------
experiments/metrics/study2_baseline_comparison.csv
experiments/traces/study2_<method>.json
figs/study2_convergence.png   — best resistance vs oracle call
figs/study2_sequence.png      — deadrise angle selected vs oracle call
figs/study2_calls_to_best.png — bar chart: oracle calls to first reach global best

Usage
-----
    python evaluation/study2_baseline_comparison.py

Requires: numpy, scikit-learn, matplotlib.
Real-LLM requires IDUN_BASE_URL, IDUN_MODEL, IDUN_API_KEY env vars; absent
vars trigger a transparent fallback to WeightedToolPolicy (recorded in trace).
"""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------

_HERE = Path(__file__).parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
# Experiment parameters
# ---------------------------------------------------------------------------

SPEED_KN          = 30.0
DISPLACEMENT_KG   = 7000.0
BEAM_M            = 3.4
RHO_KG_M3         = 997.56
LCG_M             = 3.571
VCG_M             = 0.708
LOA_M             = 11.9
KAPPA             = 0.5
EARLY_STOP_PATIENCE = 2
MAX_STEPS         = 60

# Seed library: non-target speeds only; 34 kn excluded (too sparse).
_SEED_SPEEDS: set[float] = {26.0, 28.0, 32.0}

# Paths
_DEADRISE_CSV  = _ROOT / "data" / "processed" / "deadrise_study_clean_new.csv"
_LITERATURE_CSV = _ROOT / "data" / "processed" / "literature_benchmark.csv"
_METRICS_DIR   = _ROOT / "experiments" / "metrics"
_TRACES_DIR    = _ROOT / "experiments" / "traces"
_FIGS_DIR      = _ROOT / "figs"
_METRICS_CSV   = _METRICS_DIR / "study2_baseline_comparison.csv"

# Display labels and colours (exhaustive is dashed grey — reference, not optimizer)
_METHOD_KEYS = ["exhaustive", "pure-bo", "weighted", "real-llm"]

_METHOD_LABELS = {
    "exhaustive": "Reference exhaustive sweep",
    "pure-bo":    "Pure BO",
    "weighted":   "Weighted policy",
    "real-llm":   "Real-LLM agent",
}
_METHOD_COLORS = {
    "exhaustive": "#7f7f7f",
    "pure-bo":    "#ff7f0e",
    "weighted":   "#1f77b4",
    "real-llm":   "#d62728",
}
_METHOD_LINESTYLES = {
    "exhaustive": "--",
    "pure-bo":    "-",
    "weighted":   "-",
    "real-llm":   "-",
}


# ---------------------------------------------------------------------------
# Safe JSON serialiser
# ---------------------------------------------------------------------------

def _safe_serialize(obj):
    """
    Return a JSON-serializable form of *obj*.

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

def _build_seed_library(tmp_path: Path) -> Path:
    """
    Build a case library from all non-target-speed ORCA campaigns.

    Included: 26, 28, 32 kn (same hull, non-target speeds).
    Excluded: 30 kn (target — oracle leakage), 34 kn (only 2 angles — too sparse).
    Each speed is written as a separate campaign so campaign_id is distinct,
    enabling cross-speed similarity scoring in the campaign prior.
    """
    state_all = load_state_from_processed(
        deadrise_csv=_DEADRISE_CSV,
        design_brief="Seed: historical campaigns.",
    )

    by_speed: dict[float, list] = defaultdict(list)
    for r in state_all.oracle_records:
        if r.speed_kn in _SEED_SPEEDS and r.resistance is not None:
            by_speed[r.speed_kn].append(r)

    lib_path = tmp_path / "seed_library.csv"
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

    print(f"[study2] seed library: {total_written} records across "
          f"{len(by_speed)} campaigns (speeds: {sorted(by_speed)})")
    return lib_path


# ---------------------------------------------------------------------------
# Pure-BO policy — T3 → T4 only, no T1 / T2 / T5
# ---------------------------------------------------------------------------

class _PureBOPolicy:
    """
    Minimal Bayesian Optimisation policy.

    Each step: ask T3 for the next candidate → dispatch T4 to evaluate it.
    No T1 case retrieval, no T2 physics prior, no T5 reflection.
    Termination via the runtime's local-confidence stopping rule or when
    T3 reports the search space is exhausted.
    """

    def next_action(self, registry: ToolRegistry) -> PolicyDecision:
        state  = registry.state
        config = registry.config

        if not state.unevaluated_angles():
            return PolicyDecision(
                tool_name="",
                args={},
                reason="Pure BO: all candidates evaluated.",
            )

        response = registry.dispatch("t3_bo_assistant", {"speed_kn": config.speed_kn})

        if response.get("status") == "complete":
            return PolicyDecision(
                tool_name="",
                args={},
                reason="Pure BO: T3 reports search space exhausted.",
            )
        if response.get("status") != "ok":
            return PolicyDecision(
                tool_name="",
                args={},
                reason=f"Pure BO: T3 error — {response.get('message', 'unknown')}",
            )

        suggestion = response.get("suggestion", {})
        deg       = suggestion.get("deadrise_deg")
        t3_reason = suggestion.get("reason", "BO suggestion")

        return PolicyDecision(
            tool_name="t4_orca3d_oracle",
            args={"deadrise_deg": deg, "speed_kn": config.speed_kn},
            reason=f"Pure BO: T3 suggests {deg}° ({t3_reason})",
        )


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _calls_to_best(convergence_trace: list[dict], best_resistance: float | None) -> int | None:
    """Return the oracle_call index at which best_resistance was first reached."""
    if best_resistance is None:
        return None
    for row in convergence_trace:
        if row["best_so_far"] == best_resistance:
            return row["oracle_call"]
    return None


def _build_convergence_trace_from_steps(result, state) -> list[dict]:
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


def _build_steps_trace(result) -> list[dict]:
    """
    Serialize RuntimeStep records into a JSON-safe list.

    result_payload is taken directly from RuntimeStep.result_payload,
    which is populated by the runtime loop and always corresponds to the
    exact tool result for that step.
    """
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


def _extract_agent_metrics(runtime: DeterministicRuntime, result) -> dict:
    """Extract standard metrics from a completed agent runtime run."""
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


# ---------------------------------------------------------------------------
# Runtime builder (for pure-bo / weighted / real-llm)
# ---------------------------------------------------------------------------

def _build_runtime(policy_name: str, seed_library: Path | None) -> DeterministicRuntime:
    """Wire a fully-configured DeterministicRuntime for the given policy."""
    state = load_state_from_processed(
        deadrise_csv    = _DEADRISE_CSV,
        literature_csv  = _LITERATURE_CSV,
        design_brief    = "Minimise resistance at target speed.",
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
        speed_kn            = SPEED_KN,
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
        policy = RealLLMPolicy()
    else:
        raise ValueError(f"Unknown policy: {policy_name!r}")

    return DeterministicRuntime(registry=registry, policy=policy, max_steps=MAX_STEPS)


# ---------------------------------------------------------------------------
# Method runners
# ---------------------------------------------------------------------------

def run_exhaustive() -> tuple[dict, dict]:
    """
    Evaluate every 30 kn candidate in sorted deadrise order.

    This is a reference sweep, not an optimiser — it always uses the maximum
    possible oracle budget and serves as the ground-truth global optimum.
    No case library.  No early stopping.
    """
    state = load_state_from_processed(
        deadrise_csv=_DEADRISE_CSV,
        design_brief="Exhaustive reference sweep.",
    )

    sorted_candidates = sorted(state.candidate_angles)
    selected_sequence: list[float] = []
    convergence_rows:  list[dict]  = []
    step_details:      list[dict]  = []
    best_so_far: float | None = None
    oracle_idx = 0

    for angle in sorted_candidates:
        result = _t4_with_obs(state, deadrise_deg=angle, speed_kn=SPEED_KN)
        if result.get("status") != "ok":
            step_details.append({
                "index":          oracle_idx,
                "tool_name":      "t4_orca3d_oracle",
                "result_status":  result.get("status", "unknown"),
                "args":           _safe_serialize({"deadrise_deg": angle, "speed_kn": SPEED_KN}),
                "reason":         "exhaustive sweep",
                "result_payload": _safe_serialize(result),
            })
            continue

        oracle_idx += 1
        resistance = result.get("resistance_N")
        selected_sequence.append(angle)

        if resistance is not None:
            best_so_far = (
                min(best_so_far, resistance) if best_so_far is not None else resistance
            )

        convergence_rows.append({
            "oracle_call":  oracle_idx,
            "deadrise_deg": angle,
            "resistance":   resistance,
            "best_so_far":  best_so_far,
        })
        step_details.append({
            "index":          oracle_idx - 1,
            "tool_name":      "t4_orca3d_oracle",
            "result_status":  "ok",
            "args":           _safe_serialize({"deadrise_deg": angle, "speed_kn": SPEED_KN}),
            "reason":         "exhaustive sweep",
            "result_payload": _safe_serialize(result),
        })

    best = state.best_observation()
    best_resistance = best.resistance if best else None
    ctb = _calls_to_best(convergence_rows, best_resistance)

    metrics = {
        "method":            "exhaustive",
        "label":             _METHOD_LABELS["exhaustive"],
        "selected_sequence": selected_sequence,
        "best_deadrise":     best.deadrise_deg if best else None,
        "best_resistance":   best_resistance,
        "best_trim_deg":     best.trim_deg     if best else None,
        "best_heave_m":      best.heave        if best else None,
        "oracle_calls":      oracle_idx,
        "calls_to_best":     ctb,
        "stopping_reason":   "all candidates evaluated (exhaustive sweep)",
        "fallback":          False,
    }
    trace = {
        "method":            "exhaustive",
        "label":             _METHOD_LABELS["exhaustive"],
        "status":            "complete",
        "total_steps":       oracle_idx,
        "oracle_calls":      oracle_idx,
        "best_deadrise":     metrics["best_deadrise"],
        "best_resistance":   metrics["best_resistance"],
        "best_trim_deg":     metrics["best_trim_deg"],
        "best_heave_m":      metrics["best_heave_m"],
        "stopping_reason":   metrics["stopping_reason"],
        "selected_sequence": selected_sequence,
        "hydrodynamic_assessment": state.hydrodynamic_assessment(),
        "convergence_trace": convergence_rows,
        "steps":             step_details,
        "fallback":          False,
    }
    return metrics, trace


def run_agent(
    policy_name: str,
    seed_library: Path | None = None,
) -> tuple[dict, dict]:
    """
    Run a DeterministicRuntime-based method (pure-bo, weighted, or real-llm).

    Intercepts registry.dispatch to capture full result payloads for every step.
    For real-llm, detects whether the LLM fell back to WeightedToolPolicy by
    scanning step reasons for the "[LLM fallback" marker.
    """
    runtime = _build_runtime(policy_name, seed_library)

    result = runtime.run()

    # Detect LLM fallback (reason string carries "[LLM fallback" marker)
    fallback_used = (
        policy_name == "real-llm"
        and any("[LLM fallback" in s.reason for s in result.steps)
    )
    idun_missing = (
        policy_name == "real-llm"
        and not (os.environ.get("IDUN_BASE_URL") and os.environ.get("IDUN_API_KEY"))
    )

    m = _extract_agent_metrics(runtime, result)
    conv_trace  = _build_convergence_trace_from_steps(result, runtime.registry.state)
    steps_trace = _build_steps_trace(result)
    ctb = _calls_to_best(conv_trace, m["best_resistance"])

    metrics = {
        "method":            policy_name,
        "label":             _METHOD_LABELS[policy_name],
        "selected_sequence": m["selected_sequence"],
        "best_deadrise":     m["best_deadrise"],
        "best_resistance":   m["best_resistance"],
        "best_trim_deg":     m["best_trim_deg"],
        "best_heave_m":      m["best_heave_m"],
        "oracle_calls":      m["oracle_calls"],
        "calls_to_best":     ctb,
        "stopping_reason":   m["stopping_reason"],
        "fallback":          fallback_used or idun_missing,
    }
    trace = {
        "method":            policy_name,
        "label":             _METHOD_LABELS[policy_name],
        "status":            result.status,
        "total_steps":       result.total_steps,
        "oracle_calls":      m["oracle_calls"],
        "best_deadrise":     m["best_deadrise"],
        "best_resistance":   m["best_resistance"],
        "best_trim_deg":     m["best_trim_deg"],
        "best_heave_m":      m["best_heave_m"],
        "stopping_reason":   m["stopping_reason"],
        "selected_sequence": m["selected_sequence"],
        "hydrodynamic_assessment": runtime.registry.state.hydrodynamic_assessment(),
        "convergence_trace": conv_trace,
        "steps":             steps_trace,
        "fallback":          metrics["fallback"],
        "idun_env_missing":  idun_missing,
    }
    return metrics, trace


# ---------------------------------------------------------------------------
# Main study loop
# ---------------------------------------------------------------------------

def run_study() -> None:
    _METRICS_DIR.mkdir(parents=True, exist_ok=True)
    _TRACES_DIR.mkdir(parents=True, exist_ok=True)
    _FIGS_DIR.mkdir(parents=True, exist_ok=True)

    all_metrics: list[dict] = []
    all_conv_traces: dict[str, list[dict]] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        seed_lib = _build_seed_library(Path(tmpdir))

        for method in _METHOD_KEYS:
            print(f"\n[study2] running method: {_METHOD_LABELS[method]}")

            if method == "exhaustive":
                metrics, trace = run_exhaustive()
            elif method == "pure-bo":
                metrics, trace = run_agent("pure-bo", seed_library=None)
            elif method == "weighted":
                metrics, trace = run_agent("weighted", seed_library=seed_lib)
            elif method == "real-llm":
                metrics, trace = run_agent("real-llm", seed_library=seed_lib)
            else:
                raise ValueError(f"Unknown method: {method!r}")

            all_metrics.append(metrics)
            all_conv_traces[method] = trace["convergence_trace"]

            trace_path = _TRACES_DIR / f"study2_{method}.json"
            with trace_path.open("w") as fh:
                json.dump(trace, fh, indent=2)

            fb_note = " [fallback]" if metrics.get("fallback") else ""
            print(
                f"  → oracle_calls={metrics['oracle_calls']} "
                f"calls_to_best={metrics['calls_to_best']} "
                f"best={metrics['best_deadrise']}° "
                f"R={metrics['best_resistance']:.1f} N "
                f"trim={metrics['best_trim_deg']} "
                f"heave={metrics['best_heave_m']} "
                f"stop={trace.get('status', 'n/a')}{fb_note}"
            )

    # -----------------------------------------------------------------------
    # Save CSV
    # -----------------------------------------------------------------------
    csv_fields = [
        "method", "label", "oracle_calls", "calls_to_best",
        "best_deadrise", "best_resistance", "best_trim_deg", "best_heave_m",
        "stopping_reason", "fallback", "selected_sequence",
    ]
    with _METRICS_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for row in all_metrics:
            out = dict(row)
            out["selected_sequence"] = json.dumps(out["selected_sequence"])
            writer.writerow(out)
    print(f"\n[study2] metrics saved to {_METRICS_CSV}")

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    _plot_convergence(all_conv_traces)
    _plot_sequence(all_conv_traces)
    _plot_calls_to_best(all_metrics)
    print(f"[study2] plots saved to {_FIGS_DIR}")


# ---------------------------------------------------------------------------
# Plot 1 — Best resistance vs oracle call
# ---------------------------------------------------------------------------

def _plot_convergence(traces: dict[str, list[dict]]) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))

    for method in _METHOD_KEYS:
        rows = traces.get(method, [])
        if not rows:
            continue
        xs = [r["oracle_call"] for r in rows]
        ys = [r["best_so_far"] for r in rows]
        color  = _METHOD_COLORS[method]
        ls     = _METHOD_LINESTYLES[method]
        label  = _METHOD_LABELS[method]
        lw     = 1.5 if method == "exhaustive" else 2.0
        ax.step(xs, ys, where="post", color=color, linestyle=ls,
                linewidth=lw, label=label)
        ax.scatter([xs[-1]], [ys[-1]], color=color, zorder=5, s=55)

    ax.set_xlabel("Oracle calls (T4 evaluations)")
    ax.set_ylabel("Best resistance so far (N)")
    ax.set_title("Study 2 — Convergence: best resistance vs oracle calls")
    ax.legend(framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(_FIGS_DIR / "study2_convergence.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plot 2 — Deadrise angle selected vs oracle call
# ---------------------------------------------------------------------------

def _plot_sequence(traces: dict[str, list[dict]]) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))

    for method in _METHOD_KEYS:
        rows = traces.get(method, [])
        if not rows:
            continue
        xs = [r["oracle_call"]  for r in rows]
        ys = [r["deadrise_deg"] for r in rows]
        color = _METHOD_COLORS[method]
        ls    = _METHOD_LINESTYLES[method]
        label = _METHOD_LABELS[method]
        ms    = 4 if method == "exhaustive" else 6
        ax.plot(xs, ys, marker="o", color=color, linestyle=ls,
                linewidth=1.5, markersize=ms, label=label)

    ax.set_xlabel("Oracle call index")
    ax.set_ylabel("Deadrise angle selected (°)")
    ax.set_title("Study 2 — Exploration sequence: deadrise angle vs oracle call")
    ax.legend(framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(_FIGS_DIR / "study2_sequence.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plot 3 — Oracle calls to best result (bar chart)
# ---------------------------------------------------------------------------

def _plot_calls_to_best(all_metrics: list[dict]) -> None:
    """
    Grouped bar chart: total oracle calls vs calls needed to first reach the best.

    The exhaustive sweep is included as a reference bar (grey, dashed outline).
    """
    labels:        list[str] = []
    totals:        list[int] = []
    to_best:       list[int] = []
    bar_colors_t:  list[str] = []
    bar_colors_b:  list[str] = []

    method_order = {m: i for i, m in enumerate(_METHOD_KEYS)}
    sorted_metrics = sorted(all_metrics, key=lambda m: method_order.get(m["method"], 99))

    for m in sorted_metrics:
        labels.append(_METHOD_LABELS.get(m["method"], m["method"]))
        totals.append(m["oracle_calls"] or 0)
        to_best.append(m["calls_to_best"] or 0)
        base = _METHOD_COLORS.get(m["method"], "#888888")
        bar_colors_t.append(base + "55")   # lighter fill for total
        bar_colors_b.append(base)

    x     = list(range(len(labels)))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars_t = ax.bar(
        [i - width / 2 for i in x], totals, width,
        color=bar_colors_t, edgecolor=bar_colors_b, linewidth=1.2,
        label="Total oracle calls",
    )
    bars_b = ax.bar(
        [i + width / 2 for i in x], to_best, width,
        color=bar_colors_b, label="Calls to reach best",
    )

    for bar, val in zip(bars_t, totals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.15,
            str(val), ha="center", va="bottom", fontsize=9,
        )
    for bar, val in zip(bars_b, to_best):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.15,
            str(val), ha="center", va="bottom", fontsize=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Oracle calls (T4 evaluations)")
    ax.set_title("Study 2 — Oracle calls: total vs calls to first reach best")
    ax.legend(framealpha=0.9)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(_FIGS_DIR / "study2_calls_to_best.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_study()
