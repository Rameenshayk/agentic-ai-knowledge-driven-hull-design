"""
evaluation/study1_search_efficiency.py — Study 1: Search efficiency comparison.

Runs 4 experiment conditions:
    {weighted, real-llm} × {cold-start, memory-assisted}

Each condition optimises deadrise angle at 28 kn on the standard ORCA3D dataset.
Memory-assisted runs seed the case library with all non-target-speed ORCA campaigns
(26, 28, and 32 kn — 34 kn excluded as sparse; 30 kn excluded to prevent oracle
leakage), giving T1 a richer long-term memory across multiple operating speeds.

Outputs
-------
experiments/metrics/study1_search_efficiency.csv  — per-run summary metrics
experiments/traces/study1_{policy}_{memory}.json  — full step-by-step traces
figs/study1_convergence.png                       — best resistance vs oracle call
figs/study1_sequence.png                          — deadrise angle selected vs oracle call
figs/study1_oracle_to_best.png                    — total oracle calls to reach best result

Usage
-----
    python evaluation/study1_search_efficiency.py

Requires: numpy, scikit-learn, matplotlib (already pinned in project deps).
No LLM calls for 'weighted'; 'real-llm' requires IDUN_* env vars and will
fall back to WeightedToolPolicy on any API failure.
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Path bootstrap — make the package importable without editable install
# ---------------------------------------------------------------------------

_HERE = Path(__file__).parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from planing_hull_agent.data_loader import load_state_from_processed
from planing_hull_agent.state import DesignConfig, Observation
from planing_hull_agent.agent.weighted_policy import WeightedToolPolicy
from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
from planing_hull_agent.agent.registry import RegistryConfig, ToolRegistry
from planing_hull_agent.agent.runtime import DeterministicRuntime
from planing_hull_agent.memory.case_library import CaseLibrary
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
MAX_STEPS         = 50

# Paths (all relative to _ROOT)
_DEADRISE_CSV  = _ROOT / "data" / "processed" / "deadrise_study_clean_new.csv"
_LITERATURE_CSV = _ROOT / "data" / "processed" / "literature_benchmark.csv"
_METRICS_DIR   = _ROOT / "experiments" / "metrics"
_TRACES_DIR    = _ROOT / "experiments" / "traces"
_FIGS_DIR      = _ROOT / "figs"
_METRICS_CSV   = _METRICS_DIR / "study1_search_efficiency.csv"

# Matplotlib style
_POLICY_COLORS = {
    "weighted":           "#1f77b4",
    "weighted-memory":    "#aec7e8",
    "real-llm":           "#d62728",
    "real-llm-memory":    "#ffb6b6",
}
_POLICY_LABELS = {
    "weighted":           "Weighted (cold)",
    "weighted-memory":    "Weighted (memory)",
    "real-llm":           "Real-LLM (cold)",
    "real-llm-memory":    "Real-LLM (memory)",
}


# ---------------------------------------------------------------------------
# Safe JSON serialiser
# ---------------------------------------------------------------------------

def _safe_serialize(obj):
    """
    Return a JSON-serializable form of *obj*.

    Strategy (in order):
    1. If the object serialises cleanly, return it as-is.
    2. Recurse into dicts and lists so only leaf values that fail get coerced.
    3. Try float() to handle numpy scalars (common in GP / BO payloads).
    4. Fall back to repr() so nothing is silently dropped.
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
        return float(obj)          # numpy.float32/64, etc.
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

# Speeds included in the seed library.
# Excludes the target speed (30 kn) to prevent oracle leakage, and 34 kn
# because its coverage is too sparse (only 2 angles) to be informative.
_SEED_SPEEDS: set[float] = {26.0, 28.0, 32.0}


def _build_seed_library(tmp_path: Path) -> Path:
    """
    Construct a temporary case library CSV from all non-target-speed ORCA campaigns.

    Included speeds: 26, 28, 32 kn.
    Excluded speeds: 30 kn (target — oracle leakage), 34 kn (too sparse).

    Each speed is written as a separate campaign so it gets its own campaign_id,
    enabling the campaign-similarity prior to distinguish near-target from
    far-from-target historical data.  Only records with non-None resistance
    are written.
    """
    state_all = load_state_from_processed(
        deadrise_csv=_DEADRISE_CSV,
        design_brief="Seed: historical campaigns.",
    )

    from collections import defaultdict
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

    print(f"[study1] seed library: {total_written} records across "
          f"{len(by_speed)} campaigns (speeds: {sorted(by_speed)})")
    return lib_path


# ---------------------------------------------------------------------------
# Runtime builder
# ---------------------------------------------------------------------------

def _build_runtime(policy_name: str, seed_library: Path | None) -> DeterministicRuntime:
    """Wire a fully-configured DeterministicRuntime for one experiment condition."""
    state = load_state_from_processed(
        deadrise_csv    = _DEADRISE_CSV,
        literature_csv  = _LITERATURE_CSV,
        design_brief    = "Minimise resistance at target speed.",
    )

    if seed_library is not None:
        lib_records = CaseLibrary.load(seed_library)
        for r in lib_records:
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

    if policy_name == "weighted":
        policy = WeightedToolPolicy(use_literature_prior=False)
    elif policy_name == "real-llm":
        policy = RealLLMPolicy()
    else:
        raise ValueError(f"Unknown policy: {policy_name!r}")

    return DeterministicRuntime(registry=registry, policy=policy, max_steps=MAX_STEPS)


# ---------------------------------------------------------------------------
# Metrics extraction
# ---------------------------------------------------------------------------

def _extract_metrics(runtime: DeterministicRuntime, result) -> dict:
    """Extract per-run metrics from a completed RuntimeResult."""
    state = runtime.registry.state

    # Oracle calls: T4 steps with status "ok"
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
            "index":          step.step_index,
            "tool_name":      step.tool_name,
            "result_status":  step.result_status,
            "args":           _safe_serialize(step.args),
            "reason":         step.reason,
            "result_payload": _safe_serialize(step.result_payload),
        })
    return rows


def _convergence_trace(runtime: DeterministicRuntime, result) -> list[dict]:
    """
    Return a list of {oracle_call_index, deadrise_deg, best_resistance_so_far}
    for every successful T4 evaluation in order.
    """
    rows = []
    best_so_far: float | None = None
    oracle_idx = 0
    for step in result.steps:
        if step.tool_name == "t4_orca3d_oracle" and step.result_status == "ok":
            oracle_idx += 1
            deadrise = step.args.get("deadrise_deg")
            obs = min(
                (o for o in runtime.registry.state.observations
                 if o.deadrise_deg == deadrise and o.resistance is not None),
                key=lambda o: o.resistance,
                default=None,
            )
            resistance = obs.resistance if obs else None
            if resistance is not None:
                best_so_far = min(best_so_far, resistance) if best_so_far is not None else resistance
            rows.append({
                "oracle_call":       oracle_idx,
                "deadrise_deg":      deadrise,
                "resistance":        resistance,
                "best_so_far":       best_so_far,
            })
    return rows


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------

def run_study() -> None:
    _METRICS_DIR.mkdir(parents=True, exist_ok=True)
    _TRACES_DIR.mkdir(parents=True, exist_ok=True)
    _FIGS_DIR.mkdir(parents=True, exist_ok=True)

    conditions = [
        ("weighted",  False),
        ("weighted",  True),
        ("real-llm",  False),
        ("real-llm",  True),
    ]

    all_metrics: list[dict] = []
    all_traces:  dict[str, list[dict]] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        seed_lib = _build_seed_library(Path(tmpdir))
        print(f"[study1] seed library written to {seed_lib}")

        for policy_name, memory_enabled in conditions:
            label = f"{policy_name}-{'memory' if memory_enabled else 'cold'}"
            print(f"\n[study1] running condition: {label}")

            runtime = _build_runtime(
                policy_name  = policy_name,
                seed_library = seed_lib if memory_enabled else None,
            )

            result = runtime.run()

            metrics = _extract_metrics(runtime, result)
            metrics["policy"]         = policy_name
            metrics["memory_enabled"] = memory_enabled
            metrics["label"]          = label
            all_metrics.append(metrics)

            trace = _convergence_trace(runtime, result)
            steps_trace = _build_steps_trace(result)
            all_traces[label] = trace

            trace_path = _TRACES_DIR / f"study1_{label}.json"
            with trace_path.open("w") as fh:
                json.dump({
                    "policy":         policy_name,
                    "memory_enabled": memory_enabled,
                    "status":         result.status,
                    "total_steps":    result.total_steps,
                    "oracle_calls":   metrics["oracle_calls"],
                    "best_deadrise":  metrics["best_deadrise"],
                    "best_resistance":metrics["best_resistance"],
                    "best_trim_deg":  metrics["best_trim_deg"],
                    "best_heave_m":   metrics["best_heave_m"],
                    "stopping_reason":metrics["stopping_reason"],
                    "selected_sequence":      metrics["selected_sequence"],
                    "hydrodynamic_assessment": runtime.registry.state.hydrodynamic_assessment(),
                    "convergence_trace":       trace,
                    "steps":                   steps_trace,
                }, fh, indent=2)
            print(f"  → oracle_calls={metrics['oracle_calls']} "
                  f"best={metrics['best_deadrise']}° "
                  f"R={metrics['best_resistance']:.1f} N "
                  f"trim={metrics['best_trim_deg']} "
                  f"heave={metrics['best_heave_m']} "
                  f"stop={result.status}")

    # -----------------------------------------------------------------------
    # Save CSV metrics
    # -----------------------------------------------------------------------
    csv_fields = [
        "label", "policy", "memory_enabled",
        "oracle_calls", "best_deadrise", "best_resistance",
        "best_trim_deg", "best_heave_m",
        "stopping_reason", "selected_sequence",
    ]
    with _METRICS_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for row in all_metrics:
            row_out = dict(row)
            row_out["selected_sequence"] = json.dumps(row_out["selected_sequence"])
            writer.writerow(row_out)
    print(f"\n[study1] metrics saved to {_METRICS_CSV}")

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    _plot_convergence(all_traces, all_metrics)
    _plot_sequence(all_traces, all_metrics)
    _plot_oracle_to_best(all_metrics)
    print(f"[study1] plots saved to {_FIGS_DIR}")


# ---------------------------------------------------------------------------
# Plot 1 — Best resistance vs oracle call
# ---------------------------------------------------------------------------

def _plot_convergence(traces: dict, metrics: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    for m in metrics:
        label = m["label"]
        trace = traces.get(label, [])
        if not trace:
            continue
        xs = [t["oracle_call"] for t in trace]
        ys = [t["best_so_far"] for t in trace]
        color     = _POLICY_COLORS.get(label, "#888888")
        disp_label = _POLICY_LABELS.get(label, label)
        ax.step(xs, ys, where="post", color=color, label=disp_label, linewidth=2)
        ax.scatter([xs[-1]], [ys[-1]], color=color, zorder=5, s=60)

    ax.set_xlabel("Oracle calls (T4 evaluations)")
    ax.set_ylabel("Best resistance so far (N)")
    ax.set_title("Study 1 — Convergence: best resistance vs oracle calls")
    ax.legend(framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(_FIGS_DIR / "study1_convergence.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plot 2 — Deadrise angle selected vs oracle call
# ---------------------------------------------------------------------------

def _plot_sequence(traces: dict, metrics: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    for m in metrics:
        label = m["label"]
        trace = traces.get(label, [])
        if not trace:
            continue
        xs = [t["oracle_call"]  for t in trace]
        ys = [t["deadrise_deg"] for t in trace]
        color      = _POLICY_COLORS.get(label, "#888888")
        disp_label = _POLICY_LABELS.get(label, label)
        ax.plot(xs, ys, marker="o", color=color, label=disp_label,
                linewidth=1.5, markersize=6)

    ax.set_xlabel("Oracle call index")
    ax.set_ylabel("Deadrise angle selected (°)")
    ax.set_title("Study 1 — Exploration sequence: deadrise angle vs oracle call")
    ax.legend(framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(_FIGS_DIR / "study1_sequence.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plot 3 — Oracle calls to best result (bar chart)
# ---------------------------------------------------------------------------

def _plot_oracle_to_best(metrics: list[dict]) -> None:
    """
    For each condition, find the oracle call index at which the eventual
    best resistance was first reached, then plot as a grouped bar chart.
    """
    from pathlib import Path as _Path

    labels:      list[str]   = []
    calls_total: list[int]   = []
    calls_to_best: list[int] = []

    for m in metrics:
        label     = m["label"]
        seq       = m["selected_sequence"]
        best_r    = m["best_resistance"]
        total     = m["oracle_calls"]

        # Load trace to find when best was first hit
        trace_path = _TRACES_DIR / f"study1_{label}.json"
        first_best_call = total  # default: last call
        if trace_path.exists():
            with trace_path.open() as fh:
                data = json.load(fh)
            for row in data.get("convergence_trace", []):
                if row["best_so_far"] == best_r:
                    first_best_call = row["oracle_call"]
                    break

        labels.append(_POLICY_LABELS.get(label, label))
        calls_total.append(total)
        calls_to_best.append(first_best_call)

    x        = range(len(labels))
    width    = 0.35
    colors_t = ["#aec7e8", "#aec7e8", "#ffb6b6", "#ffb6b6"]
    colors_b = ["#1f77b4", "#5ba3d9", "#d62728", "#e87070"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars_t = ax.bar([i - width / 2 for i in x], calls_total,
                    width, label="Total oracle calls", color=colors_t)
    bars_b = ax.bar([i + width / 2 for i in x], calls_to_best,
                    width, label="Calls to reach best", color=colors_b)

    for bar, val in zip(bars_t, calls_total):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                str(val), ha="center", va="bottom", fontsize=9)
    for bar, val in zip(bars_b, calls_to_best):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                str(val), ha="center", va="bottom", fontsize=9)

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Oracle calls (T4 evaluations)")
    ax.set_title("Study 1 — Oracle calls: total vs calls to reach best result")
    ax.legend(framealpha=0.9)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(_FIGS_DIR / "study1_oracle_to_best.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_study()
