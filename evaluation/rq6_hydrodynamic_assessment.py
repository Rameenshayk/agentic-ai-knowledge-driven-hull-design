"""
evaluation/rq6_hydrodynamic_assessment.py

RQ6: When does the resistance optimum differ from the hydrodynamic recommendation,
     and how do trim/heave thresholds drive that divergence?

For each completed run, `state.hydrodynamic_assessment()` is recorded at:
  - every oracle call (evolution trace), and
  - end of run (final summary)

Conditions: {weighted-memory, real-llm-memory} × N_SEEDS seeds.
Uses the full seed library (26/28/32 kn).

The hydrodynamic recommendation diverges from the resistance optimum only when
BOTH trim AND heave of the resistance-best exceed population-derived thresholds
simultaneously (AND condition).

Outputs
-------
experiments/metrics/rq6_hydrodynamic_assessment.csv   — per-run final assessment
experiments/metrics/rq6_hydro_evolution.csv            — per-(run × oracle_call) assessment
figs/rq6_hydrodynamic_recommendation.pdf              — scatter: optimum vs recommendation

Usage
-----
    python evaluation/rq6_hydrodynamic_assessment.py
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_utils import (
    _t4_with_obs, build_seed_library, build_runtime,
    build_convergence_trace, build_steps_trace, calls_to_best,
    _METRICS_DIR, _TRACES_DIR, _FIGS_DIR,
)
from planing_hull_agent.agent.registry import ToolRegistry

# ---------------------------------------------------------------------------
# RQ6-specific constants — 30 kn target, independent of eval_utils.SPEED_KN
# ---------------------------------------------------------------------------

_RQ6_SPEED_KN        = 30.0
# Exclude 30 kn (oracle leakage) and 34 kn (too sparse — only 2 angles).
_RQ6_DATABASE_SPEEDS: set[float] = {26.0, 28.0, 32.0}
_RQ6_SEED_SPEEDS:     set[float] = {26.0, 28.0, 32.0}

N_SEEDS    = 5
CONDITIONS = [
    ("weighted",  True,  "weighted-memory"),
    ("real-llm",  True,  "real-llm-memory"),
]

# Plot labels and colours — aligned with RQ1 palette
_RQ6_STYLE: dict[str, dict] = {
    "weighted-memory": {
        "color": "#2e7d32", "marker": "^", "label": "Weighted agent",
    },
    "real-llm-memory": {
        "color": "#c62828", "marker": "o", "label": "LLM-guided agent",
    },
}

_ASSESSMENT_CSV  = _METRICS_DIR / "rq6_hydrodynamic_assessment.csv"
_EVOLUTION_CSV   = _METRICS_DIR / "rq6_hydro_evolution.csv"

_ASSESSMENT_FIELDS = [
    "run_id", "condition", "seed",
    "oracle_calls",
    "resistance_best_deadrise", "resistance_best_resistance",
    "resistance_best_trim",     "resistance_best_heave",
    "recommended_deadrise",     "recommended_resistance",
    "recommended_trim",         "recommended_heave",
    "recommendation_changed",
    "trim_threshold",           "heave_threshold",
    "resistance_best_unacceptable",
    "stopping_reason",
]
_EVOLUTION_FIELDS = [
    "run_id", "condition", "seed", "oracle_call",
    "resistance_best_deadrise", "recommended_deadrise",
    "recommendation_changed",
    "trim_threshold", "heave_threshold",
    "resistance_best_unacceptable",
]


# ---------------------------------------------------------------------------
# Instrumented runner — captures hydro assessment at every oracle call
# ---------------------------------------------------------------------------

def _run_with_hydro_evolution(
    condition_key: str,
    policy_name:   str,
    seed_library,
    seed:          int,
    run_id:        str,
) -> tuple[dict, list[dict], dict]:
    """
    Run a DeterministicRuntime and record hydrodynamic_assessment() after
    every successful T4 oracle call.

    Returns
    -------
    final_metrics : dict   — end-of-run assessment
    evolution     : list   — per-oracle-call assessment snapshots
    trace         : dict   — full step trace for JSON dump
    """
    runtime = build_runtime(
        policy_name,
        seed_library,
        speed_kn        = _RQ6_SPEED_KN,
        database_speeds = _RQ6_DATABASE_SPEEDS,
    )
    runtime.registry.config.random_state = seed

    # Wrap T4 dispatch to capture hydro state after each oracle evaluation.
    evolution: list[dict] = []
    orig_dispatch = runtime.registry.dispatch

    def _capturing_dispatch(tool_name: str, args: dict):
        result = orig_dispatch(tool_name, args)
        if tool_name == "t4_orca3d_oracle" and result.get("status") == "ok":
            ha = runtime.registry.state.hydrodynamic_assessment()
            oracle_call = len(runtime.registry.state.observations)
            evolution.append({
                "run_id":                       run_id,
                "condition":                    condition_key,
                "seed":                         seed,
                "oracle_call":                  oracle_call,
                "resistance_best_deadrise":     ha["resistance_best_deadrise"],
                "recommended_deadrise":         ha["recommended_deadrise"],
                "recommendation_changed":       ha["recommendation_changed"],
                "trim_threshold":               ha["trim_threshold"],
                "heave_threshold":              ha["heave_threshold"],
                "resistance_best_unacceptable": ha["resistance_best_unacceptable"],
            })
        return result

    runtime.registry.dispatch = _capturing_dispatch
    result = runtime.run()

    state = runtime.registry.state
    ha    = state.hydrodynamic_assessment()

    idun_missing = (
        policy_name == "real-llm"
        and not (os.environ.get("IDUN_BASE_URL") and os.environ.get("IDUN_API_KEY"))
    )
    oracle_calls = sum(
        1 for s in result.steps
        if s.tool_name == "t4_orca3d_oracle" and s.result_status == "ok"
    )

    final_metrics = {
        "run_id":                       run_id,
        "condition":                    condition_key,
        "seed":                         seed,
        "oracle_calls":                 oracle_calls,
        "resistance_best_deadrise":     ha["resistance_best_deadrise"],
        "resistance_best_resistance":   ha["resistance_best_resistance"],
        "resistance_best_trim":         ha["resistance_best_trim"],
        "resistance_best_heave":        ha["resistance_best_heave"],
        "recommended_deadrise":         ha["recommended_deadrise"],
        "recommended_resistance":       ha["recommended_resistance"],
        "recommended_trim":             ha["recommended_trim"],
        "recommended_heave":            ha["recommended_heave"],
        "recommendation_changed":       ha["recommendation_changed"],
        "trim_threshold":               ha["trim_threshold"],
        "heave_threshold":              ha["heave_threshold"],
        "resistance_best_unacceptable": ha["resistance_best_unacceptable"],
        "stopping_reason":              result.termination_reason,
    }
    trace = {
        "run_id":          run_id,
        "condition":       condition_key,
        "seed":            seed,
        "status":          result.status,
        "total_steps":     result.total_steps,
        "oracle_calls":    oracle_calls,
        "fallback":        any("[LLM fallback" in s.reason for s in result.steps),
        "idun_env_missing": idun_missing,
        "hydrodynamic_assessment_final": ha,
        "hydro_evolution": evolution,
        "steps":           build_steps_trace(result),
    }
    return final_metrics, evolution, trace


# ---------------------------------------------------------------------------
# Main study loop
# ---------------------------------------------------------------------------

def run_study() -> None:
    _METRICS_DIR.mkdir(parents=True, exist_ok=True)
    _TRACES_DIR.mkdir(parents=True, exist_ok=True)
    _FIGS_DIR.mkdir(parents=True, exist_ok=True)

    all_final:     list[dict] = []
    all_evolution: list[dict] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        seed_lib = build_seed_library(Path(tmpdir), _RQ6_SEED_SPEEDS)

        total_runs = N_SEEDS * len(CONDITIONS)
        run_idx = 0

        for policy_name, memory_enabled, ckey in CONDITIONS:
            lib = seed_lib if memory_enabled else None
            for seed in range(N_SEEDS):
                run_idx += 1
                run_id = f"{ckey}_seed{seed:02d}"
                print(f"[rq6] ({run_idx}/{total_runs}) condition={ckey}  seed={seed}")

                final_metrics, evolution, trace = _run_with_hydro_evolution(
                    ckey, policy_name, lib, seed, run_id
                )
                all_final.append(final_metrics)
                all_evolution.extend(evolution)

                trace_path = _TRACES_DIR / f"rq6_{run_id}.json"
                with trace_path.open("w") as fh:
                    json.dump(trace, fh, indent=2)

                changed = "CHANGED" if final_metrics["recommendation_changed"] else "same"
                print(
                    f"  oracle={final_metrics['oracle_calls']}  "
                    f"R-best={final_metrics['resistance_best_deadrise']}°  "
                    f"rec={final_metrics['recommended_deadrise']}°  "
                    f"[{changed}]  "
                    f"unacceptable={final_metrics['resistance_best_unacceptable']}"
                )

    # -----------------------------------------------------------------------
    # Save final assessment CSV
    # -----------------------------------------------------------------------
    with _ASSESSMENT_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_ASSESSMENT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_final)
    print(f"\n[rq6] final assessment saved → {_ASSESSMENT_CSV}")

    # -----------------------------------------------------------------------
    # Save evolution CSV
    # -----------------------------------------------------------------------
    with _EVOLUTION_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_EVOLUTION_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_evolution)
    print(f"[rq6] evolution saved        → {_EVOLUTION_CSV}")

    # -----------------------------------------------------------------------
    # Plot
    # -----------------------------------------------------------------------
    _plot_recommendation(all_final)
    print(f"[rq6] plot saved             → {_FIGS_DIR / 'rq6_hydrodynamic_recommendation.pdf'}")

    _print_summary(all_final)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def _journal_ax(ax) -> None:
    """Apply consistent Elsevier-style formatting (mirrors RQ1)."""
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(True, which="major", linestyle=":", color="#a0a0a0", alpha=0.45, zorder=0)
    ax.tick_params(axis="both", labelsize=11.5, direction="out", length=4)


def _plot_recommendation(all_final: list[dict]) -> None:
    """
    Scatter plot: resistance-best deadrise vs recommended deadrise.

    Each point is one run.  Diagonal dashed line = no change.
    Points off the diagonal: recommendation diverged from resistance optimum.
    Colour by condition; shape by recommendation_changed.
    """
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    condition_keys = [c[2] for c in CONDITIONS]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.subplots_adjust(top=0.86, wspace=0.32)

    for ax, ckey in zip(axes, condition_keys):
        rows_c = [r for r in all_final if r["condition"] == ckey]
        if not rows_c:
            ax.set_visible(False)
            continue

        sty       = _RQ6_STYLE.get(ckey, {"color": "#888888", "marker": "o", "label": ckey})
        color     = sty["color"]
        unchanged = [r for r in rows_c if not r["recommendation_changed"]]
        changed   = [r for r in rows_c if r["recommendation_changed"]]

        all_degs = (
            [r["resistance_best_deadrise"] for r in rows_c if r["resistance_best_deadrise"] is not None]
            + [r["recommended_deadrise"]   for r in rows_c if r["recommended_deadrise"]   is not None]
        )
        lo = min(all_degs, default=0) - 1
        hi = max(all_degs, default=20) + 1

        ax.plot([lo, hi], [lo, hi], color="#555555", linestyle="--",
                linewidth=1.1, alpha=0.5, zorder=1, label="No change (diagonal)")

        if unchanged:
            xs = [r["resistance_best_deadrise"] for r in unchanged]
            ys = [r["recommended_deadrise"]     for r in unchanged]
            ax.scatter(xs, ys, color=color, s=70, marker="o", alpha=0.85,
                       edgecolors="white", linewidths=0.7,
                       label="Unchanged", zorder=4)

        if changed:
            xs = [r["resistance_best_deadrise"] for r in changed]
            ys = [r["recommended_deadrise"]     for r in changed]
            ax.scatter(xs, ys, color=color, s=110, marker="^", alpha=0.95,
                       edgecolors="white", linewidths=0.8,
                       label="Recommendation changed", zorder=5)

        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Resistance-optimum deadrise $\\beta^*_R$ (°)",
                      fontsize=12, labelpad=8)
        ax.set_ylabel("Hydrodynamic recommendation $\\hat{\\beta}$ (°)",
                      fontsize=12, labelpad=8)
        ax.set_title(sty["label"], fontsize=12, pad=6)
        ax.legend(framealpha=0.95, fontsize=9, edgecolor="#cccccc")
        _journal_ax(ax)

    fig.text(0.5, 0.96,
             "Resistance optimum vs hydrodynamic recommendation",
             ha="center", va="bottom", fontsize=13, fontweight="bold")
    fig.text(0.5, 0.925,
             f"Speed = {_RQ6_SPEED_KN:.0f} kn  |  diagonal = agreement  |  "
             r"$\triangle$ = both trim AND heave exceeded threshold",
             ha="center", va="bottom", fontsize=9.5, color="#555555")

    fig.savefig(_FIGS_DIR / "rq6_hydrodynamic_recommendation.pdf",
                dpi=200, bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

def _print_summary(all_final: list[dict]) -> None:
    _H = "=" * 72
    print(f"\n{_H}")
    print("RQ6 — HYDRODYNAMIC RECOMMENDATION ASSESSMENT")
    print(f"{_H}\n")
    print(f"Seeds: N = {N_SEEDS}  |  Conditions: {[c[2] for c in CONDITIONS]}\n")

    for ckey in [c[2] for c in CONDITIONS]:
        rows_c = [r for r in all_final if r["condition"] == ckey]
        if not rows_c:
            continue

        n_changed      = sum(1 for r in rows_c if r["recommendation_changed"])
        n_unacceptable = sum(1 for r in rows_c if r["resistance_best_unacceptable"])
        changed_rows   = [r for r in rows_c if r["recommendation_changed"]]

        print(f"Condition: {ckey}  ({len(rows_c)} runs)")
        print(f"  Recommendation changed:         {n_changed}/{len(rows_c)}")
        print(f"  Resistance-best unacceptable:   {n_unacceptable}/{len(rows_c)}")

        if changed_rows:
            print("  Changed runs:")
            for r in changed_rows:
                delta = (
                    (r["recommended_deadrise"] - r["resistance_best_deadrise"])
                    if r["recommended_deadrise"] is not None and r["resistance_best_deadrise"] is not None
                    else None
                )
                delta_str = f"{delta:+.1f}°" if delta is not None else "—"
                print(
                    f"    seed={r['seed']}  "
                    f"R-best={r['resistance_best_deadrise']}°  "
                    f"rec={r['recommended_deadrise']}°  "
                    f"Δ={delta_str}  "
                    f"trim_thr={r['trim_threshold']:.3f}  "
                    f"heave_thr={r['heave_threshold']:.4f}"
                )
        print()

    print(f"{_H}\n")


if __name__ == "__main__":
    run_study()
