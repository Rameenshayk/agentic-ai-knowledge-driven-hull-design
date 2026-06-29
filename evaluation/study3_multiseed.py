"""
evaluation/study3_multiseed.py — Study 3: Multi-seed robustness evaluation.

Evaluates repeatability and robustness of three optimisation methods across
N_SEEDS independent runs:

  1. Pure BO         — BO baseline with seed-dependent random initialisation
  2. Weighted policy — deterministic T1+T2+T3 combination
  3. Real-LLM agent  — proposed method (fallback → Weighted if IDUN unavailable)

Exhaustive sweep is omitted (already a deterministic reference in Study 2).
Memory/no-memory ablations are omitted (covered in Study 1).

Seed design for Pure BO
-----------------------
Each seed produces a different random warm-start sequence:
  t3_bo_assistant.suggest(..., random_state=seed) replaces the fixed
  first/last/mid space-filling order with a seed-dependent random sample of
  interior candidates (boundaries excluded).  The same seed is forwarded to
  GaussianProcessRegressor so the full BO trajectory is reproducible per seed.
  The oracle itself remains deterministic (no noise added).

Weighted and Real-LLM are fully deterministic; all N runs are identical
(std = 0), demonstrating reproducibility.

Configuration
-------------
Same as Study 2: 30 kn target, deadrise_study_clean_new.csv, T1 case
library seeded from 26 / 28 / 32 kn campaigns.

Outputs
-------
experiments/metrics/study3_multiseed_raw.csv        — one row per run
experiments/metrics/study3_multiseed_summary.csv    — per-method aggregates
experiments/traces/study3_<method>_seed<N>.json     — full step traces
figs/study3_calls_to_best_boxplot.png
figs/study3_total_calls_boxplot.png
figs/study3_best_resistance_boxplot.png
figs/study3_summary_barplot.png

Usage
-----
    python evaluation/study3_multiseed.py
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Path bootstrap — src/ and evaluation/ both importable
# ---------------------------------------------------------------------------

_HERE = Path(__file__).parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_HERE))          # makes study2 importable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reuse everything heavy from Study 2 — no duplication of runtime wiring,
# seed-library building, serialisation, or metric extraction.
from study2_baseline_comparison import (
    _build_runtime        as _s2_build_runtime,
    _build_seed_library,
    _build_steps_trace,
    _build_convergence_trace_from_steps,
    _calls_to_best,
    _extract_agent_metrics,
    _safe_serialize,
    _METHOD_COLORS,
    _METHOD_LABELS,
    _METRICS_DIR,
    _TRACES_DIR,
    _FIGS_DIR,
    run_agent,
)

from planing_hull_agent.agent.policy import PolicyDecision

# ---------------------------------------------------------------------------
# Study 3 constants
# ---------------------------------------------------------------------------

N_SEEDS = 5
_STUDY_METHODS = ["pure-bo", "weighted", "real-llm"]

_RAW_CSV     = _METRICS_DIR / "study3_multiseed_raw.csv"
_SUMMARY_CSV = _METRICS_DIR / "study3_multiseed_summary.csv"

_RAW_FIELDS = [
    "seed", "method", "label",
    "oracle_calls", "calls_to_best",
    "best_deadrise", "best_resistance", "best_trim_deg", "best_heave_m",
    "stopping_reason", "fallback",
    "selected_sequence",
]
_SUMMARY_FIELDS = [
    "method",
    "mean_calls_to_best", "std_calls_to_best",
    "mean_total_calls",   "std_total_calls",
    "mean_best_resistance", "std_best_resistance",
]


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def _stats(values: list) -> tuple[float, float]:
    """Return (mean, std) of a numeric list, ignoring None / nan."""
    arr = np.array([v for v in values if v is not None], dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(arr)), float(np.std(arr, ddof=0))


def _group_by_method(raw_results: list[dict]) -> dict[str, list[dict]]:
    """Partition raw_results into {method: [run_dicts]}."""
    groups: dict[str, list[dict]] = {m: [] for m in _STUDY_METHODS}
    for r in raw_results:
        groups[r["method"]].append(r)
    return groups


# ---------------------------------------------------------------------------
# Seeded Pure-BO policy and unified seeded runner
# ---------------------------------------------------------------------------

class _SeededPureBOPolicy:
    """
    Pure BO policy: T3 → T4 only (no T1/T2/LLM).

    The seed is already injected into every T3 dispatch via
    RegistryConfig.random_state; this policy simply provides the
    T3-only decision loop without T1/T2 signals.
    """

    def next_action(self, registry) -> PolicyDecision:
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
                reason="Pure BO: T3 search space exhausted.",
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


def _run_seeded_method(
    method: str,
    seed_library,
    seed: int,
) -> tuple[dict, dict]:
    """
    Build a runtime for *method*, inject *seed* into RegistryConfig, and run.

    Setting ``config.random_state = seed`` means every internal T3 call —
    whether from _SeededPureBOPolicy, WeightedToolPolicy, or RealLLMPolicy —
    receives the same seed-dependent warm-start and GP random_state
    automatically via ToolRegistry.dispatch.

    Pure BO receives no case library; weighted and real-llm receive seed_library.
    """
    lib = None if method == "pure-bo" else seed_library
    runtime = _s2_build_runtime(method, seed_library=lib)

    # Inject seed — propagates to all internal T3 dispatches
    runtime.registry.config.random_state = seed

    # For pure-bo, replace the default _PureBOPolicy with our slimmer variant
    if method == "pure-bo":
        runtime.policy = _SeededPureBOPolicy()

    # Capture full result payloads per step
    step_results: list = []
    _orig = runtime.registry.dispatch
    def _capturing(tool_name, args, _cap=step_results, _o=_orig):
        res = _o(tool_name, args)
        _cap.append(res)
        return res
    runtime.registry.dispatch = _capturing

    result = runtime.run()

    fallback_used = (
        method == "real-llm"
        and any("[LLM fallback" in s.reason for s in result.steps)
    )
    import os as _os
    idun_missing = (
        method == "real-llm"
        and not (_os.environ.get("IDUN_BASE_URL") and _os.environ.get("IDUN_API_KEY"))
    )

    m        = _extract_agent_metrics(runtime, result)
    conv     = _build_convergence_trace_from_steps(result, runtime.registry.state)
    steps_tr = _build_steps_trace(result, step_results)
    ctb      = _calls_to_best(conv, m["best_resistance"])

    metrics = {
        "method":            method,
        "label":             _METHOD_LABELS[method],
        "selected_sequence": m["selected_sequence"],
        "best_deadrise":     m["best_deadrise"],
        "best_resistance":   m["best_resistance"],
        "best_trim_deg":     m["best_trim_deg"],
        "best_heave_m":      m["best_heave_m"],
        "oracle_calls":      m["oracle_calls"],
        "calls_to_best":     ctb,
        "stopping_reason":   m["stopping_reason"],
        "fallback":          fallback_used or idun_missing,
        "random_state_seed": seed,
    }
    trace = {
        "method":            method,
        "label":             _METHOD_LABELS[method],
        "status":            result.status,
        "total_steps":       result.total_steps,
        "oracle_calls":      m["oracle_calls"],
        "best_deadrise":     m["best_deadrise"],
        "best_resistance":   m["best_resistance"],
        "best_trim_deg":     m["best_trim_deg"],
        "best_heave_m":      m["best_heave_m"],
        "stopping_reason":   m["stopping_reason"],
        "selected_sequence": m["selected_sequence"],
        "convergence_trace": conv,
        "steps":             steps_tr,
        "fallback":          metrics["fallback"],
        "idun_env_missing":  idun_missing,
        "random_state_seed": seed,
    }
    return metrics, trace


# ---------------------------------------------------------------------------
# Main study loop
# ---------------------------------------------------------------------------

def run_study() -> None:
    _METRICS_DIR.mkdir(parents=True, exist_ok=True)
    _TRACES_DIR.mkdir(parents=True, exist_ok=True)
    _FIGS_DIR.mkdir(parents=True, exist_ok=True)

    raw_results: list[dict] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        seed_lib = _build_seed_library(Path(tmpdir))

        total_runs = N_SEEDS * len(_STUDY_METHODS)
        run_idx = 0

        for seed in range(N_SEEDS):
            for method in _STUDY_METHODS:
                run_idx += 1
                label_str = _METHOD_LABELS[method]
                print(f"[study3] ({run_idx}/{total_runs}) seed={seed}  method={label_str}")

                metrics, trace = _run_seeded_method(method, seed_lib, seed)

                metrics["seed"] = seed
                raw_results.append(metrics)

                trace["seed"] = seed
                trace_path = _TRACES_DIR / f"study3_{method}_seed{seed:02d}.json"
                with trace_path.open("w") as fh:
                    json.dump(trace, fh, indent=2)

                fb = " [fallback]" if metrics.get("fallback") else ""
                print(
                    f"         oracle={metrics['oracle_calls']} "
                    f"ctb={metrics['calls_to_best']} "
                    f"best={metrics['best_deadrise']}° "
                    f"R={metrics['best_resistance']:.1f} N "
                    f"trim={metrics['best_trim_deg']} "
                    f"heave={metrics['best_heave_m']}{fb}"
                )

    # -----------------------------------------------------------------------
    # Save raw CSV
    # -----------------------------------------------------------------------
    with _RAW_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_RAW_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in raw_results:
            out = dict(row)
            out["selected_sequence"] = json.dumps(out.get("selected_sequence", []))
            writer.writerow(out)
    print(f"\n[study3] raw results saved → {_RAW_CSV}")

    # -----------------------------------------------------------------------
    # Compute and save summary
    # -----------------------------------------------------------------------
    groups   = _group_by_method(raw_results)
    summary  = _compute_summary(groups)

    with _SUMMARY_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    print(f"[study3] summary saved       → {_SUMMARY_CSV}")

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    _plot_boxplot_metric(
        groups,
        metric="calls_to_best",
        ylabel="Oracle calls to first reach best",
        title="Study 3 — Calls to best (N={} seeds)".format(N_SEEDS),
        out_path=_FIGS_DIR / "study3_calls_to_best_boxplot.png",
    )
    _plot_boxplot_metric(
        groups,
        metric="oracle_calls",
        ylabel="Total oracle calls",
        title="Study 3 — Total oracle calls (N={} seeds)".format(N_SEEDS),
        out_path=_FIGS_DIR / "study3_total_calls_boxplot.png",
    )
    _plot_boxplot_metric(
        groups,
        metric="best_resistance",
        ylabel="Best resistance (N)",
        title="Study 3 — Best resistance found (N={} seeds)".format(N_SEEDS),
        out_path=_FIGS_DIR / "study3_best_resistance_boxplot.png",
    )
    _plot_summary_barplot(
        summary,
        out_path=_FIGS_DIR / "study3_summary_barplot.png",
    )
    print(f"[study3] plots saved         → {_FIGS_DIR}")

    # -----------------------------------------------------------------------
    # Console summary
    # -----------------------------------------------------------------------
    _print_summary(summary, groups, raw_results)


# ---------------------------------------------------------------------------
# Summary computation
# ---------------------------------------------------------------------------

def _compute_summary(groups: dict[str, list[dict]]) -> list[dict]:
    rows = []
    for method in _STUDY_METHODS:
        runs = groups[method]
        m_ctb,  s_ctb  = _stats([r.get("calls_to_best")  for r in runs])
        m_tot,  s_tot  = _stats([r.get("oracle_calls")   for r in runs])
        m_res,  s_res  = _stats([r.get("best_resistance") for r in runs])
        rows.append({
            "method":               method,
            "mean_calls_to_best":   round(m_ctb, 4),
            "std_calls_to_best":    round(s_ctb, 4),
            "mean_total_calls":     round(m_tot, 4),
            "std_total_calls":      round(s_tot, 4),
            "mean_best_resistance": round(m_res, 4),
            "std_best_resistance":  round(s_res, 4),
        })
    return rows


# ---------------------------------------------------------------------------
# Boxplot helper (used for three metrics)
# ---------------------------------------------------------------------------

def _plot_boxplot_metric(
    groups: dict[str, list[dict]],
    *,
    metric: str,
    ylabel: str,
    title:  str,
    out_path: Path,
) -> None:
    """
    Draw a boxplot for *metric* across methods.

    Individual data points are overlaid as a strip plot so that runs are
    visible even when std = 0 (all points collapse to a single line).
    """
    labels:  list[str]        = []
    data:    list[list[float]] = []
    colors:  list[str]         = []

    for method in _STUDY_METHODS:
        vals = [r.get(metric) for r in groups[method] if r.get(metric) is not None]
        labels.append(_METHOD_LABELS[method])
        data.append([float(v) for v in vals])
        colors.append(_METHOD_COLORS.get(method, "#888888"))

    fig, ax = plt.subplots(figsize=(8, 5))
    bp = ax.boxplot(
        data,
        tick_labels=labels,
        patch_artist=True,
        medianprops={"color": "black", "linewidth": 2},
        boxprops={"linewidth": 1.5},
        whiskerprops={"linewidth": 1.2},
        capprops={"linewidth": 1.2},
        flierprops={"marker": "", "markersize": 0},
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color + "55")   # semi-transparent fill
        patch.set_edgecolor(color)

    # Strip plot — individual seed points with slight horizontal jitter
    rng = np.random.default_rng(0)
    for i, (vals, color) in enumerate(zip(data, colors), start=1):
        jitter = rng.uniform(-0.08, 0.08, size=len(vals))
        ax.scatter(
            np.full(len(vals), i) + jitter,
            vals,
            color=color, s=40, zorder=4, alpha=0.85, edgecolors="white", linewidths=0.5,
        )

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Summary barplot — mean calls_to_best and mean total_calls with error bars
# ---------------------------------------------------------------------------

def _plot_summary_barplot(summary: list[dict], *, out_path: Path) -> None:
    """
    Grouped bar chart: mean calls_to_best and mean total_calls per method.
    Error bars show ±1 std.
    """
    method_labels   = [_METHOD_LABELS[r["method"]] for r in summary]
    mean_ctb        = [r["mean_calls_to_best"] for r in summary]
    std_ctb         = [r["std_calls_to_best"]  for r in summary]
    mean_tot        = [r["mean_total_calls"]    for r in summary]
    std_tot         = [r["std_total_calls"]     for r in summary]
    bar_colors      = [_METHOD_COLORS.get(r["method"], "#888888") for r in summary]

    x     = np.arange(len(method_labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    bars_ctb = ax.bar(
        x - width / 2, mean_ctb, width,
        yerr=std_ctb, capsize=4,
        color=[c + "aa" for c in bar_colors],
        edgecolor=bar_colors, linewidth=1.2,
        error_kw={"elinewidth": 1.5, "ecolor": "black"},
        label="Calls to best",
    )
    bars_tot = ax.bar(
        x + width / 2, mean_tot, width,
        yerr=std_tot, capsize=4,
        color=bar_colors,
        edgecolor=bar_colors, linewidth=1.2,
        error_kw={"elinewidth": 1.5, "ecolor": "black"},
        label="Total oracle calls",
    )

    for bar, val in zip(bars_ctb, mean_ctb):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(std_ctb) * 0.15 + 0.05,
            f"{val:.1f}", ha="center", va="bottom", fontsize=8,
        )
    for bar, val in zip(bars_tot, mean_tot):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(std_tot) * 0.15 + 0.05,
            f"{val:.1f}", ha="center", va="bottom", fontsize=8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(method_labels, fontsize=9)
    ax.set_ylabel("Oracle calls (T4 evaluations)")
    ax.set_title(f"Study 3 — Mean oracle-call efficiency (N={N_SEEDS} seeds, error bars = ±1 std)")
    ax.legend(framealpha=0.9)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

def _print_summary(
    summary:     list[dict],
    groups:      dict[str, list[dict]],
    raw_results: list[dict],
) -> None:
    """Print the paper-ready console summary with efficiency gains and fallback count."""

    _H  = "=" * 57
    _DL = "-" * 57

    print(f"\n{_H}")
    print("STUDY 3 — MULTI-SEED ROBUSTNESS")
    print(f"{_H}\n")
    print(f"Seeds:    N = {N_SEEDS}")
    print(f"Methods:  {', '.join(_METHOD_LABELS[m] for m in _STUDY_METHODS)}\n")

    # ---- Main table ----
    col_w = 20
    hdr = (
        f"{'Method':<{col_w}}"
        f"{'Calls-to-best':<20}"
        f"{'Total calls':<20}"
        f"{'Best resistance (N)':<22}"
    )
    print(hdr)
    print(_DL)

    row_by_method: dict[str, dict] = {r["method"]: r for r in summary}
    for method in _STUDY_METHODS:
        r = row_by_method[method]
        lbl = _METHOD_LABELS[method]
        ctb = f"{r['mean_calls_to_best']:.1f} ± {r['std_calls_to_best']:.1f}"
        tot = f"{r['mean_total_calls']:.1f} ± {r['std_total_calls']:.1f}"
        res = f"{r['mean_best_resistance']:.1f} ± {r['std_best_resistance']:.1f}"
        print(f"{lbl:<{col_w}}{ctb:<20}{tot:<20}{res:<22}")

    # ---- Best resistance detail ----
    print(f"\nBest resistance — per-method range (N={N_SEEDS}):")
    for method in _STUDY_METHODS:
        vals = [r["best_resistance"] for r in groups[method] if r.get("best_resistance") is not None]
        if vals:
            print(
                f"  {_METHOD_LABELS[method]:<20}"
                f"min={min(vals):.1f}  mean={sum(vals)/len(vals):.1f}  max={max(vals):.1f}"
            )

    # ---- Efficiency gain ----
    print(f"\nEfficiency Gain (calls-to-best, Real-LLM vs baseline)")
    print(_DL)
    llm_ctb  = row_by_method["real-llm"]["mean_calls_to_best"]
    bo_ctb   = row_by_method["pure-bo"]["mean_calls_to_best"]
    w_ctb    = row_by_method["weighted"]["mean_calls_to_best"]

    def _pct(baseline: float, target: float) -> str:
        if baseline == 0:
            return "n/a (baseline=0)"
        gain = (baseline - target) / baseline * 100
        sign = "+" if gain >= 0 else ""
        return f"{sign}{gain:.1f}%"

    print(f"  Real-LLM vs Pure BO :  {_pct(bo_ctb,  llm_ctb)}")
    print(f"  Real-LLM vs Weighted:  {_pct(w_ctb,   llm_ctb)}")

    # ---- Fallback count ----
    llm_runs     = [r for r in raw_results if r["method"] == "real-llm"]
    fallback_cnt = sum(1 for r in llm_runs if r.get("fallback"))
    print(f"\nLLM Fallback Summary:")
    print(f"  Fallback runs: {fallback_cnt} / {len(llm_runs)}")
    if fallback_cnt == len(llm_runs):
        print("  (All Real-LLM runs fell back to Weighted — IDUN not connected)")
    elif fallback_cnt > 0:
        print(f"  ({fallback_cnt} partial fallback(s); LLM active for remaining runs)")
    else:
        print("  (No fallbacks — LLM was active for all runs)")

    print(f"\n{_H}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_study()
