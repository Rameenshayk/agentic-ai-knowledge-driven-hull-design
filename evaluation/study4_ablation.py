"""
evaluation/study4_ablation.py — Study 4: Component ablation study.

Isolates the contribution of each advisory component of the Real-LLM agent by
running N_SEEDS independent trials per ablation variant:

  1. full   — Full agent: T1 + T2 + T3 + T5  (same as Study 3 real-llm baseline)
  2. no-t1  — T1 disabled (no case retrieval / campaign prior)
  3. no-t2  — T2 disabled (no physics prior / Savitsky-OpenPlaning)
  4. no-t3  — T3 disabled (no GP-LCB / BO assistant)
  5. no-t5  — T5 disabled (no episodic reflection / memory update)

All variants use the same oracle database, case library, target speed, candidate
set, stopping rule, and seeds as Study 3.

When an advisory tool is disabled:
  - Its dispatch is skipped (no T1/T2/T3 API call is made).
  - The LLM prompt explicitly states "disabled (ablation)" so the model is told
    that the signal is absent rather than producing an empty-hand fallback.
  - The scoring weight for that signal is zeroed so the deterministic scorer
    (which drives the fallback path) also ignores it.

Outputs
-------
experiments/metrics/study4_ablation_raw.csv
experiments/metrics/study4_ablation_summary.csv
experiments/traces/study4_<name>_seed<NN>.json   — one trace per (variant × seed)
figs/study4_ablation_barplot.png

Usage
-----
    python evaluation/study4_ablation.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------

_HERE = Path(__file__).parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_HERE))          # makes study2 importable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reuse all heavy infrastructure from Study 2 — runtime wiring, seed library,
# serialisation, metric extraction.  Nothing is duplicated here.
from study2_baseline_comparison import (
    _build_runtime        as _s2_build_runtime,
    _build_seed_library,
    _build_steps_trace,
    _build_convergence_trace_from_steps,
    _calls_to_best,
    _extract_agent_metrics,
    _METRICS_DIR,
    _TRACES_DIR,
    _FIGS_DIR,
)

from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

# ---------------------------------------------------------------------------
# Study 4 constants
# ---------------------------------------------------------------------------

N_SEEDS = 5

# Each entry fully describes one ablation variant.
_ABLATION_VARIANTS: list[dict] = [
    {
        "name":   "full",
        "label":  "Full (T1+T2+T3+T5)",
        "use_t1": True,
        "use_t2": True,
        "use_t3": True,
        "use_t5": True,
    },
    {
        "name":   "no-t1",
        "label":  "No T1 (no retrieval)",
        "use_t1": False,
        "use_t2": True,
        "use_t3": True,
        "use_t5": True,
    },
    {
        "name":   "no-t2",
        "label":  "No T2 (no physics prior)",
        "use_t1": True,
        "use_t2": False,
        "use_t3": True,
        "use_t5": True,
    },
    {
        "name":   "no-t3",
        "label":  "No T3 (no BO assistant)",
        "use_t1": True,
        "use_t2": True,
        "use_t3": False,
        "use_t5": True,
    },
    {
        "name":   "no-t5",
        "label":  "No T5 (no reflection)",
        "use_t1": True,
        "use_t2": True,
        "use_t3": True,
        "use_t5": False,
    },
]

_VARIANT_COLORS: dict[str, str] = {
    "full":  "#d62728",   # red — matches real-llm colour in study2/3
    "no-t1": "#2ca02c",   # green
    "no-t2": "#9467bd",   # purple
    "no-t3": "#8c564b",   # brown
    "no-t5": "#e377c2",   # pink
}

_RAW_CSV     = _METRICS_DIR / "study4_ablation_raw.csv"
_SUMMARY_CSV = _METRICS_DIR / "study4_ablation_summary.csv"

_RAW_FIELDS = [
    "method", "ablation_name", "seed",
    "oracle_calls", "calls_to_best",
    "best_deadrise", "best_resistance", "best_trim_deg", "best_heave_m",
    "success", "stopping_reason",
    "fallback", "idun_env_missing",
    "selected_sequence",
]
_SUMMARY_FIELDS = [
    "ablation_name", "label",
    "mean_total_calls",   "std_total_calls",
    "mean_calls_to_best", "std_calls_to_best",
    "mean_best_resistance", "std_best_resistance",
    "success_rate",
]


# ---------------------------------------------------------------------------
# Statistics helper
# ---------------------------------------------------------------------------

def _stats(values: list) -> tuple[float, float]:
    """Return (mean, std) for a list of numbers, ignoring None and NaN."""
    arr = np.array([v for v in values if v is not None], dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(arr)), float(np.std(arr, ddof=0))


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _run_ablation_seed(
    variant:  dict,
    seed_lib: Path,
    seed:     int,
) -> tuple[dict, dict]:
    """
    Build and run a RealLLMPolicy with the ablation flags from *variant*.

    Reuses _s2_build_runtime to wire the full tool registry (T1–T5, oracle).
    The default RealLLMPolicy is replaced with an ablated instance so only the
    flags differ — everything else (oracle, registry config, seed library) is
    identical to Study 3.
    """
    runtime = _s2_build_runtime("real-llm", seed_library=seed_lib)
    runtime.registry.config.random_state = seed

    # Replace the default (full) policy with the ablated variant.
    runtime.policy = RealLLMPolicy(
        use_t1=variant["use_t1"],
        use_t2=variant["use_t2"],
        use_t3=variant["use_t3"],
        use_t5=variant["use_t5"],
    )

    # Intercept dispatch to capture per-step result payloads for the trace.
    step_results: list = []
    _orig = runtime.registry.dispatch
    def _capturing(tool_name, args, _cap=step_results, _o=_orig):
        res = _o(tool_name, args)
        _cap.append(res)
        return res
    runtime.registry.dispatch = _capturing

    result = runtime.run()

    idun_missing  = not (
        os.environ.get("IDUN_BASE_URL") and os.environ.get("IDUN_API_KEY")
    )
    fallback_used = any("[LLM fallback" in s.reason for s in result.steps)

    m        = _extract_agent_metrics(runtime, result)
    conv     = _build_convergence_trace_from_steps(result, runtime.registry.state)
    steps_tr = _build_steps_trace(result, step_results)
    ctb      = _calls_to_best(conv, m["best_resistance"])
    success  = (
        m["best_deadrise"] is not None and abs(m["best_deadrise"] - 4.0) < 0.01
    )

    name  = variant["name"]
    label = variant["label"]

    metrics = {
        "method":            f"ablation-{name}",
        "ablation_name":     name,
        "label":             label,
        "seed":              seed,
        "selected_sequence": m["selected_sequence"],
        "best_deadrise":     m["best_deadrise"],
        "best_resistance":   m["best_resistance"],
        "best_trim_deg":     m["best_trim_deg"],
        "best_heave_m":      m["best_heave_m"],
        "oracle_calls":      m["oracle_calls"],
        "calls_to_best":     ctb,
        "stopping_reason":   m["stopping_reason"],
        "success":           success,
        "fallback":          fallback_used or idun_missing,
        "idun_env_missing":  idun_missing,
    }
    trace = {
        "ablation_name":  name,
        "label":          label,
        "enabled_tools": {
            "use_t1": variant["use_t1"],
            "use_t2": variant["use_t2"],
            "use_t3": variant["use_t3"],
            "use_t5": variant["use_t5"],
        },
        "seed":              seed,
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
        "success":           success,
    }
    return metrics, trace


# ---------------------------------------------------------------------------
# Summary computation
# ---------------------------------------------------------------------------

def _compute_summary(groups: dict[str, list[dict]]) -> list[dict]:
    rows = []
    for v in _ABLATION_VARIANTS:
        name = v["name"]
        runs = groups[name]
        m_tot, s_tot = _stats([r.get("oracle_calls")   for r in runs])
        m_ctb, s_ctb = _stats([r.get("calls_to_best")  for r in runs])
        m_res, s_res = _stats([r.get("best_resistance") for r in runs])
        n_suc        = sum(1 for r in runs if r.get("success"))
        rows.append({
            "ablation_name":        name,
            "label":                v["label"],
            "mean_total_calls":     round(m_tot, 4),
            "std_total_calls":      round(s_tot, 4),
            "mean_calls_to_best":   round(m_ctb, 4),
            "std_calls_to_best":    round(s_ctb, 4),
            "mean_best_resistance": round(m_res, 4),
            "std_best_resistance":  round(s_res, 4),
            "success_rate":         round(n_suc / len(runs) if runs else 0.0, 4),
        })
    return rows


# ---------------------------------------------------------------------------
# Bar plot
# ---------------------------------------------------------------------------

def _plot_barplot(summary: list[dict], *, out_path: Path) -> None:
    """
    Grouped bar chart: mean total oracle calls and calls-to-best per ablation
    variant, with ±1 std error bars.
    """
    labels   = [r["label"]             for r in summary]
    mean_tot = [r["mean_total_calls"]   for r in summary]
    std_tot  = [r["std_total_calls"]    for r in summary]
    mean_ctb = [r["mean_calls_to_best"] for r in summary]
    std_ctb  = [r["std_calls_to_best"]  for r in summary]
    colors   = [
        _VARIANT_COLORS.get(r["ablation_name"], "#888888") for r in summary
    ]

    x     = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 5))

    bars_tot = ax.bar(
        x - width / 2, mean_tot, width,
        yerr=std_tot, capsize=4,
        color=[c + "aa" for c in colors],
        edgecolor=colors, linewidth=1.2,
        error_kw={"elinewidth": 1.5, "ecolor": "black"},
        label="Total oracle calls",
    )
    bars_ctb = ax.bar(
        x + width / 2, mean_ctb, width,
        yerr=std_ctb, capsize=4,
        color=colors,
        edgecolor=colors, linewidth=1.2,
        error_kw={"elinewidth": 1.5, "ecolor": "black"},
        label="Calls to best",
    )

    for bar, val in zip(bars_tot, mean_tot):
        if val == val:   # skip NaN
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.05,
                f"{val:.1f}", ha="center", va="bottom", fontsize=8,
            )
    for bar, val in zip(bars_ctb, mean_ctb):
        if val == val:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.05,
                f"{val:.1f}", ha="center", va="bottom", fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Oracle calls (T4 evaluations)")
    ax.set_title(
        f"Study 4 — Ablation: oracle-call efficiency per component "
        f"(N={N_SEEDS} seeds, error bars = ±1 std)"
    )
    ax.legend(framealpha=0.9)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

def _print_summary(summary: list[dict], raw_results: list[dict]) -> None:
    _H  = "=" * 70
    _DL = "-" * 70

    print(f"\n{_H}")
    print("STUDY 4 — COMPONENT ABLATION STUDY")
    print(f"{_H}\n")
    print(f"Seeds:    N = {N_SEEDS}")
    print(f"Variants: {', '.join(v['name'] for v in _ABLATION_VARIANTS)}\n")

    col_w = 26
    hdr = (
        f"{'Ablation':<{col_w}}"
        f"{'Total calls':<22}"
        f"{'Calls-to-best':<22}"
        f"{'Best R (N)':<22}"
        f"{'Success%':<10}"
    )
    print(hdr)
    print(_DL)

    for r in summary:
        tot = f"{r['mean_total_calls']:.1f} ± {r['std_total_calls']:.1f}"
        ctb = f"{r['mean_calls_to_best']:.1f} ± {r['std_calls_to_best']:.1f}"
        res = f"{r['mean_best_resistance']:.1f} ± {r['std_best_resistance']:.1f}"
        suc = f"{r['success_rate']*100:.0f}%"
        print(f"{r['label']:<{col_w}}{tot:<22}{ctb:<22}{res:<22}{suc:<10}")

    # Efficiency gain relative to full agent
    full_row = next((r for r in summary if r["ablation_name"] == "full"), None)
    if full_row and full_row["mean_calls_to_best"] > 0:
        print(f"\nCalls-to-best delta vs full agent (positive = more calls needed):")
        print(_DL)
        for r in summary:
            if r["ablation_name"] == "full":
                continue
            delta = r["mean_calls_to_best"] - full_row["mean_calls_to_best"]
            sign  = "+" if delta >= 0 else ""
            print(f"  {r['label']:<30}  {sign}{delta:.2f} calls")

    # Fallback / IDUN summary
    fallback_cnt  = sum(1 for r in raw_results if r.get("fallback"))
    idun_cnt      = sum(1 for r in raw_results if r.get("idun_env_missing"))
    print(f"\nFallback summary (all {len(raw_results)} runs across all variants):")
    print(f"  Fallback runs:    {fallback_cnt} / {len(raw_results)}")
    print(f"  IDUN env missing: {idun_cnt} / {len(raw_results)}")
    if idun_cnt == len(raw_results):
        print("  (All runs fell back to WeightedToolPolicy — IDUN not connected)")

    print(f"\n{_H}\n")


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

        total_runs = N_SEEDS * len(_ABLATION_VARIANTS)
        run_idx    = 0

        for seed in range(N_SEEDS):
            for variant in _ABLATION_VARIANTS:
                run_idx += 1
                print(
                    f"[study4] ({run_idx:>3}/{total_runs}) "
                    f"seed={seed}  variant={variant['name']}"
                )

                metrics, trace = _run_ablation_seed(variant, seed_lib, seed)
                raw_results.append(metrics)

                trace_path = (
                    _TRACES_DIR
                    / f"study4_{variant['name']}_seed{seed:02d}.json"
                )
                with trace_path.open("w") as fh:
                    json.dump(trace, fh, indent=2)

                fb  = " [fallback]" if metrics.get("fallback")  else ""
                suc = " [SUCCESS]"  if metrics.get("success")   else ""
                print(
                    f"          oracle={metrics['oracle_calls']:>2}  "
                    f"ctb={metrics['calls_to_best']}  "
                    f"best={metrics['best_deadrise']}°  "
                    f"R={metrics['best_resistance']:.1f} N  "
                    f"trim={metrics['best_trim_deg']}  "
                    f"heave={metrics['best_heave_m']}"
                    f"{fb}{suc}"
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
    print(f"\n[study4] raw results saved  → {_RAW_CSV}")

    # -----------------------------------------------------------------------
    # Compute and save summary
    # -----------------------------------------------------------------------
    groups: dict[str, list[dict]] = {v["name"]: [] for v in _ABLATION_VARIANTS}
    for r in raw_results:
        groups[r["ablation_name"]].append(r)

    summary = _compute_summary(groups)

    with _SUMMARY_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    print(f"[study4] summary saved      → {_SUMMARY_CSV}")

    # -----------------------------------------------------------------------
    # Bar plot
    # -----------------------------------------------------------------------
    plot_path = _FIGS_DIR / "study4_ablation_barplot.png"
    _plot_barplot(summary, out_path=plot_path)
    print(f"[study4] barplot saved      → {plot_path}")

    # -----------------------------------------------------------------------
    # Console summary
    # -----------------------------------------------------------------------
    _print_summary(summary, raw_results)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_study()
