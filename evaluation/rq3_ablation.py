"""
evaluation/rq3_ablation.py

RQ3: What does each tool contribute to search efficiency?

Component ablation: five variants × N_SEEDS independent seeds.
  full   — Full agent: T1 + T2 + T3 + T5
  no-t1  — T1 disabled (no case retrieval / campaign prior)
  no-t2  — T2 disabled (no physics model)
  no-t3  — T3 disabled (no GP-BO assistant)
  no-t5  — T5 disabled (no episodic reflection)

All variants use the same oracle, case library, target speed, and stopping
rule.  The hardcoded 4.0° success proxy from the legacy study4 is removed
here — efficiency and resistance quality are the primary metrics.

Outputs
-------
experiments/metrics/rq3_ablation_raw.csv
experiments/metrics/rq3_ablation_summary.csv
experiments/traces/rq3_<variant>_seed<N>.json
figs/rq3_ablation_barplot.pdf

Usage
-----
    python evaluation/rq3_ablation.py
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_utils import (
    build_seed_library, build_runtime,
    extract_agent_metrics, build_convergence_trace,
    build_steps_trace, calls_to_best, stats,
    DEFAULT_SEED_SPEEDS,
    _METRICS_DIR, _TRACES_DIR, _FIGS_DIR,
)

# ---------------------------------------------------------------------------
# Ablation variants
# ---------------------------------------------------------------------------

_VARIANTS: list[dict] = [
    {"name": "full",  "label": "Full (T1+T2+T3+T5)", "use_t1": True,  "use_t2": True,  "use_t3": True,  "use_t5": True},
    {"name": "no-t1", "label": "No T1 (no retrieval)","use_t1": False, "use_t2": True,  "use_t3": True,  "use_t5": True},
    {"name": "no-t2", "label": "No T2 (no physics)",  "use_t1": True,  "use_t2": False, "use_t3": True,  "use_t5": True},
    {"name": "no-t3", "label": "No T3 (no BO)",       "use_t1": True,  "use_t2": True,  "use_t3": False, "use_t5": True},
    {"name": "no-t5", "label": "No T5 (no reflection)","use_t1": True,  "use_t2": True,  "use_t3": True,  "use_t5": False},
]

_VARIANT_COLORS: dict[str, str] = {
    "full":  "#d62728",
    "no-t1": "#2ca02c",
    "no-t2": "#9467bd",
    "no-t3": "#8c564b",
    "no-t5": "#e377c2",
}

N_SEEDS = 5

_RAW_CSV     = _METRICS_DIR / "rq3_ablation_raw.csv"
_SUMMARY_CSV = _METRICS_DIR / "rq3_ablation_summary.csv"

_RAW_FIELDS = [
    "variant", "seed",
    "oracle_calls", "calls_to_best",
    "best_deadrise", "best_resistance", "best_trim_deg", "best_heave_m",
    "stopping_reason", "fallback", "idun_env_missing", "selected_sequence",
]
_SUMMARY_FIELDS = [
    "variant", "label",
    "mean_total_calls",   "std_total_calls",
    "mean_calls_to_best", "std_calls_to_best",
    "mean_best_resistance", "std_best_resistance",
]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _run_variant_seed(variant: dict, seed_lib: Path, seed: int) -> tuple[dict, dict]:
    runtime = build_runtime(
        "real-llm", seed_library=seed_lib,
        use_t1=variant["use_t1"],
        use_t2=variant["use_t2"],
        use_t3=variant["use_t3"],
        use_t5=variant["use_t5"],
    )
    runtime.registry.config.random_state = seed
    result = runtime.run()

    idun_missing  = not (os.environ.get("IDUN_BASE_URL") and os.environ.get("IDUN_API_KEY"))
    fallback_used = any("[LLM fallback" in s.reason for s in result.steps)

    m        = extract_agent_metrics(runtime, result)
    conv     = build_convergence_trace(result, runtime.registry.state)
    steps_tr = build_steps_trace(result)
    ctb      = calls_to_best(conv, m["best_resistance"])

    name = variant["name"]
    metrics = {
        "variant":           name,
        "seed":              seed,
        "selected_sequence": m["selected_sequence"],
        "best_deadrise":     m["best_deadrise"],
        "best_resistance":   m["best_resistance"],
        "best_trim_deg":     m["best_trim_deg"],
        "best_heave_m":      m["best_heave_m"],
        "oracle_calls":      m["oracle_calls"],
        "calls_to_best":     ctb,
        "stopping_reason":   m["stopping_reason"],
        "fallback":          fallback_used or idun_missing,
        "idun_env_missing":  idun_missing,
    }
    trace = {
        "variant":       name,
        "label":         variant["label"],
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
    }
    return metrics, trace


# ---------------------------------------------------------------------------
# Summary computation
# ---------------------------------------------------------------------------

def _compute_summary(groups: dict[str, list[dict]]) -> list[dict]:
    rows = []
    for v in _VARIANTS:
        name = v["name"]
        runs = groups[name]
        m_tot, s_tot = stats([r.get("oracle_calls")   for r in runs])
        m_ctb, s_ctb = stats([r.get("calls_to_best")  for r in runs])
        m_res, s_res = stats([r.get("best_resistance") for r in runs])
        rows.append({
            "variant":              name,
            "label":                v["label"],
            "mean_total_calls":     round(m_tot, 4),
            "std_total_calls":      round(s_tot, 4),
            "mean_calls_to_best":   round(m_ctb, 4),
            "std_calls_to_best":    round(s_ctb, 4),
            "mean_best_resistance": round(m_res, 4),
            "std_best_resistance":  round(s_res, 4),
        })
    return rows


# ---------------------------------------------------------------------------
# Main study loop
# ---------------------------------------------------------------------------

def run_study() -> None:
    _METRICS_DIR.mkdir(parents=True, exist_ok=True)
    _TRACES_DIR.mkdir(parents=True, exist_ok=True)
    _FIGS_DIR.mkdir(parents=True, exist_ok=True)

    raw_results: list[dict] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        seed_lib = build_seed_library(Path(tmpdir), DEFAULT_SEED_SPEEDS)
        total_runs = N_SEEDS * len(_VARIANTS)
        run_idx = 0

        for seed in range(N_SEEDS):
            for variant in _VARIANTS:
                run_idx += 1
                print(
                    f"[rq3] ({run_idx:>3}/{total_runs}) "
                    f"seed={seed}  variant={variant['name']}"
                )
                metrics, trace = _run_variant_seed(variant, seed_lib, seed)
                raw_results.append(metrics)

                trace_path = _TRACES_DIR / f"rq3_{variant['name']}_seed{seed:02d}.json"
                with trace_path.open("w") as fh:
                    json.dump(trace, fh, indent=2)

                fb = " [fallback]" if metrics.get("fallback") else ""
                print(
                    f"          oracle={metrics['oracle_calls']:>2}  "
                    f"ctb={metrics['calls_to_best']}  "
                    f"best={metrics['best_deadrise']}°  "
                    f"R={metrics['best_resistance']:.1f} N{fb}"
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
    print(f"\n[rq3] raw results saved → {_RAW_CSV}")

    # -----------------------------------------------------------------------
    # Compute and save summary
    # -----------------------------------------------------------------------
    groups: dict[str, list[dict]] = {v["name"]: [] for v in _VARIANTS}
    for r in raw_results:
        groups[r["variant"]].append(r)

    summary = _compute_summary(groups)
    with _SUMMARY_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    print(f"[rq3] summary saved     → {_SUMMARY_CSV}")

    _plot_barplot(summary, _FIGS_DIR / "rq3_ablation_barplot.pdf")
    print(f"[rq3] barplot saved     → {_FIGS_DIR / 'rq3_ablation_barplot.pdf'}")

    _print_summary(summary, raw_results)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def _plot_barplot(summary: list[dict], out_path: Path) -> None:
    labels   = [r["label"]             for r in summary]
    mean_tot = [r["mean_total_calls"]   for r in summary]
    std_tot  = [r["std_total_calls"]    for r in summary]
    mean_ctb = [r["mean_calls_to_best"] for r in summary]
    std_ctb  = [r["std_calls_to_best"]  for r in summary]
    colors   = [_VARIANT_COLORS.get(r["variant"], "#888888") for r in summary]

    x, width = np.arange(len(labels)), 0.35
    fig, ax  = plt.subplots(figsize=(11, 5))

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
        color=colors, edgecolor=colors, linewidth=1.2,
        error_kw={"elinewidth": 1.5, "ecolor": "black"},
        label="Calls to best",
    )
    for bar, val in zip(bars_tot, mean_tot):
        if val == val:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    for bar, val in zip(bars_ctb, mean_ctb):
        if val == val:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Oracle calls (T4 evaluations)")
    ax.set_title(f"Ablation: oracle-call efficiency per component (N={N_SEEDS} seeds, ±1 std)")
    ax.legend(framealpha=0.9)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

def _print_summary(summary: list[dict], raw_results: list[dict]) -> None:
    _H = "=" * 70
    print(f"\n{_H}")
    print("RQ3 — COMPONENT ABLATION STUDY")
    print(f"{_H}\n")
    print(f"Seeds: N = {N_SEEDS}\n")

    print(f"{'Variant':<28}{'Total calls':<22}{'Calls-to-best':<22}{'Best R (N)':<22}")
    print("-" * 70)
    for r in summary:
        tot = f"{r['mean_total_calls']:.1f} ± {r['std_total_calls']:.1f}"
        ctb = f"{r['mean_calls_to_best']:.1f} ± {r['std_calls_to_best']:.1f}"
        res = f"{r['mean_best_resistance']:.1f} ± {r['std_best_resistance']:.1f}"
        print(f"{r['label']:<28}{tot:<22}{ctb:<22}{res:<22}")

    full_row = next((r for r in summary if r["variant"] == "full"), None)
    if full_row and full_row["mean_calls_to_best"] > 0:
        print("\nCalls-to-best delta vs full agent (positive = more calls needed):")
        print("-" * 70)
        for r in summary:
            if r["variant"] == "full":
                continue
            delta = r["mean_calls_to_best"] - full_row["mean_calls_to_best"]
            sign  = "+" if delta >= 0 else ""
            print(f"  {r['label']:<32}  {sign}{delta:.2f} calls")

    fallback_cnt = sum(1 for r in raw_results if r.get("fallback"))
    print(f"\nFallback summary: {fallback_cnt}/{len(raw_results)} runs")
    print(f"\n{_H}\n")


if __name__ == "__main__":
    run_study()
