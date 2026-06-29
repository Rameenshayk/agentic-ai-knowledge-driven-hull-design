"""
evaluation/rq2_robustness.py

RQ2: Are results stable across repeated runs?

Evaluates three methods over N_SEEDS independent seeds:
  pure-bo   — T3 BO only (seed-dependent warm-start via RegistryConfig.random_state)
  weighted  — fully deterministic; std = 0 confirms reproducibility
  real-llm  — LLM-guided; deterministic absent API stochasticity; fallback = weighted

Outputs
-------
experiments/metrics/rq2_robustness_raw.csv
experiments/metrics/rq2_robustness_summary.csv
experiments/traces/rq2_<method>_seed<N>.json
figs/rq2_calls_to_best_boxplot.pdf
figs/rq2_total_calls_boxplot.pdf
figs/rq2_best_resistance_boxplot.pdf
figs/rq2_summary_barplot.pdf

Usage
-----
    python evaluation/rq2_robustness.py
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
    METHOD_LABELS, METHOD_COLORS, METHOD_LINESTYLES,
    _METRICS_DIR, _TRACES_DIR, _FIGS_DIR,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

N_SEEDS       = 5
_STUDY_METHODS = ["pure-bo", "weighted-memory", "real-llm-memory"]

# Map display key → policy name accepted by build_runtime
_POLICY_NAME: dict[str, str] = {
    "pure-bo":          "pure-bo",
    "weighted-memory":  "weighted",
    "real-llm-memory":  "real-llm",
}

_RAW_CSV     = _METRICS_DIR / "rq2_robustness_raw.csv"
_SUMMARY_CSV = _METRICS_DIR / "rq2_robustness_summary.csv"

_RAW_FIELDS = [
    "seed", "method",
    "oracle_calls", "calls_to_best",
    "best_deadrise", "best_resistance", "best_trim_deg", "best_heave_m",
    "stopping_reason", "fallback", "selected_sequence",
]
_SUMMARY_FIELDS = [
    "method",
    "mean_calls_to_best", "std_calls_to_best",
    "mean_total_calls",   "std_total_calls",
    "mean_best_resistance", "std_best_resistance",
]


# ---------------------------------------------------------------------------
# Seeded runner
# ---------------------------------------------------------------------------

def _run_seed(method: str, seed_library, seed: int) -> tuple[dict, dict]:
    policy_name = _POLICY_NAME[method]
    lib         = None if method == "pure-bo" else seed_library
    runtime     = build_runtime(policy_name, seed_library=lib)
    runtime.registry.config.random_state = seed

    result = runtime.run()

    idun_missing = (
        method == "real-llm-memory"
        and not (os.environ.get("IDUN_BASE_URL") and os.environ.get("IDUN_API_KEY"))
    )
    fallback_used = (
        method == "real-llm-memory"
        and any("[LLM fallback" in s.reason for s in result.steps)
    )

    m          = extract_agent_metrics(runtime, result)
    conv       = build_convergence_trace(result, runtime.registry.state)
    steps_tr   = build_steps_trace(result)
    ctb        = calls_to_best(conv, m["best_resistance"])

    metrics = {
        "method":            method,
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
    }
    trace = {
        "method":            method,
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
    for method in _STUDY_METHODS:
        runs = groups[method]
        m_ctb, s_ctb = stats([r.get("calls_to_best")  for r in runs])
        m_tot, s_tot = stats([r.get("oracle_calls")   for r in runs])
        m_res, s_res = stats([r.get("best_resistance") for r in runs])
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
# Main study loop
# ---------------------------------------------------------------------------

def run_study() -> None:
    _METRICS_DIR.mkdir(parents=True, exist_ok=True)
    _TRACES_DIR.mkdir(parents=True, exist_ok=True)
    _FIGS_DIR.mkdir(parents=True, exist_ok=True)

    raw_results: list[dict] = []
    conv_traces: dict[str, list[list[dict]]] = {m: [] for m in _STUDY_METHODS}

    with tempfile.TemporaryDirectory() as tmpdir:
        seed_lib = build_seed_library(Path(tmpdir), DEFAULT_SEED_SPEEDS)
        total_runs = N_SEEDS * len(_STUDY_METHODS)
        run_idx = 0

        for seed in range(N_SEEDS):
            for method in _STUDY_METHODS:
                run_idx += 1
                label = METHOD_LABELS.get(method, method)
                print(f"[rq2] ({run_idx}/{total_runs}) seed={seed}  method={label}")

                metrics, trace = _run_seed(method, seed_lib, seed)
                raw_results.append(metrics)
                conv_traces[method].append(trace["convergence_trace"])

                trace_path = _TRACES_DIR / f"rq2_{method}_seed{seed:02d}.json"
                with trace_path.open("w") as fh:
                    json.dump(trace, fh, indent=2)

                fb = " [fallback]" if metrics.get("fallback") else ""
                print(
                    f"         oracle={metrics['oracle_calls']} "
                    f"ctb={metrics['calls_to_best']} "
                    f"best={metrics['best_deadrise']}° "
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
    print(f"\n[rq2] raw results saved  → {_RAW_CSV}")

    # -----------------------------------------------------------------------
    # Compute and save summary
    # -----------------------------------------------------------------------
    groups: dict[str, list[dict]] = {m: [] for m in _STUDY_METHODS}
    for r in raw_results:
        groups[r["method"]].append(r)

    summary = _compute_summary(groups)
    with _SUMMARY_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    print(f"[rq2] summary saved      → {_SUMMARY_CSV}")

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    _plot_boxplot(groups, "calls_to_best",  "Oracle calls to first reach best",
                  f"Calls to best (N={N_SEEDS} seeds)",
                  _FIGS_DIR / "rq2_calls_to_best_boxplot.pdf")
    _plot_boxplot(groups, "oracle_calls",   "Total oracle calls",
                  f"Total oracle calls (N={N_SEEDS} seeds)",
                  _FIGS_DIR / "rq2_total_calls_boxplot.pdf")
    _plot_boxplot(groups, "best_resistance", "Best resistance (N)",
                  f"Best resistance found (N={N_SEEDS} seeds)",
                  _FIGS_DIR / "rq2_best_resistance_boxplot.pdf")
    _plot_summary_barplot(summary, _FIGS_DIR / "rq2_summary_barplot.pdf")
    _plot_convergence_curves(conv_traces)
    print(f"[rq2] plots saved        → {_FIGS_DIR}")

    _print_summary(summary, groups, raw_results)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _plot_boxplot(
    groups:   dict[str, list[dict]],
    metric:   str,
    ylabel:   str,
    title:    str,
    out_path: Path,
) -> None:
    labels = [METHOD_LABELS.get(m, m) for m in _STUDY_METHODS]
    data   = [
        [float(r[metric]) for r in groups[m] if r.get(metric) is not None]
        for m in _STUDY_METHODS
    ]
    colors = [METHOD_COLORS.get(m, "#888888") for m in _STUDY_METHODS]

    fig, ax = plt.subplots(figsize=(8, 5))
    bp = ax.boxplot(
        data, tick_labels=labels, patch_artist=True,
        medianprops={"color": "black", "linewidth": 2},
        boxprops={"linewidth": 1.5},
        whiskerprops={"linewidth": 1.2},
        capprops={"linewidth": 1.2},
        flierprops={"marker": "", "markersize": 0},
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color + "55")
        patch.set_edgecolor(color)

    rng = np.random.default_rng(0)
    for i, (vals, color) in enumerate(zip(data, colors), start=1):
        jitter = rng.uniform(-0.08, 0.08, size=len(vals))
        ax.scatter(
            np.full(len(vals), i) + jitter, vals,
            color=color, s=40, zorder=4, alpha=0.85,
            edgecolors="white", linewidths=0.5,
        )

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_summary_barplot(summary: list[dict], out_path: Path) -> None:
    method_labels = [METHOD_LABELS.get(r["method"], r["method"]) for r in summary]
    mean_ctb      = [r["mean_calls_to_best"] for r in summary]
    std_ctb       = [r["std_calls_to_best"]  for r in summary]
    mean_tot      = [r["mean_total_calls"]   for r in summary]
    std_tot       = [r["std_total_calls"]    for r in summary]
    bar_colors    = [METHOD_COLORS.get(r["method"], "#888888") for r in summary]

    x, width = np.arange(len(method_labels)), 0.35
    fig, ax  = plt.subplots(figsize=(9, 5))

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
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(std_ctb, default=0) * 0.15 + 0.05,
                f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    for bar, val in zip(bars_tot, mean_tot):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(std_tot, default=0) * 0.15 + 0.05,
                f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(method_labels, fontsize=9)
    ax.set_ylabel("Oracle calls (T4 evaluations)")
    ax.set_title(f"Mean oracle-call efficiency (N={N_SEEDS} seeds, ±1 std)")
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
    _H  = "=" * 57
    print(f"\n{_H}")
    print("RQ2 — MULTI-SEED ROBUSTNESS")
    print(f"{_H}\n")
    print(f"Seeds: N = {N_SEEDS}\n")

    row_by_method = {r["method"]: r for r in summary}
    print(f"{'Method':<20}{'Calls-to-best':<20}{'Total calls':<20}{'Best R (N)':<22}")
    print("-" * 57)
    for method in _STUDY_METHODS:
        r   = row_by_method[method]
        lbl = METHOD_LABELS.get(method, method)
        ctb = f"{r['mean_calls_to_best']:.1f} ± {r['std_calls_to_best']:.1f}"
        tot = f"{r['mean_total_calls']:.1f} ± {r['std_total_calls']:.1f}"
        res = f"{r['mean_best_resistance']:.1f} ± {r['std_best_resistance']:.1f}"
        print(f"{lbl:<20}{ctb:<20}{tot:<20}{res:<22}")

    llm_runs     = [r for r in raw_results if r["method"] == "real-llm-memory"]
    fallback_cnt = sum(1 for r in llm_runs if r.get("fallback"))
    print(f"\nLLM fallback: {fallback_cnt}/{len(llm_runs)} runs")
    print(f"\n{_H}\n")


def _plot_convergence_curves(
    conv_traces: dict[str, list[list[dict]]],
) -> None:
    """Mean best-resistance-so-far vs oracle call, ±1 std shading across seeds."""
    fig, ax = plt.subplots(figsize=(9, 5))

    for method in _STUDY_METHODS:
        traces = conv_traces.get(method, [])
        if not traces:
            continue

        max_call = max(
            (row["oracle_call"] for t in traces for row in t),
            default=0,
        )
        if max_call == 0:
            continue

        # Build [n_seeds × max_call] matrix, forward-filling stopped runs
        mat = []
        for trace in traces:
            row_map = {r["oracle_call"]: r["best_so_far"]
                       for r in trace if r.get("best_so_far") is not None}
            last = float("nan")
            row = []
            for k in range(1, max_call + 1):
                if k in row_map:
                    last = row_map[k]
                row.append(last)
            mat.append(row)

        arr  = np.array(mat, dtype=float)
        xs   = np.arange(1, max_call + 1)
        mean = np.nanmean(arr, axis=0)
        std  = np.nanstd(arr, axis=0)

        color = METHOD_COLORS.get(method, "#888888")
        label = METHOD_LABELS.get(method, method)
        ls    = METHOD_LINESTYLES.get(method, "-")

        ax.step(xs, mean, where="post", color=color, linestyle=ls,
                linewidth=2.0, label=label)
        ax.fill_between(xs, mean - std, mean + std,
                        step="post", color=color, alpha=0.15)

    ax.set_xlabel("Oracle calls (T4 evaluations)")
    ax.set_ylabel("Mean best resistance so far (N)")
    ax.set_title(f"Convergence curves (N={N_SEEDS} seeds, mean ± 1 std)")
    ax.legend(framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(_FIGS_DIR / "rq2_convergence_curves.pdf", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_study()
