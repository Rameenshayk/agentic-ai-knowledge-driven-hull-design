"""
evaluation/rq1_agent_vs_baselines.py

RQ1: Does the proposed agent find lower resistance more efficiently than baselines?

Conditions (one run each — deterministic):
  exhaustive      — sweep every candidate in sorted order (reference)
  pure-bo         — T3 BO only, no memory
  weighted-memory — deterministic T1+T2+T3, full seed library (26/28/32 kn)
  real-llm-memory — LLM-guided agent, full seed library

Outputs
-------
experiments/metrics/rq1_agent_vs_baselines.csv
experiments/traces/rq1_<condition>.json
figs/rq1_convergence.pdf
figs/rq1_sequence.pdf
figs/rq1_calls_to_best.pdf

Usage
-----
    python evaluation/rq1_agent_vs_baselines.py
"""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as _pe

from eval_utils import (
    _safe_serialize, _t4_with_obs,
    build_seed_library, build_runtime,
    extract_agent_metrics, build_convergence_trace,
    build_steps_trace, calls_to_best,
    DATABASE_SPEEDS, DEFAULT_SEED_SPEEDS, SPEED_KN,
    METHOD_LABELS, METHOD_COLORS, METHOD_LINESTYLES,
    _DEADRISE_CSV, _METRICS_DIR, _TRACES_DIR, _FIGS_DIR,
)
from planing_hull_agent.data_loader import load_state_from_processed

# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------

_CONDITIONS = [
    ("exhaustive", False),
    ("pure-bo",    False),
    ("weighted",   True),
    ("real-llm",   True),
]

_CONDITION_KEY = {
    ("exhaustive", False): "exhaustive",
    ("pure-bo",    False): "pure-bo",
    ("weighted",   True):  "weighted-memory",
    ("real-llm",   True):  "real-llm-memory",
}

_METRICS_CSV = _METRICS_DIR / "rq1_agent_vs_baselines.csv"
_CSV_FIELDS  = [
    "condition", "oracle_calls", "calls_to_best",
    "best_deadrise", "best_resistance", "best_trim_deg", "best_heave_m",
    "stopping_reason", "fallback", "selected_sequence",
]


# ---------------------------------------------------------------------------
# Exhaustive reference runner
# ---------------------------------------------------------------------------

def _run_exhaustive() -> tuple[dict, dict]:
    state = load_state_from_processed(
        deadrise_csv    = _DEADRISE_CSV,
        design_brief    = "Exhaustive reference sweep.",
        database_speeds = DATABASE_SPEEDS,
        test_speed_kn   = SPEED_KN,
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
                "index": oracle_idx, "tool_name": "t4_orca3d_oracle",
                "result_status": result.get("status", "unknown"),
                "args": _safe_serialize({"deadrise_deg": angle, "speed_kn": SPEED_KN}),
                "reason": "exhaustive sweep",
                "result_payload": _safe_serialize(result),
                "episodic_memory_excerpt": "",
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
            "index": oracle_idx - 1, "tool_name": "t4_orca3d_oracle",
            "result_status": "ok",
            "args": _safe_serialize({"deadrise_deg": angle, "speed_kn": SPEED_KN}),
            "reason": "exhaustive sweep",
            "result_payload": _safe_serialize(result),
            "episodic_memory_excerpt": "",
        })

    best = state.best_observation()
    best_resistance = best.resistance if best else None
    ctb = calls_to_best(convergence_rows, best_resistance)

    metrics = {
        "condition":         "exhaustive",
        "selected_sequence": selected_sequence,
        "best_deadrise":     best.deadrise_deg if best else None,
        "best_resistance":   best_resistance,
        "best_trim_deg":     best.trim_deg     if best else None,
        "best_heave_m":      best.heave        if best else None,
        "oracle_calls":      oracle_idx,
        "calls_to_best":     ctb,
        "stopping_reason":   "all candidates evaluated",
        "fallback":          False,
    }
    trace = {
        "condition":               "exhaustive",
        "status":                  "complete",
        "total_steps":             oracle_idx,
        "oracle_calls":            oracle_idx,
        "best_deadrise":           metrics["best_deadrise"],
        "best_resistance":         metrics["best_resistance"],
        "best_trim_deg":           metrics["best_trim_deg"],
        "best_heave_m":            metrics["best_heave_m"],
        "stopping_reason":         metrics["stopping_reason"],
        "selected_sequence":       selected_sequence,
        "hydrodynamic_assessment": state.hydrodynamic_assessment(),
        "convergence_trace":       convergence_rows,
        "steps":                   step_details,
        "fallback":                False,
    }
    return metrics, trace


# ---------------------------------------------------------------------------
# Agent-based condition runner
# ---------------------------------------------------------------------------

def _run_agent(condition_key: str, policy_name: str, seed_library: Path | None) -> tuple[dict, dict]:
    import os
    runtime = build_runtime(policy_name, seed_library)
    result  = runtime.run()

    fallback_used = (
        policy_name == "real-llm"
        and any("[LLM fallback" in s.reason for s in result.steps)
    )
    idun_missing = (
        policy_name == "real-llm"
        and not (os.environ.get("IDUN_BASE_URL") and os.environ.get("IDUN_API_KEY"))
    )

    m          = extract_agent_metrics(runtime, result)
    conv_trace = build_convergence_trace(result, runtime.registry.state)
    steps_tr   = build_steps_trace(result)
    ctb        = calls_to_best(conv_trace, m["best_resistance"])

    metrics = {
        "condition":         condition_key,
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
        "condition":               condition_key,
        "status":                  result.status,
        "total_steps":             result.total_steps,
        "oracle_calls":            m["oracle_calls"],
        "best_deadrise":           m["best_deadrise"],
        "best_resistance":         m["best_resistance"],
        "best_trim_deg":           m["best_trim_deg"],
        "best_heave_m":            m["best_heave_m"],
        "stopping_reason":         m["stopping_reason"],
        "selected_sequence":       m["selected_sequence"],
        "hydrodynamic_assessment": runtime.registry.state.hydrodynamic_assessment(),
        "convergence_trace":       conv_trace,
        "steps":                   steps_tr,
        "fallback":                metrics["fallback"],
        "idun_env_missing":        idun_missing,
    }
    return metrics, trace


# ---------------------------------------------------------------------------
# Main study loop
# ---------------------------------------------------------------------------

def run_study() -> None:
    _METRICS_DIR.mkdir(parents=True, exist_ok=True)
    _TRACES_DIR.mkdir(parents=True, exist_ok=True)
    _FIGS_DIR.mkdir(parents=True, exist_ok=True)

    all_metrics:     list[dict]           = []
    all_conv_traces: dict[str, list[dict]] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        seed_lib = build_seed_library(Path(tmpdir), DEFAULT_SEED_SPEEDS)

        for policy_name, memory_enabled in _CONDITIONS:
            ckey = _CONDITION_KEY[(policy_name, memory_enabled)]
            lib  = seed_lib if memory_enabled else None

            print(f"\n[rq1] condition: {METHOD_LABELS.get(ckey, ckey)}")

            if policy_name == "exhaustive":
                metrics, trace = _run_exhaustive()
            else:
                metrics, trace = _run_agent(ckey, policy_name, lib)

            all_metrics.append(metrics)
            all_conv_traces[ckey] = trace["convergence_trace"]

            trace_path = _TRACES_DIR / f"rq1_{ckey}.json"
            with trace_path.open("w") as fh:
                json.dump(trace, fh, indent=2)

            fb = " [fallback]" if metrics.get("fallback") else ""
            r_val = metrics["best_resistance"]
            r_str = f"{r_val:.1f} N" if r_val is not None else "None (no successful oracle hits)"
            print(
                f"  → oracle_calls={metrics['oracle_calls']} "
                f"calls_to_best={metrics['calls_to_best']} "
                f"best={metrics['best_deadrise']}° "
                f"R={r_str}"
                f"{fb}"
            )

    # -----------------------------------------------------------------------
    # Save CSV
    # -----------------------------------------------------------------------
    with _METRICS_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in all_metrics:
            out = dict(row)
            out["selected_sequence"] = json.dumps(out["selected_sequence"])
            writer.writerow(out)
    print(f"\n[rq1] metrics saved → {_METRICS_CSV}")

    _plot_convergence(all_conv_traces)
    _plot_landscape_and_sequence(all_conv_traces)
    _plot_calls_to_best(all_metrics)
    print(f"[rq1] plots saved  → {_FIGS_DIR}")


# ---------------------------------------------------------------------------
# Shared publication style
# ---------------------------------------------------------------------------

# Consistent colour/marker/line palette used across all RQ1 figures.
# Local to this file — does not affect other RQ scripts.
_RQ1_STYLE: dict[str, dict] = {
    "exhaustive":      {"color": "#555555", "linestyle": "--", "marker": "D",
                        "label": "Exhaustive sweep",  "lw": 1.6},
    "pure-bo":         {"color": "#1565C0", "linestyle": "--", "marker": "s",
                        "label": "Pure BO",            "lw": 2.0},
    "weighted-memory": {"color": "#2e7d32", "linestyle": "--", "marker": "^",
                        "label": "Weighted agent",     "lw": 2.0},
    "real-llm-memory": {"color": "#c62828", "linestyle": "-",  "marker": "o",
                        "label": "LLM-guided agent",   "lw": 2.0},
}

def _journal_ax(ax) -> None:
    """Apply consistent Elsevier-style formatting to an axes object."""
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(True, which="major", linestyle=":", color="#a0a0a0", alpha=0.45, zorder=0)
    ax.tick_params(axis="both", labelsize=11.5, direction="out", length=4)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _plot_convergence(traces: dict[str, list[dict]]) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.subplots_adjust(top=0.88, wspace=0.30)

    all_vals = [r["best_so_far"] for rows in traces.values() for r in rows
                if r["best_so_far"] is not None]
    global_min = min(all_vals) if all_vals else 0.0
    non_ex_first = [
        rows[0]["best_so_far"]
        for ckey, rows in traces.items()
        if ckey != "exhaustive" and rows and rows[0]["best_so_far"] is not None
    ]
    zoom_top = max(non_ex_first) * 1.05 if non_ex_first else global_min * 1.2

    def _draw(ax, skip_exhaustive: bool) -> None:
        for ckey, rows in traces.items():
            if not rows or (skip_exhaustive and ckey == "exhaustive"):
                continue
            sty = _RQ1_STYLE.get(ckey, {"color": "#888", "linestyle": "-",
                                        "marker": "o", "label": ckey, "lw": 1.5})
            xs = [r["oracle_call"] for r in rows]
            ys = [r["best_so_far"] for r in rows]
            ax.step(xs, ys, where="post",
                    color=sty["color"], linestyle=sty["linestyle"],
                    linewidth=sty["lw"], label=sty["label"], zorder=3)
            ax.scatter([xs[-1]], [ys[-1]], color=sty["color"],
                       marker=sty["marker"], s=65, zorder=5,
                       edgecolors="white", linewidths=0.9)

        ax.set_xlabel("Oracle calls (T4 evaluations)", fontsize=13, labelpad=6)
        ax.set_ylabel("Best resistance so far (N)", fontsize=13, labelpad=6)
        ax.legend(framealpha=0.95, fontsize=9, edgecolor="#cccccc")
        _journal_ax(ax)

    _draw(axes[0], skip_exhaustive=False)
    axes[0].set_title("All methods  (full scale)", fontsize=10.5, pad=5)

    _draw(axes[1], skip_exhaustive=True)
    axes[1].set_ylim(global_min * 0.98, zoom_top)
    axes[1].set_title("Smart methods  (zoomed)", fontsize=10.5, pad=5)

    fig.text(0.5, 0.96, "Convergence: best resistance vs oracle calls",
             ha="center", va="bottom", fontsize=13, fontweight="bold")

    fig.savefig(_FIGS_DIR / "rq1_convergence.pdf", dpi=200, bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)


def _plot_sequence(traces: dict[str, list[dict]]) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.subplots_adjust(top=0.88)

    for ckey, rows in traces.items():
        if not rows:
            continue
        sty = _RQ1_STYLE.get(ckey, {"color": "#888", "linestyle": "-",
                                    "marker": "o", "label": ckey, "lw": 1.5})
        xs = [r["oracle_call"]  for r in rows]
        ys = [r["deadrise_deg"] for r in rows]
        ms = 5 if ckey == "exhaustive" else 7
        ax.plot(xs, ys,
                color=sty["color"], linestyle=sty["linestyle"],
                linewidth=sty["lw"], marker=sty["marker"],
                markersize=ms, markerfacecolor=sty["color"],
                markeredgecolor="white", markeredgewidth=0.8,
                label=sty["label"], zorder=3)

    # Reference line at global optimum angle
    ax.axhline(4.0, color="#b8860b", linewidth=1.1, linestyle=":",
               alpha=0.75, zorder=1, label="Global optimum ($\\beta = 4°$)")

    ax.set_xlabel("Oracle call index", fontsize=12, labelpad=8)
    ax.set_ylabel("Deadrise angle selected $\\beta$ (°)", fontsize=12, labelpad=8)
    ax.legend(framealpha=0.95, fontsize=9.5, edgecolor="#cccccc")
    _journal_ax(ax)

    fig.text(0.5, 0.96, "Exploration sequence: deadrise angle vs oracle call",
             ha="center", va="bottom", fontsize=13, fontweight="bold")

    fig.savefig(_FIGS_DIR / "rq1_sequence.pdf", dpi=200, bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)


def _plot_landscape_and_sequence(all_conv_traces: dict[str, list[dict]]) -> None:
    """
    Two-panel combined figure: resistance landscape (left) + exploration
    sequence (right).  Both panels share the same height and width so the
    figure can be inserted directly into a two-column journal layout.
    """
    ex_rows = all_conv_traces.get("exhaustive", [])
    if not ex_rows:
        return

    landscape = sorted(
        [(r["deadrise_deg"], r["resistance"]) for r in ex_rows
         if r["resistance"] is not None],
        key=lambda t: t[0],
    )
    if not landscape:
        return

    betas  = [t[0] for t in landscape]
    r_vals = [t[1] for t in landscape]
    best_r = min(r_vals)
    best_b = betas[r_vals.index(best_r)]

    _STYLE = {
        ckey: {**_RQ1_STYLE[ckey], "zorder": 4 + i}
        for i, ckey in enumerate(["pure-bo", "weighted-memory", "real-llm-memory"])
    }
    _OFFSET_SEQ = {
        "pure-bo":         [( 14,  10), ( 14, -11), (-14,  10), (-14, -11),
                            (  0,  15), (  0, -15), ( 18,   0), (-18,   0)],
        "weighted-memory": [(-14,  10), (-14, -11), ( 14,  10), ( 14, -11),
                            (  0, -15), (  0,  15), (-18,   0), ( 18,   0)],
        "real-llm-memory": [(  8, -15), ( -8,  13), (  8,  13), ( -8, -15),
                            ( 15,   0), (-15,   0), (  0,  15), (  0, -15)],
    }

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(17, 7))
    fig.subplots_adjust(top=0.86, wspace=0.32)

    # ── LEFT: resistance landscape ────────────────────────────────────────────
    y_floor = min(r_vals) * 0.965
    ax_l.fill_between(betas, y_floor, r_vals, color="#dce9f7", alpha=0.55, zorder=0)
    ax_l.set_facecolor("white")

    ax_l.plot(betas, r_vals, color="black", linewidth=2.2, zorder=2,
              solid_capstyle="round")
    ax_l.scatter(betas, r_vals, color="black", s=45, zorder=3)

    ax_l.scatter([best_b], [best_r], color="gold", s=420, marker="*",
                 edgecolors="#b8860b", linewidths=1.3, zorder=9)

    legend_handles_l = []
    for ckey, rows in all_conv_traces.items():
        if ckey == "exhaustive" or ckey not in _STYLE or not rows:
            continue
        sty     = _STYLE[ckey]
        offsets = _OFFSET_SEQ.get(ckey, [(14, 10)] * 8)
        color, ls, mkr = sty["color"], sty["linestyle"], sty["marker"]

        pts = sorted(
            [(r["oracle_call"], r["deadrise_deg"], r["resistance"])
             for r in rows if r["resistance"] is not None],
            key=lambda t: t[0],
        )
        if not pts:
            continue

        calls = [p[0] for p in pts]
        degs  = [p[1] for p in pts]
        res   = [p[2] for p in pts]

        ax_l.plot(degs, res, color=color, linewidth=1.7, linestyle=ls,
                  alpha=0.88, zorder=sty["zorder"])
        ax_l.scatter(degs, res, color=color, s=72, marker=mkr,
                     zorder=sty["zorder"] + 1,
                     edgecolors="white", linewidths=0.9)

        for i, (call, d, r) in enumerate(zip(calls, degs, res)):
            xytext = offsets[i % len(offsets)]
            ha = "left" if xytext[0] > 0 else ("right" if xytext[0] < 0 else "center")
            ann = ax_l.annotate(
                str(call), xy=(d, r),
                textcoords="offset points", xytext=xytext,
                ha=ha, va="center",
                fontsize=9, fontweight="bold", color=color,
                annotation_clip=False, zorder=11,
            )
            ann.set_path_effects([
                _pe.withStroke(linewidth=2.8, foreground="white"),
                _pe.Normal(),
            ])

        legend_handles_l.append(
            plt.Line2D([0], [0], color=color, linewidth=1.8, linestyle=ls,
                       marker=mkr, markersize=7,
                       markerfacecolor=color, markeredgecolor="white",
                       markeredgewidth=0.8, label=sty["label"])
        )

    h_landscape = plt.Line2D([0], [0], color="black", linewidth=2.0,
                              marker="o", markersize=5, markerfacecolor="black",
                              label=r"$R(\beta)$ full landscape (oracle)")
    h_optimum   = plt.Line2D([0], [0], linestyle="None", marker="*",
                              markersize=13, markerfacecolor="gold",
                              markeredgecolor="#b8860b", markeredgewidth=1.1,
                              label=f"Optimum ({best_b:.0f}°,  {best_r:.0f} N)")
    ax_l.legend(handles=[h_landscape, h_optimum] + legend_handles_l,
                loc="upper right", framealpha=0.97, fontsize=10,
                edgecolor="#cccccc")

    ax_l.set_xticks(range(0, int(max(betas)) + 2, 2))
    ax_l.set_xlim(-0.6, max(betas) + 0.8)
    ax_l.set_ylim(y_floor, max(r_vals) * 1.04)
    ax_l.set_xlabel("Deadrise angle $\\beta$ (°)", fontsize=13, labelpad=8)
    ax_l.set_ylabel("Resistance $R(\\beta)$ (N)", fontsize=13, labelpad=8)
    ax_l.set_title("Resistance landscape", fontsize=12, pad=6)
    _journal_ax(ax_l)

    # ── RIGHT: exploration sequence ───────────────────────────────────────────
    for ckey, rows in all_conv_traces.items():
        if not rows:
            continue
        sty = _RQ1_STYLE.get(ckey, {"color": "#888", "linestyle": "-",
                                    "marker": "o", "label": ckey, "lw": 1.5})
        xs = [r["oracle_call"]  for r in rows]
        ys = [r["deadrise_deg"] for r in rows]
        ms = 5 if ckey == "exhaustive" else 7
        ax_r.plot(xs, ys,
                  color=sty["color"], linestyle=sty["linestyle"],
                  linewidth=sty["lw"], marker=sty["marker"],
                  markersize=ms, markerfacecolor=sty["color"],
                  markeredgecolor="white", markeredgewidth=0.8,
                  label=sty["label"], zorder=3)

    ax_r.axhline(best_b, color="#b8860b", linewidth=1.1, linestyle=":",
                 alpha=0.75, zorder=1,
                 label=f"Global optimum ($\\beta = {best_b:.0f}°$)")

    # Integer y-ticks every 2°
    all_degs = [r["deadrise_deg"] for rows in all_conv_traces.values()
                for r in rows if r.get("deadrise_deg") is not None]
    max_deg = max(all_degs) if all_degs else 18
    ax_r.set_yticks(range(0, int(max_deg) + 2, 2))

    ax_r.set_xlabel("Oracle call index", fontsize=13, labelpad=8)
    ax_r.set_ylabel("Deadrise angle selected $\\beta$ (°)", fontsize=13, labelpad=8)
    ax_r.set_title("Exploration sequence", fontsize=12, pad=6)
    ax_r.legend(framealpha=0.95, fontsize=10, edgecolor="#cccccc")
    _journal_ax(ax_r)

    # ── Shared title ──────────────────────────────────────────────────────────
    fig.text(0.5, 0.965,
             "Resistance landscape and exploration sequence",
             ha="center", va="bottom", fontsize=14, fontweight="bold")
    fig.text(0.5, 0.935,
             f"Speed = {SPEED_KN:.0f} kn",
             ha="center", va="bottom", fontsize=10.5, color="#555555")

    fig.savefig(_FIGS_DIR / "rq1_landscape_sequence.pdf", dpi=200,
                bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)


def _plot_calls_to_best(all_metrics: list[dict]) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    conditions = [m["condition"] for m in all_metrics]
    labels  = [_RQ1_STYLE.get(c, {}).get("label", METHOD_LABELS.get(c, c)) for c in conditions]
    totals  = [m["oracle_calls"]  or 0 for m in all_metrics]
    to_best = [m["calls_to_best"] or 0 for m in all_metrics]
    colors  = [_RQ1_STYLE.get(c, {}).get("color", METHOD_COLORS.get(c, "#888")) for c in conditions]

    x, width = np.arange(len(labels)), 0.32
    fig, ax  = plt.subplots(figsize=(9, 5))
    fig.subplots_adjust(top=0.88)

    # Total bars: semi-transparent fill with solid edge; calls-to-best: solid fill
    bars_t = ax.bar(x - width / 2, totals, width,
                    color=[c + "55" for c in colors],
                    edgecolor=colors, linewidth=1.4,
                    label="Total oracle calls", zorder=3)
    bars_b = ax.bar(x + width / 2, to_best, width,
                    color=colors, edgecolor="white", linewidth=0.5,
                    label="Calls to reach best", zorder=3)

    v_pad = max(totals) * 0.015
    for bar, val in zip(bars_t, totals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + v_pad,
                str(val), ha="center", va="bottom",
                fontsize=10, fontweight="bold", color="#333333")
    for bar, val in zip(bars_b, to_best):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + v_pad,
                str(val), ha="center", va="bottom",
                fontsize=10, fontweight="bold", color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_ylabel("Oracle calls (T4 evaluations)", fontsize=13, labelpad=8)
    ax.set_ylim(0, max(totals) * 1.18)
    ax.legend(framealpha=0.95, fontsize=9.5, edgecolor="#cccccc")
    _journal_ax(ax)
    ax.grid(True, axis="y", which="major", linestyle=":", color="#a0a0a0",
            alpha=0.45, zorder=0)

    fig.text(0.5, 0.96, "Oracle calls: total vs calls to first reach best",
             ha="center", va="bottom", fontsize=13, fontweight="bold")

    fig.savefig(_FIGS_DIR / "rq1_calls_to_best.pdf", dpi=200, bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)


def _plot_resistance_landscape(all_conv_traces: dict[str, list[dict]]) -> None:
    """
    Publication-quality R(β) landscape with per-method evaluation trajectories.
    Styled for Elsevier journal submission.
    """
    ex_rows = all_conv_traces.get("exhaustive", [])
    if not ex_rows:
        return

    landscape = sorted(
        [(r["deadrise_deg"], r["resistance"]) for r in ex_rows
         if r["resistance"] is not None],
        key=lambda t: t[0],
    )
    if not landscape:
        return

    betas  = [t[0] for t in landscape]
    r_vals = [t[1] for t in landscape]
    best_r = min(r_vals)
    best_b = betas[r_vals.index(best_r)]

    # ── Per-method style — uses the shared RQ1 palette + zorder ─────────────
    _STYLE = {
        ckey: {**_RQ1_STYLE[ckey], "zorder": 4 + i}
        for i, ckey in enumerate(["pure-bo", "weighted-memory", "real-llm-memory"])
    }
    # 8-position cycle per method; methods start in different quadrants so
    # labels at shared angles naturally spread.  annotation_clip=False keeps
    # near-edge labels visible even when the text sits slightly outside the axes.
    _OFFSET_SEQ = {
        "pure-bo":         [( 14,  10), ( 14, -11), (-14,  10), (-14, -11),
                            (  0,  15), (  0, -15), ( 18,   0), (-18,   0)],
        "weighted-memory": [(-14,  10), (-14, -11), ( 14,  10), ( 14, -11),
                            (  0, -15), (  0,  15), (-18,   0), ( 18,   0)],
        "real-llm-memory": [(  8, -15), ( -8,  13), (  8,  13), ( -8, -15),
                            ( 15,   0), (-15,   0), (  0,  15), (  0, -15)],
    }

    # ── Figure ────────────────────────────────────────────────────────────────
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(9, 7.5))
    fig.subplots_adjust(top=0.88)

    # Soft blue fill under landscape — frames the design space
    y_floor = min(r_vals) * 0.965
    ax.fill_between(betas, y_floor, r_vals,
                    color="#dce9f7", alpha=0.55, zorder=0)
    ax.set_facecolor("white")

    # ── Dominant landscape curve ──────────────────────────────────────────────
    ax.plot(betas, r_vals, color="black", linewidth=2.2, zorder=2,
            solid_capstyle="round")
    ax.scatter(betas, r_vals, color="black", s=45, zorder=3,
               edgecolors="black", linewidths=0)

    # ── Global optimum (star only — details in legend) ───────────────────────
    ax.scatter([best_b], [best_r], color="gold", s=420, marker="*",
               edgecolors="#b8860b", linewidths=1.3, zorder=9)

    # ── Agent trajectories ────────────────────────────────────────────────────
    legend_handles = []

    for ckey, rows in all_conv_traces.items():
        if ckey == "exhaustive" or ckey not in _STYLE or not rows:
            continue

        sty     = _STYLE[ckey]
        offsets = _OFFSET_SEQ.get(ckey, [(20, 12)] * 4)
        color, ls, mkr = sty["color"], sty["linestyle"], sty["marker"]

        pts = sorted(
            [(r["oracle_call"], r["deadrise_deg"], r["resistance"])
             for r in rows if r["resistance"] is not None],
            key=lambda t: t[0],
        )
        if not pts:
            continue

        calls = [p[0] for p in pts]
        degs  = [p[1] for p in pts]
        res   = [p[2] for p in pts]

        ax.plot(degs, res, color=color, linewidth=1.7, linestyle=ls,
                alpha=0.88, zorder=sty["zorder"])
        ax.scatter(degs, res, color=color, s=72, marker=mkr,
                   zorder=sty["zorder"] + 1,
                   edgecolors="white", linewidths=0.9)

        # Call-number labels — bold text with white stroke halo.
        # annotation_clip=False ensures near-edge labels are never hidden.
        for i, (call, d, r) in enumerate(zip(calls, degs, res)):
            xytext = offsets[i % len(offsets)]
            ha = "left" if xytext[0] > 0 else ("right" if xytext[0] < 0 else "center")
            ann = ax.annotate(
                str(call), xy=(d, r),
                textcoords="offset points", xytext=xytext,
                ha=ha, va="center",
                fontsize=9, fontweight="bold", color=color,
                annotation_clip=False,
                zorder=11,
            )
            ann.set_path_effects([
                _pe.withStroke(linewidth=2.8, foreground="white"),
                _pe.Normal(),
            ])

        legend_handles.append(
            plt.Line2D([0], [0], color=color, linewidth=1.8, linestyle=ls,
                       marker=mkr, markersize=7,
                       markerfacecolor=color, markeredgecolor="white",
                       markeredgewidth=0.8, label=sty["label"])
        )

    # ── Legend ────────────────────────────────────────────────────────────────
    h_landscape = plt.Line2D(
        [0], [0], color="black", linewidth=2.0, marker="o", markersize=5,
        markerfacecolor="black", label=r"$R(\beta)$ full landscape (oracle)",
    )
    h_optimum = plt.Line2D(
        [0], [0], linestyle="None", marker="*", markersize=13,
        markerfacecolor="gold", markeredgecolor="#b8860b", markeredgewidth=1.1,
        label=f"Optimum ({best_b:.0f}°,  {best_r:.0f} N)",
    )
    ax.legend(
        handles=[h_landscape, h_optimum] + legend_handles,
        loc="upper right", framealpha=0.97, fontsize=9.5,
        edgecolor="#cccccc", frameon=True,
    )

    # ── Axis formatting ───────────────────────────────────────────────────────
    ax.set_xticks(range(0, int(max(betas)) + 2, 2))
    ax.set_xlim(-0.6, max(betas) + 0.8)
    ax.set_ylim(y_floor, max(r_vals) * 1.04)
    ax.set_xlabel("Deadrise angle $\\beta$ (°)", fontsize=12, labelpad=8)
    ax.set_ylabel("Resistance $R(\\beta)$ (N)", fontsize=12, labelpad=8)
    _journal_ax(ax)

    # ── Titles (bold main + lighter subtitle) ─────────────────────────────────
    fig.text(0.5, 0.955,
             "Resistance landscape with agent evaluation trajectories",
             ha="center", va="bottom", fontsize=13, fontweight="bold")
    fig.text(0.5, 0.925,
             f"Speed = {SPEED_KN:.0f} kn",
             ha="center", va="bottom", fontsize=10.5, color="#555555")

    fig.savefig(_FIGS_DIR / "rq1_resistance_landscape.pdf", dpi=200,
                bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)


if __name__ == "__main__":
    run_study()
