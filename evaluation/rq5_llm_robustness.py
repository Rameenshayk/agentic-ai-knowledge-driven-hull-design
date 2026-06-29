"""
evaluation/rq5_llm_robustness.py

RQ5: How robust is the LLM-guided agent to sampling temperature, model choice,
     and prompt mode (strict vs relaxed)?

Conditions:
  - Prompt mode: strict, relaxed
  - Temperature: 0.1, 0.6, 1.0
  - Model: IDUN_MODEL + IDUN_MODEL_2 (optional second model)

For each (model × prompt_mode × temperature) cell, N_SEEDS independent seeds.
The primary model is read from IDUN_MODEL env; a second model from IDUN_MODEL_2
(if set).  Cells where the model is unavailable are skipped gracefully.

All cells use the full seed library (26/28/32 kn) and the standard stopping rule.

strict mode: pre-computed weighted score table shown to the LLM; deterministic
             decision rules encoded as guidelines.
relaxed mode: raw T1/T2/T3 signals only; no pre-ranking; LLM uses engineering
              judgement.

Outputs
-------
experiments/metrics/rq5_llm_robustness_raw.csv
experiments/metrics/rq5_llm_robustness_summary.csv
experiments/traces/rq5_<model_tag>_<prompt_mode>_temp<T>_seed<N>.json
figs/rq5_llm_temperature.pdf    — efficiency vs temperature (strict vs relaxed)
figs/rq5_model_comparison.pdf   — primary vs secondary model at matched temperatures

Usage
-----
    export IDUN_BASE_URL=...
    export IDUN_MODEL=mistral-7b-instruct
    export IDUN_MODEL_2=Qwen/Qwen3-8B   # optional
    export IDUN_API_KEY=...
    python evaluation/rq5_llm_robustness.py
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
# Experiment parameters
# ---------------------------------------------------------------------------

PROMPT_MODES: list[str]   = ["strict", "relaxed"]
TEMPERATURES: list[float] = [0.1, 0.6, 1.0]
N_SEEDS: int = 5

_RAW_CSV     = _METRICS_DIR / "rq5_llm_robustness_raw.csv"
_SUMMARY_CSV = _METRICS_DIR / "rq5_llm_robustness_summary.csv"

_RAW_FIELDS = [
    "model_tag", "model_id", "temperature", "prompt_mode", "seed",
    "oracle_calls", "calls_to_best",
    "best_deadrise", "best_resistance", "best_trim_deg", "best_heave_m",
    "stopping_reason", "fallback", "idun_env_missing",
    "sequence_diversity", "recommendation_changed",
    "selected_sequence",
]
_SUMMARY_FIELDS = [
    "model_tag", "model_id", "temperature", "prompt_mode",
    "mean_total_calls",     "std_total_calls",
    "mean_calls_to_best",   "std_calls_to_best",
    "mean_best_resistance", "std_best_resistance",
    "fallback_rate", "success_rate",
    "mean_sequence_diversity", "recommendation_changed_rate",
]

_PROMPT_COLORS: dict[str, str] = {
    "strict":  "#1f77b4",
    "relaxed": "#d62728",
}


# ---------------------------------------------------------------------------
# Model discovery
# ---------------------------------------------------------------------------

def _discover_models() -> list[tuple[str, str]]:
    """
    Return a list of (model_tag, model_id) pairs for the available models.

    model_tag is a short slug safe for filenames; model_id is the actual
    identifier sent to the API.  Returns an empty list if IDUN credentials
    are not configured.
    """
    base_url = os.environ.get("IDUN_BASE_URL")
    api_key  = os.environ.get("IDUN_API_KEY")
    if not (base_url and api_key):
        print("[rq5] IDUN_BASE_URL or IDUN_API_KEY not set — skipping LLM cells")
        return []

    models: list[tuple[str, str]] = []

    primary = os.environ.get("IDUN_MODEL")
    if primary:
        tag = primary.split("/")[-1].replace(":", "-").replace(" ", "-")[:30]
        models.append((tag, primary))

    secondary = os.environ.get("IDUN_MODEL_2")
    if secondary and secondary != primary:
        tag = secondary.split("/")[-1].replace(":", "-").replace(" ", "-")[:30]
        models.append((tag, secondary))

    return models


# ---------------------------------------------------------------------------
# Cell runner
# ---------------------------------------------------------------------------

def _run_cell(
    model_tag:   str,
    model_id:    str,
    temperature: float,
    prompt_mode: str,
    seed_lib,
    seed:        int,
) -> tuple[dict, dict]:
    runtime = build_runtime(
        "real-llm",
        seed_library=seed_lib,
        model=model_id,
        temperature=temperature,
        prompt_mode=prompt_mode,
    )
    runtime.registry.config.random_state = seed
    result = runtime.run()

    fallback_used = any("[LLM fallback" in s.reason for s in result.steps)
    idun_missing  = not (os.environ.get("IDUN_BASE_URL") and os.environ.get("IDUN_API_KEY"))

    m        = extract_agent_metrics(runtime, result)
    conv     = build_convergence_trace(result, runtime.registry.state)
    steps_tr = build_steps_trace(result)
    ctb      = calls_to_best(conv, m["best_resistance"])

    # Sequence diversity: unique angles evaluated / total design-space candidates.
    seq            = m["selected_sequence"]
    n_total_cands  = len(runtime.registry.state.candidate_angles)
    sequence_diversity = (
        len(set(seq)) / n_total_cands if seq and n_total_cands > 0 else 0.0
    )

    # Hydrodynamic recommendation change flag at end of run.
    ha = runtime.registry.state.hydrodynamic_assessment()
    recommendation_changed = ha.get("recommendation_changed", False)

    metrics = {
        "model_tag":              model_tag,
        "model_id":               model_id,
        "temperature":            temperature,
        "prompt_mode":            prompt_mode,
        "seed":                   seed,
        "oracle_calls":           m["oracle_calls"],
        "calls_to_best":          ctb,
        "best_deadrise":          m["best_deadrise"],
        "best_resistance":        m["best_resistance"],
        "best_trim_deg":          m["best_trim_deg"],
        "best_heave_m":           m["best_heave_m"],
        "stopping_reason":        m["stopping_reason"],
        "fallback":               fallback_used,
        "idun_env_missing":       idun_missing,
        "sequence_diversity":     sequence_diversity,
        "recommendation_changed": recommendation_changed,
        "selected_sequence":      m["selected_sequence"],
    }
    trace = {
        "model_tag":              model_tag,
        "model_id":               model_id,
        "temperature":            temperature,
        "prompt_mode":            prompt_mode,
        "seed":                   seed,
        "status":                 result.status,
        "total_steps":            result.total_steps,
        "oracle_calls":           m["oracle_calls"],
        "best_deadrise":          m["best_deadrise"],
        "best_resistance":        m["best_resistance"],
        "best_trim_deg":          m["best_trim_deg"],
        "best_heave_m":           m["best_heave_m"],
        "stopping_reason":        m["stopping_reason"],
        "selected_sequence":      m["selected_sequence"],
        "sequence_diversity":     sequence_diversity,
        "recommendation_changed": recommendation_changed,
        "convergence_trace":      conv,
        "steps":                  steps_tr,
        "fallback":               fallback_used,
        "idun_env_missing":       idun_missing,
    }
    return metrics, trace


# ---------------------------------------------------------------------------
# Summary computation
# ---------------------------------------------------------------------------

def _compute_summary(
    raw_results: list[dict],
    global_best_resistance: float | None,
) -> list[dict]:
    from collections import defaultdict
    groups: dict[tuple[str, float, str], list[dict]] = defaultdict(list)
    for r in raw_results:
        groups[(r["model_tag"], r["temperature"], r["prompt_mode"])].append(r)

    rows = []
    for (model_tag, temp, pmode), runs in sorted(groups.items()):
        if not runs:
            continue
        model_id     = runs[0]["model_id"]
        m_tot, s_tot = stats([r.get("oracle_calls")       for r in runs])
        m_ctb, s_ctb = stats([r.get("calls_to_best")      for r in runs])
        m_res, s_res = stats([r.get("best_resistance")    for r in runs])
        m_div, _     = stats([r.get("sequence_diversity") for r in runs])
        fb_rate      = sum(1 for r in runs if r.get("fallback")) / len(runs)
        rec_rate     = sum(1 for r in runs if r.get("recommendation_changed")) / len(runs)
        if global_best_resistance is not None:
            success_rate = sum(
                1 for r in runs
                if r.get("best_resistance") is not None
                and r["best_resistance"] <= global_best_resistance * 1.005
            ) / len(runs)
        else:
            success_rate = float("nan")
        rows.append({
            "model_tag":                 model_tag,
            "model_id":                  model_id,
            "temperature":               temp,
            "prompt_mode":               pmode,
            "mean_total_calls":          round(m_tot, 4),
            "std_total_calls":           round(s_tot, 4),
            "mean_calls_to_best":        round(m_ctb, 4),
            "std_calls_to_best":         round(s_ctb, 4),
            "mean_best_resistance":      round(m_res, 4),
            "std_best_resistance":       round(s_res, 4),
            "fallback_rate":             round(fb_rate, 4),
            "success_rate":              round(success_rate, 4) if success_rate == success_rate else float("nan"),
            "mean_sequence_diversity":   round(m_div, 4),
            "recommendation_changed_rate": round(rec_rate, 4),
        })
    return rows


# ---------------------------------------------------------------------------
# Main study loop
# ---------------------------------------------------------------------------

def run_study() -> None:
    _METRICS_DIR.mkdir(parents=True, exist_ok=True)
    _TRACES_DIR.mkdir(parents=True, exist_ok=True)
    _FIGS_DIR.mkdir(parents=True, exist_ok=True)

    models = _discover_models()
    if not models:
        print("[rq5] No models available — writing empty outputs.")
        _RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
        _RAW_CSV.write_text(",".join(_RAW_FIELDS) + "\n")
        _SUMMARY_CSV.write_text(",".join(_SUMMARY_FIELDS) + "\n")
        return

    raw_results: list[dict] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        seed_lib = build_seed_library(Path(tmpdir), DEFAULT_SEED_SPEEDS)

        total_runs = N_SEEDS * len(TEMPERATURES) * len(models) * len(PROMPT_MODES)
        run_idx = 0

        for model_tag, model_id in models:
            for prompt_mode in PROMPT_MODES:
                for temperature in TEMPERATURES:
                    for seed in range(N_SEEDS):
                        run_idx += 1
                        print(
                            f"[rq5] ({run_idx:>3}/{total_runs}) "
                            f"model={model_tag}  mode={prompt_mode}  "
                            f"temp={temperature}  seed={seed}"
                        )
                        metrics, trace = _run_cell(
                            model_tag, model_id, temperature,
                            prompt_mode, seed_lib, seed,
                        )
                        raw_results.append(metrics)

                        tag_safe = (
                            f"rq5_{model_tag}_{prompt_mode}"
                            f"_temp{str(temperature).replace('.', '')}"
                            f"_seed{seed:02d}.json"
                        )
                        trace_path = _TRACES_DIR / tag_safe
                        with trace_path.open("w") as fh:
                            json.dump(trace, fh, indent=2)

                        fb = " [fallback]" if metrics.get("fallback") else ""
                        print(
                            f"          oracle={metrics['oracle_calls']:>2}  "
                            f"ctb={metrics['calls_to_best']}  "
                            f"best={metrics['best_deadrise']}°  "
                            f"R={metrics['best_resistance']:.1f} N  "
                            f"div={metrics['sequence_diversity']:.2f}{fb}"
                        )

    # -----------------------------------------------------------------------
    # Global best resistance across all runs (defines success threshold)
    # -----------------------------------------------------------------------
    all_res = [r["best_resistance"] for r in raw_results if r.get("best_resistance") is not None]
    global_best_resistance = min(all_res) if all_res else None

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
    print(f"\n[rq5] raw results saved → {_RAW_CSV}")

    # -----------------------------------------------------------------------
    # Compute and save summary
    # -----------------------------------------------------------------------
    summary = _compute_summary(raw_results, global_best_resistance)
    with _SUMMARY_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    print(f"[rq5] summary saved     → {_SUMMARY_CSV}")

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    model_tags = [m[0] for m in models]
    _plot_temperature_sensitivity(summary, model_tags[0])
    if len(model_tags) > 1:
        _plot_model_comparison(summary, model_tags)
    print(f"[rq5] plots saved       → {_FIGS_DIR}")

    _print_summary(summary, model_tags)


# ---------------------------------------------------------------------------
# Plot 1 — temperature sensitivity (primary model, strict vs relaxed)
# ---------------------------------------------------------------------------

def _plot_temperature_sensitivity(summary: list[dict], primary_tag: str) -> None:
    rows = [r for r in summary if r["model_tag"] == primary_tag]
    if not rows:
        return

    x     = np.arange(len(TEMPERATURES))
    width = 0.35
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for mean_key, std_key, ylabel, ax in [
        ("mean_calls_to_best",   "std_calls_to_best",   "Oracle calls to best",  axes[0]),
        ("mean_total_calls",     "std_total_calls",     "Total oracle calls",    axes[1]),
        ("mean_best_resistance", "std_best_resistance", "Best resistance (N)",   axes[2]),
    ]:
        for pi, pmode in enumerate(PROMPT_MODES):
            prows  = [r for r in rows if r["prompt_mode"] == pmode]
            pmap   = {r["temperature"]: r for r in prows}
            ys     = [pmap.get(t, {}).get(mean_key, float("nan")) for t in TEMPERATURES]
            errs   = [pmap.get(t, {}).get(std_key,  0.0)          for t in TEMPERATURES]
            color  = _PROMPT_COLORS.get(pmode, "#888888")
            offset = (pi - 0.5) * width
            ax.bar(x + offset, ys, width, yerr=errs, capsize=3,
                   color=color + "aa", edgecolor=color, linewidth=1.2,
                   error_kw={"elinewidth": 1.2, "ecolor": "black"},
                   label=pmode)
        ax.set_xticks(x)
        ax.set_xticklabels([f"T={t}" for t in TEMPERATURES])
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.legend(framealpha=0.9, fontsize=8)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(
        f"LLM Temperature Sensitivity: {primary_tag} (N={N_SEEDS} seeds, ±1 std) — strict vs relaxed",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(_FIGS_DIR / "rq5_llm_temperature.pdf", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plot 2 — model comparison (matched temperatures and prompt modes)
# ---------------------------------------------------------------------------

def _plot_model_comparison(summary: list[dict], model_tags: list[str]) -> None:
    if len(model_tags) < 2:
        return

    row_map: dict[tuple[str, float, str], dict] = {
        (r["model_tag"], r["temperature"], r["prompt_mode"]): r for r in summary
    }

    active_tags   = model_tags[:2]
    n_combos      = len(active_tags) * len(PROMPT_MODES)
    width         = 0.8 / n_combos
    x             = np.arange(len(TEMPERATURES))
    model_colors  = ["#1f77b4", "#d62728"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for metric, ylabel, ax in [
        ("mean_calls_to_best", "Oracle calls to best", axes[0]),
        ("mean_total_calls",   "Total oracle calls",   axes[1]),
    ]:
        std_key = metric.replace("mean_", "std_")
        slot = 0
        for mi, model_tag in enumerate(active_tags):
            for pi, pmode in enumerate(PROMPT_MODES):
                offset = (slot - (n_combos - 1) / 2) * width
                ys   = [row_map.get((model_tag, t, pmode), {}).get(metric,  float("nan")) for t in TEMPERATURES]
                errs = [row_map.get((model_tag, t, pmode), {}).get(std_key, 0.0)          for t in TEMPERATURES]
                color = model_colors[mi]
                hatch = "/" if pmode == "relaxed" else ""
                ax.bar(x + offset, ys, width, yerr=errs, capsize=3,
                       color=color + "aa", edgecolor=color, linewidth=1.2,
                       hatch=hatch,
                       error_kw={"elinewidth": 1.2, "ecolor": "black"},
                       label=f"{model_tag} ({pmode})")
                slot += 1
        ax.set_xticks(x)
        ax.set_xticklabels([f"T={t}" for t in TEMPERATURES])
        ax.set_ylabel(ylabel)
        ax.set_title(f"Model comparison: {ylabel}")
        ax.legend(framealpha=0.9, fontsize=7)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(f"Model Comparison (N={N_SEEDS} seeds per cell, ±1 std)", fontsize=11)
    fig.tight_layout()
    fig.savefig(_FIGS_DIR / "rq5_model_comparison.pdf", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

def _print_summary(summary: list[dict], model_tags: list[str]) -> None:
    _H = "=" * 95
    print(f"\n{_H}")
    print("RQ5 — LLM ROBUSTNESS / MODEL COMPARISON")
    print(f"{_H}\n")
    print(
        f"Seeds: N = {N_SEEDS}  |  "
        f"Temperatures: {TEMPERATURES}  |  "
        f"Modes: {PROMPT_MODES}  |  "
        f"Models: {model_tags}\n"
    )

    for model_tag in model_tags:
        for pmode in PROMPT_MODES:
            rows = [
                r for r in summary
                if r["model_tag"] == model_tag and r["prompt_mode"] == pmode
            ]
            if not rows:
                continue
            print(f"Model: {model_tag}  |  Mode: {pmode}")
            print(
                f"  {'Temp':<6}"
                f"{'Total calls':<22}{'Calls-to-best':<22}{'Best R (N)':<22}"
                f"{'Fallback':<10}{'Diversity':<12}{'Rec.changed':<14}{'Success':<10}"
            )
            print("  " + "-" * 108)
            for r in rows:
                tot = f"{r['mean_total_calls']:.1f} ± {r['std_total_calls']:.1f}"
                ctb = f"{r['mean_calls_to_best']:.1f} ± {r['std_calls_to_best']:.1f}"
                res = f"{r['mean_best_resistance']:.1f} ± {r['std_best_resistance']:.1f}"
                fb  = f"{r['fallback_rate']*100:.0f}%"
                div = f"{r['mean_sequence_diversity']:.2f}"
                rec = f"{r['recommendation_changed_rate']*100:.0f}%"
                suc = f"{r['success_rate']*100:.0f}%" if r["success_rate"] == r["success_rate"] else "—"
                print(
                    f"  {r['temperature']:<6.1f}"
                    f"{tot:<22}{ctb:<22}{res:<22}"
                    f"{fb:<10}{div:<12}{rec:<14}{suc:<10}"
                )
            print()

    print(f"{_H}\n")


if __name__ == "__main__":
    run_study()
