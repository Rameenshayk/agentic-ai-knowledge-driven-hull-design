"""
evaluation/rq4_prior_sensitivity.py

RQ4: Does the strength of the historical prior (T1 case library) moderate
     the value of Bayesian Optimisation (T3)?

Prior settings:
  strong_prior — full library: 26, 28, 32 kn campaigns
  weak_prior   — single-speed: 26 kn only
  no_prior     — T1 disabled entirely (no library loaded)

Methods under each prior:
  full    — Full Real-LLM agent: T1 + T2 + T3 + T5
  no-t3   — T1 + T2 + T5; T3 (BO assistant) disabled
  pure-bo — T3 only; prior setting has no effect

All cells share the same oracle, target speed, candidate set, stopping rule,
and N_SEEDS seeds as RQ2 and RQ3.

Outputs
-------
experiments/metrics/rq4_prior_sensitivity_raw.csv
experiments/metrics/rq4_prior_sensitivity_summary.csv
experiments/traces/rq4_<prior>_<method>_seed<N>.json
figs/rq4_prior_sensitivity_barplot.pdf

Usage
-----
    python evaluation/rq4_prior_sensitivity.py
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
    _METRICS_DIR, _TRACES_DIR, _FIGS_DIR,
)

# ---------------------------------------------------------------------------
# Prior settings
# ---------------------------------------------------------------------------

_PRIOR_SETTINGS: list[dict] = [
    {"name": "strong_prior", "label": "Strong prior\n(26+28+32 kn)", "speeds": {26.0, 28.0, 32.0}},
    {"name": "weak_prior",   "label": "Weak prior\n(26 kn only)",    "speeds": {26.0}},
    {"name": "no_prior",     "label": "No prior\n(T1 disabled)",     "speeds": None},
]

_METHODS: list[dict] = [
    {"name": "full",    "label": "Full (T1+T2+T3+T5)", "policy": "real-llm", "use_t1": True,  "use_t2": True,  "use_t3": True,  "use_t5": True},
    {"name": "no-t3",   "label": "No T3 (T1+T2+T5)",  "policy": "real-llm", "use_t1": True,  "use_t2": True,  "use_t3": False, "use_t5": True},
    {"name": "pure-bo", "label": "Pure BO (T3 only)",  "policy": "pure-bo",  "use_t1": None,  "use_t2": None,  "use_t3": None,  "use_t5": None},
]

_CELL_COLORS: dict[tuple[str, str], str] = {
    ("strong_prior", "full"):    "#d62728",
    ("strong_prior", "no-t3"):   "#8c564b",
    ("strong_prior", "pure-bo"): "#ff7f0e",
    ("weak_prior",   "full"):    "#1f77b4",
    ("weak_prior",   "no-t3"):   "#aec7e8",
    ("weak_prior",   "pure-bo"): "#ffbb78",
    ("no_prior",     "full"):    "#2ca02c",
    ("no_prior",     "no-t3"):   "#98df8a",
    ("no_prior",     "pure-bo"): "#c5b0d5",
}

N_SEEDS = 5

_RAW_CSV     = _METRICS_DIR / "rq4_prior_sensitivity_raw.csv"
_SUMMARY_CSV = _METRICS_DIR / "rq4_prior_sensitivity_summary.csv"

_RAW_FIELDS = [
    "prior_setting", "method", "seed",
    "oracle_calls", "calls_to_best",
    "best_deadrise", "best_resistance", "best_trim_deg", "best_heave_m",
    "stopping_reason", "fallback", "idun_env_missing", "selected_sequence",
]
_SUMMARY_FIELDS = [
    "prior_setting", "method",
    "mean_total_calls",     "std_total_calls",
    "mean_calls_to_best",   "std_calls_to_best",
    "mean_best_resistance", "std_best_resistance",
]


# ---------------------------------------------------------------------------
# Cell runner
# ---------------------------------------------------------------------------

def _run_cell(prior_setting: dict, method: dict, libs: dict, seed: int) -> tuple[dict, dict]:
    prior_name  = prior_setting["name"]
    method_name = method["name"]
    is_pure_bo  = (method_name == "pure-bo")

    lib = None if (is_pure_bo or prior_name == "no_prior") else libs[prior_name]

    policy_key = "pure-bo" if is_pure_bo else "real-llm"
    use_t1     = False if (is_pure_bo or prior_name == "no_prior") else method["use_t1"]

    policy_kwargs = {} if is_pure_bo else {
        "use_t1": use_t1,
        "use_t2": method["use_t2"],
        "use_t3": method["use_t3"],
        "use_t5": method["use_t5"],
    }
    runtime = build_runtime(policy_key, seed_library=lib, **policy_kwargs)
    runtime.registry.config.random_state = seed
    result  = runtime.run()

    is_llm       = not is_pure_bo
    idun_missing = is_llm and not (os.environ.get("IDUN_BASE_URL") and os.environ.get("IDUN_API_KEY"))
    fallback_used = is_llm and any("[LLM fallback" in s.reason for s in result.steps)

    m        = extract_agent_metrics(runtime, result)
    conv     = build_convergence_trace(result, runtime.registry.state)
    steps_tr = build_steps_trace(result)
    ctb      = calls_to_best(conv, m["best_resistance"])

    metrics = {
        "prior_setting":   prior_name,
        "method":          method_name,
        "seed":            seed,
        "oracle_calls":    m["oracle_calls"],
        "calls_to_best":   ctb,
        "best_deadrise":   m["best_deadrise"],
        "best_resistance": m["best_resistance"],
        "best_trim_deg":   m["best_trim_deg"],
        "best_heave_m":    m["best_heave_m"],
        "stopping_reason": m["stopping_reason"],
        "fallback":        fallback_used or (is_llm and idun_missing),
        "idun_env_missing": idun_missing if is_llm else False,
        "selected_sequence": m["selected_sequence"],
    }
    trace = {
        "prior_setting":  prior_name,
        "prior_label":    prior_setting["label"].replace("\n", " "),
        "prior_speeds":   sorted(prior_setting["speeds"]) if prior_setting["speeds"] else None,
        "method":         method_name,
        "method_label":   method["label"],
        "enabled_tools": {
            "use_t1": use_t1,
            "use_t2": method.get("use_t2"),
            "use_t3": method.get("use_t3"),
            "use_t5": method.get("use_t5"),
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
        "idun_env_missing":  metrics["idun_env_missing"],
    }
    return metrics, trace


# ---------------------------------------------------------------------------
# Summary computation
# ---------------------------------------------------------------------------

def _compute_summary(groups: dict[tuple[str, str], list[dict]]) -> list[dict]:
    rows = []
    for ps in _PRIOR_SETTINGS:
        for m in _METHODS:
            key  = (ps["name"], m["name"])
            runs = groups.get(key, [])
            m_tot, s_tot = stats([r.get("oracle_calls")   for r in runs])
            m_ctb, s_ctb = stats([r.get("calls_to_best")  for r in runs])
            m_res, s_res = stats([r.get("best_resistance") for r in runs])
            rows.append({
                "prior_setting":        ps["name"],
                "method":               m["name"],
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
        tmp = Path(tmpdir)
        print("[rq4] building case libraries …")
        libs: dict[str, Path | None] = {}
        for ps in _PRIOR_SETTINGS:
            if ps["speeds"] is None:
                libs[ps["name"]] = None
            else:
                libs[ps["name"]] = build_seed_library(tmp, ps["speeds"], tag=ps["name"])

        total_runs = N_SEEDS * len(_PRIOR_SETTINGS) * len(_METHODS)
        run_idx = 0

        for seed in range(N_SEEDS):
            for ps in _PRIOR_SETTINGS:
                for method in _METHODS:
                    run_idx += 1
                    print(
                        f"[rq4] ({run_idx:>3}/{total_runs}) "
                        f"seed={seed}  prior={ps['name']:<14}  method={method['name']}"
                    )
                    metrics, trace = _run_cell(ps, method, libs, seed)
                    raw_results.append(metrics)

                    trace_path = _TRACES_DIR / f"rq4_{ps['name']}_{method['name']}_seed{seed:02d}.json"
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
    print(f"\n[rq4] raw results saved → {_RAW_CSV}")

    # -----------------------------------------------------------------------
    # Compute and save summary
    # -----------------------------------------------------------------------
    groups: dict[tuple[str, str], list[dict]] = {}
    for ps in _PRIOR_SETTINGS:
        for m in _METHODS:
            groups[(ps["name"], m["name"])] = []
    for r in raw_results:
        groups[(r["prior_setting"], r["method"])].append(r)

    summary = _compute_summary(groups)
    with _SUMMARY_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    print(f"[rq4] summary saved     → {_SUMMARY_CSV}")

    _plot_barplot(summary, _FIGS_DIR / "rq4_prior_sensitivity_barplot.pdf")
    print(f"[rq4] barplot saved     → {_FIGS_DIR / 'rq4_prior_sensitivity_barplot.pdf'}")

    _print_summary(summary, raw_results)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def _plot_barplot(summary: list[dict], out_path: Path) -> None:
    method_names  = [m["name"]  for m in _METHODS]
    method_labels = [m["label"] for m in _METHODS]
    prior_names   = [p["name"]  for p in _PRIOR_SETTINGS]
    prior_labels  = [p["label"].replace("\n", " ") for p in _PRIOR_SETTINGS]

    n_methods = len(method_names)
    n_priors  = len(prior_names)
    width     = 0.22
    x         = np.arange(n_methods)
    row_map   = {(r["prior_setting"], r["method"]): r for r in summary}
    prior_hatches    = ["", "//", "xx"]
    prior_edge_alpha = ["cc", "88", "44"]

    fig, (ax_ctb, ax_tot) = plt.subplots(2, 1, figsize=(11, 9), sharex=True)

    for pi, (pname, plabel) in enumerate(zip(prior_names, prior_labels)):
        offset   = (pi - (n_priors - 1) / 2) * width
        ctb_vals = [row_map.get((pname, mn), {}).get("mean_calls_to_best", float("nan")) for mn in method_names]
        ctb_errs = [row_map.get((pname, mn), {}).get("std_calls_to_best",  0.0)          for mn in method_names]
        tot_vals = [row_map.get((pname, mn), {}).get("mean_total_calls",   float("nan")) for mn in method_names]
        tot_errs = [row_map.get((pname, mn), {}).get("std_total_calls",    0.0)          for mn in method_names]
        colors   = [_CELL_COLORS.get((pname, mn), "#888888") for mn in method_names]

        bar_kw = dict(width=width, capsize=3, hatch=prior_hatches[pi],
                      error_kw={"elinewidth": 1.2, "ecolor": "black"}, linewidth=0.8)

        bars_ctb = ax_ctb.bar(x + offset, ctb_vals, yerr=ctb_errs, color=colors,
                               edgecolor=[c + prior_edge_alpha[pi] for c in colors],
                               label=plabel, **bar_kw)
        bars_tot = ax_tot.bar(x + offset, tot_vals, yerr=tot_errs, color=colors,
                               edgecolor=[c + prior_edge_alpha[pi] for c in colors],
                               **bar_kw)

        for bar, val in zip(bars_ctb, ctb_vals):
            if val == val:
                ax_ctb.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                            f"{val:.1f}", ha="center", va="bottom", fontsize=7)
        for bar, val in zip(bars_tot, tot_vals):
            if val == val:
                ax_tot.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                            f"{val:.1f}", ha="center", va="bottom", fontsize=7)

    ax_ctb.set_ylabel("Oracle calls to first reach best")
    ax_ctb.set_title(f"Prior sensitivity: calls-to-best (N={N_SEEDS} seeds, ±1 std)")
    ax_ctb.legend(title="Prior setting", framealpha=0.9, fontsize=8)
    ax_ctb.grid(True, axis="y", linestyle="--", alpha=0.4)

    ax_tot.set_ylabel("Total oracle calls")
    ax_tot.set_title("Total oracle calls per prior × method")
    ax_tot.set_xticks(x)
    ax_tot.set_xticklabels(method_labels, fontsize=9)
    ax_tot.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout(h_pad=2.5)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

def _print_summary(summary: list[dict], raw_results: list[dict]) -> None:
    _H = "=" * 80
    print(f"\n{_H}")
    print("RQ4 — PRIOR-STRENGTH SENSITIVITY")
    print(f"{_H}\n")

    row_map = {(r["prior_setting"], r["method"]): r for r in summary}
    print(f"{'Prior':<16}{'Method':<10}{'Total calls':<22}{'Calls-to-best':<22}{'Best R (N)':<22}")
    print("-" * 80)
    for ps in _PRIOR_SETTINGS:
        for m in _METHODS:
            r   = row_map.get((ps["name"], m["name"]), {})
            tot = f"{r['mean_total_calls']:.1f} ± {r['std_total_calls']:.1f}" if r else "—"
            ctb = f"{r['mean_calls_to_best']:.1f} ± {r['std_calls_to_best']:.1f}" if r else "—"
            res = f"{r['mean_best_resistance']:.1f} ± {r['std_best_resistance']:.1f}" if r else "—"
            print(f"{ps['name']:<16}{m['name']:<10}{tot:<22}{ctb:<22}{res:<22}")
        print()

    print("Calls-to-best gap: no-t3 minus full (positive = T3 was helpful):")
    print("-" * 80)
    for ps in _PRIOR_SETTINGS:
        full_row = row_map.get((ps["name"], "full"),  {})
        not3_row = row_map.get((ps["name"], "no-t3"), {})
        full_ctb = full_row.get("mean_calls_to_best", float("nan"))
        not3_ctb = not3_row.get("mean_calls_to_best", float("nan"))
        delta    = not3_ctb - full_ctb
        sign     = "+" if delta >= 0 else ""
        print(f"  {ps['name']:<20}  {sign}{delta:.2f} calls (full={full_ctb:.1f}, no-t3={not3_ctb:.1f})")

    fallback_cnt = sum(1 for r in raw_results if r.get("fallback"))
    print(f"\nFallback summary: {fallback_cnt}/{len(raw_results)} runs")
    print(f"\n{_H}\n")


if __name__ == "__main__":
    run_study()
