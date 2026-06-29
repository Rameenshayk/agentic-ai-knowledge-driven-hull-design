"""
evaluation/study5_prior_sensitivity.py — Study 5: Prior-strength sensitivity.

Tests whether the degraded no-T3 result from Study 4 is caused by the
historical prior (T1) being too strong relative to the BO signal.

Prior settings
--------------
  strong_prior — Full seed library: 26, 28, 32 kn campaigns (Study 3/4 baseline)
  weak_prior   — Filtered library: 26 kn campaign only (one speed, less coverage)
  no_prior     — T1 disabled entirely (use_t1=False; no library loaded)

Methods under each prior setting
---------------------------------
  full    — Full Real-LLM agent: T1 + T2 + T3 + T5
  no-t3   — T1 + T2 + T5; T3 (BO assistant) disabled
  pure-bo — T3 only (_SeededPureBOPolicy); prior setting has no effect on it

All cells share the same oracle database, target speed (30 kn), candidate set,
stopping rule (patience = 2), and N_SEEDS = 5 seeds as Studies 3 and 4.

Outputs
-------
experiments/metrics/study5_prior_sensitivity_raw.csv
experiments/metrics/study5_prior_sensitivity_summary.csv
experiments/traces/study5_<prior>_<method>_seed<NN>.json
figs/study5_prior_sensitivity_barplot.png

Usage
-----
    python evaluation/study5_prior_sensitivity.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
from collections import defaultdict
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

# Reuse all heavy infrastructure from Study 2 — no duplication of runtime
# wiring, metric extraction, or serialisation helpers.
from study2_baseline_comparison import (
    _build_runtime        as _s2_build_runtime,
    _build_steps_trace,
    _build_convergence_trace_from_steps,
    _calls_to_best,
    _extract_agent_metrics,
    _METRICS_DIR,
    _TRACES_DIR,
    _FIGS_DIR,
    DISPLACEMENT_KG,
    BEAM_M,
    LCG_M,
    VCG_M,
    LOA_M,
    _DEADRISE_CSV,
)

from planing_hull_agent.agent.policy import PolicyDecision
from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
from planing_hull_agent.data_loader import load_state_from_processed
from planing_hull_agent.memory.case_library import CaseLibrary
from planing_hull_agent.state import Observation

# ---------------------------------------------------------------------------
# Study 5 constants
# ---------------------------------------------------------------------------

N_SEEDS = 5

# Prior settings — "speeds" is the set of historical campaigns included in T1.
# None means T1 is disabled entirely (no library constructed or loaded).
_PRIOR_SETTINGS: list[dict] = [
    {
        "name":   "strong_prior",
        "label":  "Strong prior\n(26+28+32 kn)",
        "speeds": {26.0, 28.0, 32.0},
    },
    {
        "name":   "weak_prior",
        "label":  "Weak prior\n(26 kn only)",
        "speeds": {26.0},
    },
    {
        "name":   "no_prior",
        "label":  "No prior\n(T1 disabled)",
        "speeds": None,
    },
]

# Methods — "policy" selects the runtime; use_t1/t2/t3/t5 control ablations.
# pure-bo uses _SeededPureBOPolicy and ignores the case library and all flags.
_METHODS: list[dict] = [
    {
        "name":   "full",
        "label":  "Full (T1+T2+T3+T5)",
        "policy": "real-llm",
        "use_t1": True,
        "use_t2": True,
        "use_t3": True,
        "use_t5": True,
    },
    {
        "name":   "no-t3",
        "label":  "No T3 (T1+T2+T5)",
        "policy": "real-llm",
        "use_t1": True,
        "use_t2": True,
        "use_t3": False,
        "use_t5": True,
    },
    {
        "name":   "pure-bo",
        "label":  "Pure BO (T3 only)",
        "policy": "pure-bo",
        "use_t1": None,   # not applicable
        "use_t2": None,
        "use_t3": None,
        "use_t5": None,
    },
]

# One colour per (prior, method) cell.  Pure-BO cells share the same hue
# across prior settings since the prior has no effect on pure-bo.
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

_RAW_CSV     = _METRICS_DIR / "study5_prior_sensitivity_raw.csv"
_SUMMARY_CSV = _METRICS_DIR / "study5_prior_sensitivity_summary.csv"

_RAW_FIELDS = [
    "prior_setting", "method", "seed",
    "oracle_calls", "calls_to_best",
    "best_deadrise", "best_resistance", "best_trim_deg", "best_heave_m",
    "success", "stopping_reason",
    "fallback", "idun_env_missing",
    "selected_sequence",
]
_SUMMARY_FIELDS = [
    "prior_setting", "method",
    "mean_total_calls",     "std_total_calls",
    "mean_calls_to_best",   "std_calls_to_best",
    "mean_best_resistance", "std_best_resistance",
    "success_rate",
]


# ---------------------------------------------------------------------------
# Pure-BO policy (mirrors _SeededPureBOPolicy in study3 — redefined here to
# avoid importing a private symbol from another evaluation module)
# ---------------------------------------------------------------------------

class _SeededPureBOPolicy:
    """T3 → T4 only.  No T1 / T2 / T5.  Seed via RegistryConfig.random_state."""

    def next_action(self, registry) -> PolicyDecision:
        state  = registry.state
        config = registry.config

        if not state.unevaluated_angles():
            return PolicyDecision(
                tool_name="", args={},
                reason="Pure BO: all candidates evaluated.",
            )

        response = registry.dispatch("t3_bo_assistant", {"speed_kn": config.speed_kn})

        if response.get("status") == "complete":
            return PolicyDecision(
                tool_name="", args={},
                reason="Pure BO: T3 search space exhausted.",
            )
        if response.get("status") != "ok":
            return PolicyDecision(
                tool_name="", args={},
                reason=f"Pure BO: T3 error — {response.get('message', 'unknown')}",
            )

        suggestion = response.get("suggestion", {})
        deg        = suggestion.get("deadrise_deg")
        t3_reason  = suggestion.get("reason", "BO suggestion")

        return PolicyDecision(
            tool_name="t4_orca3d_oracle",
            args={"deadrise_deg": deg, "speed_kn": config.speed_kn},
            reason=f"Pure BO: T3 suggests {deg}° ({t3_reason})",
        )


# ---------------------------------------------------------------------------
# Library builder
# ---------------------------------------------------------------------------

def _build_library_for_speeds(tmp_path: Path, speeds: set[float], tag: str) -> Path:
    """
    Build a CaseLibrary CSV containing only the *speeds* campaigns.

    Parameters
    ----------
    tmp_path : Path
        Writable scratch directory.
    speeds : set[float]
        Speed values (kn) to include.  Records at other speeds are excluded.
    tag : str
        Short label used in the filename (e.g. "strong", "weak").

    Returns
    -------
    Path
        Absolute path to the newly written CSV.
    """
    state_all = load_state_from_processed(
        deadrise_csv=_DEADRISE_CSV,
        design_brief="Seed: historical campaigns.",
    )

    by_speed: dict[float, list] = defaultdict(list)
    for r in state_all.oracle_records:
        if r.speed_kn in speeds and r.resistance is not None:
            by_speed[r.speed_kn].append(r)

    lib_path = tmp_path / f"library_{tag}.csv"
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

    print(
        f"  [{tag}] {total_written} records across "
        f"{len(by_speed)} campaign(s) "
        f"(speeds: {sorted(by_speed.keys())})"
    )
    return lib_path


# ---------------------------------------------------------------------------
# Statistics helper
# ---------------------------------------------------------------------------

def _stats(values: list) -> tuple[float, float]:
    arr = np.array([v for v in values if v is not None], dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(arr)), float(np.std(arr, ddof=0))


# ---------------------------------------------------------------------------
# Cell runner
# ---------------------------------------------------------------------------

def _run_cell(
    prior_setting: dict,
    method:        dict,
    libs:          dict[str, Path | None],
    seed:          int,
) -> tuple[dict, dict]:
    """
    Run a single (prior_setting × method × seed) cell.

    The case library supplied to the runtime depends on the prior setting:
      strong_prior — full three-speed library
      weak_prior   — single-speed (26 kn) library
      no_prior     — no library; T1 also disabled via use_t1=False

    For pure-bo the library is always None (pure-bo ignores T1 entirely).
    """
    prior_name  = prior_setting["name"]
    method_name = method["name"]
    is_pure_bo  = (method_name == "pure-bo")

    # Library selection
    if is_pure_bo or prior_name == "no_prior":
        lib = None
    else:
        lib = libs[prior_name]

    # Build runtime with the appropriate seed library
    policy_key = "pure-bo" if is_pure_bo else "real-llm"
    runtime = _s2_build_runtime(policy_key, seed_library=lib)
    runtime.registry.config.random_state = seed

    # Assign policy
    if is_pure_bo:
        runtime.policy = _SeededPureBOPolicy()
    else:
        # For no_prior: disable T1 regardless of the method's own use_t1 flag.
        use_t1 = False if prior_name == "no_prior" else method["use_t1"]
        runtime.policy = RealLLMPolicy(
            use_t1=use_t1,
            use_t2=method["use_t2"],
            use_t3=method["use_t3"],
            use_t5=method["use_t5"],
        )

    # Intercept dispatch to capture per-step result payloads for trace JSON.
    step_results: list = []
    _orig = runtime.registry.dispatch
    def _capturing(tool_name, args, _cap=step_results, _o=_orig):
        res = _o(tool_name, args)
        _cap.append(res)
        return res
    runtime.registry.dispatch = _capturing

    result = runtime.run()

    idun_missing = not (
        os.environ.get("IDUN_BASE_URL") and os.environ.get("IDUN_API_KEY")
    )
    is_llm = not is_pure_bo
    fallback_used = (
        is_llm
        and any("[LLM fallback" in s.reason for s in result.steps)
    )

    m        = _extract_agent_metrics(runtime, result)
    conv     = _build_convergence_trace_from_steps(result, runtime.registry.state)
    steps_tr = _build_steps_trace(result, step_results)
    ctb      = _calls_to_best(conv, m["best_resistance"])
    success  = (
        m["best_deadrise"] is not None
        and abs(m["best_deadrise"] - 4.0) < 0.01
    )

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
        "success":         success,
        "stopping_reason": m["stopping_reason"],
        "fallback":        fallback_used or (is_llm and idun_missing),
        "idun_env_missing": idun_missing if is_llm else False,
        "selected_sequence": m["selected_sequence"],
    }

    # Record which T1 flag was actually used (may differ from method default
    # when prior_name == "no_prior").
    effective_t1 = False if (is_pure_bo or prior_name == "no_prior") else method["use_t1"]

    trace = {
        "prior_setting":  prior_name,
        "prior_label":    prior_setting["label"].replace("\n", " "),
        "prior_speeds":   sorted(prior_setting["speeds"]) if prior_setting["speeds"] else None,
        "method":         method_name,
        "method_label":   method["label"],
        "enabled_tools": {
            "use_t1": effective_t1,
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
        "success":           success,
    }
    return metrics, trace


# ---------------------------------------------------------------------------
# Summary computation
# ---------------------------------------------------------------------------

def _compute_summary(
    groups: dict[tuple[str, str], list[dict]],
) -> list[dict]:
    rows = []
    for ps in _PRIOR_SETTINGS:
        for m in _METHODS:
            key  = (ps["name"], m["name"])
            runs = groups.get(key, [])
            m_tot, s_tot = _stats([r.get("oracle_calls")   for r in runs])
            m_ctb, s_ctb = _stats([r.get("calls_to_best")  for r in runs])
            m_res, s_res = _stats([r.get("best_resistance") for r in runs])
            n_suc        = sum(1 for r in runs if r.get("success"))
            rows.append({
                "prior_setting":        ps["name"],
                "method":               m["name"],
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

def _plot_barplot(
    summary:  list[dict],
    *,
    out_path: Path,
) -> None:
    """
    Two-panel grouped bar chart.

    Top panel    — mean calls-to-best per (prior × method), ±1 std error bars.
    Bottom panel — mean total oracle calls per (prior × method), ±1 std error bars.

    Layout: X-axis = methods (full, no-t3, pure-bo); within each group the
    three bars represent the three prior settings (strong, weak, no_prior).
    This directly shows whether prior strength shifts the no-T3 result.
    """
    method_names = [m["name"]  for m in _METHODS]
    method_labels = [m["label"] for m in _METHODS]
    prior_names   = [p["name"]  for p in _PRIOR_SETTINGS]
    prior_labels  = [p["label"].replace("\n", " ") for p in _PRIOR_SETTINGS]

    n_methods = len(method_names)
    n_priors  = len(prior_names)
    width     = 0.22
    x         = np.arange(n_methods)

    # Build a lookup: (prior, method) → summary row
    row_map = {(r["prior_setting"], r["method"]): r for r in summary}

    # Prior-level hatch/edge styles for visual distinction even in greyscale
    prior_hatches = ["", "//", "xx"]
    prior_edge_alpha = ["cc", "88", "44"]   # hex suffix for edge colour transparency

    fig, (ax_ctb, ax_tot) = plt.subplots(2, 1, figsize=(11, 9), sharex=True)

    for pi, (pname, plabel) in enumerate(zip(prior_names, prior_labels)):
        offset   = (pi - (n_priors - 1) / 2) * width
        ctb_vals = []
        ctb_errs = []
        tot_vals = []
        tot_errs = []
        colors   = []

        for mname in method_names:
            row = row_map.get((pname, mname), {})
            ctb_vals.append(row.get("mean_calls_to_best",   float("nan")))
            ctb_errs.append(row.get("std_calls_to_best",    0.0))
            tot_vals.append(row.get("mean_total_calls",     float("nan")))
            tot_errs.append(row.get("std_total_calls",      0.0))
            colors.append(_CELL_COLORS.get((pname, mname), "#888888"))

        bar_kw = dict(
            width    = width,
            capsize  = 3,
            hatch    = prior_hatches[pi],
            error_kw = {"elinewidth": 1.2, "ecolor": "black"},
            linewidth = 0.8,
        )

        bars_ctb = ax_ctb.bar(
            x + offset, ctb_vals, yerr=ctb_errs,
            color=colors, edgecolor=[c + prior_edge_alpha[pi] for c in colors],
            label=plabel, **bar_kw,
        )
        bars_tot = ax_tot.bar(
            x + offset, tot_vals, yerr=tot_errs,
            color=colors, edgecolor=[c + prior_edge_alpha[pi] for c in colors],
            **bar_kw,
        )

        for bar, val in zip(bars_ctb, ctb_vals):
            if val == val:   # skip NaN
                ax_ctb.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.05,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=7,
                )
        for bar, val in zip(bars_tot, tot_vals):
            if val == val:
                ax_tot.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.05,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=7,
                )

    ax_ctb.set_ylabel("Oracle calls to first reach best")
    ax_ctb.set_title(
        f"Study 5 — Prior-strength sensitivity: calls-to-best "
        f"(N={N_SEEDS} seeds, error bars = ±1 std)"
    )
    ax_ctb.legend(title="Prior setting", framealpha=0.9, fontsize=8)
    ax_ctb.grid(True, axis="y", linestyle="--", alpha=0.4)

    ax_tot.set_ylabel("Total oracle calls")
    ax_tot.set_title("Study 5 — Total oracle calls per prior × method")
    ax_tot.grid(True, axis="y", linestyle="--", alpha=0.4)

    ax_tot.set_xticks(x)
    ax_tot.set_xticklabels(method_labels, fontsize=9)

    fig.tight_layout(h_pad=2.5)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

def _print_summary(
    summary:     list[dict],
    raw_results: list[dict],
) -> None:
    _H  = "=" * 80
    _DL = "-" * 80

    print(f"\n{_H}")
    print("STUDY 5 — PRIOR-STRENGTH SENSITIVITY")
    print(f"{_H}\n")
    print(f"Seeds:    N = {N_SEEDS}")
    print(
        f"Priors:   "
        f"{', '.join(p['name'] for p in _PRIOR_SETTINGS)}"
    )
    print(
        f"Methods:  "
        f"{', '.join(m['name'] for m in _METHODS)}"
    )

    # ---- Main table ----
    row_map = {(r["prior_setting"], r["method"]): r for r in summary}

    col_prior  = 16
    col_method = 10
    col_val    = 22

    print(f"\n{'Prior':<{col_prior}}{'Method':<{col_method}}"
          f"{'Total calls':<{col_val}}{'Calls-to-best':<{col_val}}"
          f"{'Best R (N)':<{col_val}}{'Success%':<8}")
    print(_DL)

    for ps in _PRIOR_SETTINGS:
        for m in _METHODS:
            r   = row_map.get((ps["name"], m["name"]), {})
            tot = (
                f"{r['mean_total_calls']:.1f} ± {r['std_total_calls']:.1f}"
                if r else "—"
            )
            ctb = (
                f"{r['mean_calls_to_best']:.1f} ± {r['std_calls_to_best']:.1f}"
                if r else "—"
            )
            res = (
                f"{r['mean_best_resistance']:.1f} ± {r['std_best_resistance']:.1f}"
                if r else "—"
            )
            suc = f"{r['success_rate']*100:.0f}%" if r else "—"
            print(
                f"{ps['name']:<{col_prior}}{m['name']:<{col_method}}"
                f"{tot:<{col_val}}{ctb:<{col_val}}{res:<{col_val}}{suc:<8}"
            )
        print()   # blank line between prior groups

    # ---- Delta: no-t3 vs full within each prior setting ----
    print("Calls-to-best gap: no-t3 minus full (positive = T3 was helpful):")
    print(_DL)
    for ps in _PRIOR_SETTINGS:
        full_row  = row_map.get((ps["name"], "full"),  {})
        not3_row  = row_map.get((ps["name"], "no-t3"), {})
        full_ctb  = full_row.get("mean_calls_to_best",  float("nan"))
        not3_ctb  = not3_row.get("mean_calls_to_best", float("nan"))
        delta     = not3_ctb - full_ctb
        sign      = "+" if delta >= 0 else ""
        print(f"  {ps['name']:<20}  {sign}{delta:.2f} calls "
              f"(full={full_ctb:.1f}, no-t3={not3_ctb:.1f})")

    # ---- Fallback count ----
    llm_runs     = [r for r in raw_results if r.get("idun_env_missing") is not False]
    fallback_cnt = sum(1 for r in raw_results if r.get("fallback"))
    idun_cnt     = sum(1 for r in raw_results if r.get("idun_env_missing"))
    print(f"\nFallback summary ({len(raw_results)} total runs):")
    print(f"  Fallback runs:    {fallback_cnt} / {len(raw_results)}")
    print(f"  IDUN env missing: {idun_cnt} / {len(raw_results)}")
    if idun_cnt == len([r for r in raw_results if r["method"] != "pure-bo"]):
        print("  (All LLM runs fell back to WeightedToolPolicy — IDUN not connected)")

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
        tmp = Path(tmpdir)

        # Build libraries once, reuse across seeds.
        print("[study5] building case libraries …")
        libs: dict[str, Path | None] = {}

        for ps in _PRIOR_SETTINGS:
            if ps["speeds"] is None:
                libs[ps["name"]] = None
            else:
                libs[ps["name"]] = _build_library_for_speeds(
                    tmp, ps["speeds"], tag=ps["name"]
                )

        total_runs = N_SEEDS * len(_PRIOR_SETTINGS) * len(_METHODS)
        run_idx    = 0

        for seed in range(N_SEEDS):
            for ps in _PRIOR_SETTINGS:
                for method in _METHODS:
                    run_idx += 1
                    print(
                        f"[study5] ({run_idx:>3}/{total_runs}) "
                        f"seed={seed}  prior={ps['name']:<14}  "
                        f"method={method['name']}"
                    )

                    metrics, trace = _run_cell(ps, method, libs, seed)
                    raw_results.append(metrics)

                    trace_path = (
                        _TRACES_DIR
                        / f"study5_{ps['name']}_{method['name']}_seed{seed:02d}.json"
                    )
                    with trace_path.open("w") as fh:
                        json.dump(trace, fh, indent=2)

                    fb  = " [fallback]" if metrics.get("fallback") else ""
                    suc = " [SUCCESS]"  if metrics.get("success")  else ""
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
    print(f"\n[study5] raw results saved  → {_RAW_CSV}")

    # -----------------------------------------------------------------------
    # Compute and save summary
    # -----------------------------------------------------------------------
    groups: dict[tuple[str, str], list[dict]] = {}
    for ps in _PRIOR_SETTINGS:
        for m in _METHODS:
            groups[(ps["name"], m["name"])] = []
    for r in raw_results:
        key = (r["prior_setting"], r["method"])
        groups[key].append(r)

    summary = _compute_summary(groups)

    with _SUMMARY_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    print(f"[study5] summary saved      → {_SUMMARY_CSV}")

    # -----------------------------------------------------------------------
    # Bar plot
    # -----------------------------------------------------------------------
    plot_path = _FIGS_DIR / "study5_prior_sensitivity_barplot.png"
    _plot_barplot(summary, out_path=plot_path)
    print(f"[study5] barplot saved      → {plot_path}")

    # -----------------------------------------------------------------------
    # Console summary
    # -----------------------------------------------------------------------
    _print_summary(summary, raw_results)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_study()
