"""
scripts/validate_savitsky.py — Validate T2 Savitsky against OMAE2026 benchmark.

Benchmark hull (OMAE2026 flat-hull case):
  beam_m          = 3.4 m
  displacement_kg = 7000 kg
  rho_kg_m3       = 997.56 kg/m³  (near-fresh water)
  speed_kn        = 30 kn
  reference Savitsky resistance = 9 889 N
  reference CFD resistance      = 9 594 N

T2 is a simplified Savitsky-inspired physics advisor used as a prior for the
LLM agent and Bayesian Optimisation surrogate.  It is NOT a full nonlinear
iterative solver; this script quantifies its accuracy so the agent team can
reason about how much to trust T2 priors.

The primary validation point is 0° deadrise because the OMAE flat hull
(β = 0°) is the closest available reference geometry.

No external files are read; all parameters are hard-coded benchmark constants.
"""

from __future__ import annotations

from planing_hull_agent.tools.t2_savitsky import estimate

# ---------------------------------------------------------------------------
# Benchmark constants (OMAE2026 flat-hull paper)
# ---------------------------------------------------------------------------

BENCHMARK = dict(
    beam_m          = 3.4,
    displacement_kg = 7_000.0,
    rho_kg_m3       = 997.56,
    speed_kn        = 30.0,
)

REF_SAVITSKY_N: float = 9_889.0   # Savitsky resistance from paper, N
REF_CFD_N:      float = 9_594.0   # CFD resistance from paper, N

DEADRISE_VALUES: list[float] = [0.0, 4.0, 8.0, 12.0, 16.0, 18.0]


# ---------------------------------------------------------------------------
# Core validation function (importable, no I/O)
# ---------------------------------------------------------------------------

def validate(
    deadrise_values: list[float] = DEADRISE_VALUES,
    ref_savitsky_N: float        = REF_SAVITSKY_N,
    **benchmark_kw,
) -> list[dict]:
    """
    Run T2 Savitsky for each deadrise angle and compute error vs reference.

    Parameters
    ----------
    deadrise_values : list[float]
        Deadrise angles to evaluate in degrees.
    ref_savitsky_N : float
        Reference Savitsky resistance in N.  Used for percent-error column.
    **benchmark_kw
        Hull geometry and speed overrides; default values come from BENCHMARK.

    Returns
    -------
    list[dict]
        One dict per deadrise angle with keys:
          deadrise_deg, resistance_N, trim_deg, error_vs_ref_savitsky_%
        Plus ``warnings`` from T2 and ``status`` for diagnostic checks.
    """
    params = {**BENCHMARK, **benchmark_kw}
    rows: list[dict] = []

    for beta in deadrise_values:
        result = estimate(deadrise_deg=beta, **params)
        if result["status"] != "ok":
            rows.append({
                "deadrise_deg":             beta,
                "resistance_N":             None,
                "trim_deg":                 None,
                "error_vs_ref_savitsky_%":  None,
                "status":                   result["status"],
                "warnings":                 result.get("warnings", []),
            })
            continue

        resistance = result["resistance_N"]
        trim       = result["trim_deg"]
        pct_error  = (resistance - ref_savitsky_N) / ref_savitsky_N * 100.0

        rows.append({
            "deadrise_deg":             beta,
            "resistance_N":             resistance,
            "trim_deg":                 trim,
            "error_vs_ref_savitsky_%":  pct_error,
            "status":                   "ok",
            "warnings":                 result.get("warnings", []),
        })

    return rows


# ---------------------------------------------------------------------------
# Formatted table printer
# ---------------------------------------------------------------------------

def _print_table(rows: list[dict]) -> None:
    header = (
        f"{'deadrise_deg':>13s}  "
        f"{'resistance_N':>14s}  "
        f"{'trim_deg':>10s}  "
        f"{'error_vs_ref_%':>16s}"
    )
    separator = "-" * len(header)

    print()
    print("T2 Savitsky  —  OMAE2026 benchmark validation")
    print(f"  Benchmark hull : beam={BENCHMARK['beam_m']} m, "
          f"displacement={BENCHMARK['displacement_kg']:.0f} kg, "
          f"rho={BENCHMARK['rho_kg_m3']} kg/m³, "
          f"speed={BENCHMARK['speed_kn']} kn")
    print(f"  Reference (Savitsky paper) : {REF_SAVITSKY_N:.0f} N")
    print(f"  Reference (CFD)            : {REF_CFD_N:.0f} N")
    print()
    print(header)
    print(separator)

    for row in rows:
        if row["resistance_N"] is None:
            print(
                f"  {row['deadrise_deg']:>11.1f}°  "
                f"{'ERROR':>14s}  "
                f"{'—':>10s}  "
                f"{'—':>16s}"
            )
        else:
            print(
                f"  {row['deadrise_deg']:>11.1f}°  "
                f"  {row['resistance_N']:>12.0f}  "
                f"  {row['trim_deg']:>8.2f}°  "
                f"  {row['error_vs_ref_savitsky_%']:>+13.1f}%"
            )
            if row["warnings"]:
                for w in row["warnings"]:
                    print(f"    ⚠  {w}")

    print(separator)


def _print_interpretation(rows: list[dict]) -> None:
    # Find 0° row
    zero_row = next((r for r in rows if r["deadrise_deg"] == 0.0), None)
    if zero_row is None or zero_row["resistance_N"] is None:
        print("\nCould not compute 0° interpretation.")
        return

    r0   = zero_row["resistance_N"]
    err0 = zero_row["error_vs_ref_savitsky_%"]

    print()
    print("Interpretation")
    print(f"  0° deadrise  →  T2 = {r0:.0f} N  vs  ref Savitsky = {REF_SAVITSKY_N:.0f} N "
          f"  ({err0:+.1f}%)")
    print(f"               →  T2 = {r0:.0f} N  vs  ref CFD      = {REF_CFD_N:.0f} N "
          f"  ({(r0 - REF_CFD_N) / REF_CFD_N * 100:+.1f}%)")
    print()

    abs_err = abs(err0)
    if abs_err <= 5.0:
        verdict = "Excellent agreement (≤ 5 %).  T2 prior is reliable at this condition."
    elif abs_err <= 15.0:
        verdict = (
            "Moderate agreement (5–15 %).  T2 is a useful rough prior; "
            "T4 ORCA3D evaluations are required to refine estimates."
        )
    elif abs_err <= 30.0:
        verdict = (
            "Poor agreement (15–30 %).  T2 gives the correct order of magnitude "
            "and resistance trend but should not be used for design decisions."
        )
    else:
        verdict = (
            "Large discrepancy (> 30 %).  T2 may be outside its validity envelope "
            "for this hull geometry or speed.  Do not use as a prior."
        )

    print(f"  Verdict: {verdict}")
    print()
    print(
        "  Note: T2 uses a simplified (non-iterative) Savitsky formulation.  "
        "It is intended as a warm-start physics prior for the agent, "
        "not as a substitute for ORCA3D hydrodynamic evaluation."
    )
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    rows = validate()
    _print_table(rows)
    _print_interpretation(rows)


if __name__ == "__main__":
    main()
