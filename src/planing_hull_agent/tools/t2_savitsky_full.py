"""
t2_savitsky_full.py

Helper equations for a fuller Savitsky-style planing hull model.

This file contains Savitsky helper equations and staged solver utilities.
The implementation is being built incrementally: helper equations,
force-balance solving, moment residuals, and trim solving.
"""

from __future__ import annotations

import math


G = 9.81


def _require_positive(name: str, value: float) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _require_nonnegative(name: str, value: float) -> None:
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def beam_froude_number(V_ms: float, beam_m: float) -> float:
    """Beam Froude number: Cv = V / sqrt(g b)."""
    _require_positive("V_ms", V_ms)
    _require_positive("beam_m", beam_m)
    return V_ms / math.sqrt(G * beam_m)


def target_lift_coefficient(
    weight_N: float,
    rho_kg_m3: float,
    V_ms: float,
    beam_m: float,
) -> float:
    """Target lift coefficient from force equilibrium."""
    _require_positive("weight_N", weight_N)
    _require_positive("rho_kg_m3", rho_kg_m3)
    _require_positive("V_ms", V_ms)
    _require_positive("beam_m", beam_m)
    return weight_N / (0.5 * rho_kg_m3 * V_ms**2 * beam_m**2)


def flat_plate_lift_coefficient(
    tau_deg: float,
    lambda_ratio: float,
    cv: float,
) -> float:
    """
    Savitsky flat-plate lift coefficient.

    CL0 = tau^1.1 * (0.012 sqrt(lambda) + 0.0055 lambda^2.5 / Cv^2)

    tau is in degrees in Savitsky's original regression.
    """
    _require_positive("tau_deg", tau_deg)
    _require_positive("lambda_ratio", lambda_ratio)
    _require_positive("cv", cv)

    return tau_deg**1.1 * (
        0.012 * math.sqrt(lambda_ratio)
        + 0.0055 * lambda_ratio**2.5 / cv**2
    )


def deadrise_corrected_lift(CL0: float, beta_deg: float) -> float:
    """
    Savitsky deadrise correction.

    CL_beta = CL0 - 0.0065 * beta * CL0^0.6
    """
    _require_positive("CL0", CL0)
    _require_nonnegative("beta_deg", beta_deg)

    CL_beta = CL0 - 0.0065 * beta_deg * CL0**0.6
    if CL_beta <= 0:
        raise ValueError("deadrise correction produced non-positive lift")
    return CL_beta


def solve_lambda_for_force_balance(
    *,
    tau_deg: float,
    beta_deg: float,
    target_CL_beta: float,
    cv: float,
    lambda_min: float = 0.05,
    lambda_max: float = 10.0,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> float:
    """
    Solve for lambda_ratio such that Savitsky CL_beta matches target_CL_beta.

    Uses bisection on lambda_ratio for fixed trim angle tau_deg.
    """
    _require_positive("tau_deg", tau_deg)
    _require_nonnegative("beta_deg", beta_deg)
    _require_positive("target_CL_beta", target_CL_beta)
    _require_positive("cv", cv)
    _require_positive("lambda_min", lambda_min)
    _require_positive("lambda_max", lambda_max)

    if lambda_min >= lambda_max:
        raise ValueError("lambda_min must be smaller than lambda_max")
    if tol <= 0:
        raise ValueError("tol must be positive")
    if max_iter <= 0:
        raise ValueError("max_iter must be positive")

    def residual(lambda_ratio: float) -> float:
        CL0 = flat_plate_lift_coefficient(tau_deg, lambda_ratio, cv)
        CLb = deadrise_corrected_lift(CL0, beta_deg)
        return CLb - target_CL_beta

    f_min = residual(lambda_min)
    f_max = residual(lambda_max)

    if f_min == 0:
        return lambda_min
    if f_max == 0:
        return lambda_max

    if f_min * f_max > 0:
        raise ValueError(
            "target_CL_beta is not bracketed within lambda_min/lambda_max"
        )

    lo = lambda_min
    hi = lambda_max

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = residual(mid)

        if abs(f_mid) < tol:
            return mid

        if f_min * f_mid <= 0:
            hi = mid
            f_max = f_mid
        else:
            lo = mid
            f_min = f_mid

    return 0.5 * (lo + hi)


def centre_of_pressure(
    lambda_ratio: float,
    cv: float,
    beam_m: float,
) -> float:
    """
    Centre of dynamic pressure from transom.

    lp = b * lambda * [0.75 - 1 / (5.21 Cv^2 / lambda^2 + 2.39)]
    """
    _require_positive("lambda_ratio", lambda_ratio)
    _require_positive("cv", cv)
    _require_positive("beam_m", beam_m)

    bracket = 0.75 - 1.0 / (5.21 * cv**2 / lambda_ratio**2 + 2.39)
    lp = beam_m * lambda_ratio * bracket

    if lp <= 0:
        raise ValueError("centre of pressure is non-positive")
    return lp


def wetted_geometry(
    tau_deg: float,
    lambda_ratio: float,
    beta_deg: float,
    beam_m: float,
) -> tuple[float, float, float]:
    """
    Wetted keel length, chine length, and bottom area.

    Lk = b * (lambda + tan(beta)/(2 tan(tau)))
    Lc = b * (lambda - tan(beta)/(2 tan(tau)))
    Aw = b^2 * lambda / cos(beta)

    Returns:
        (Lk_m, Lc_m, Aw_m2)
    """
    _require_positive("tau_deg", tau_deg)
    _require_positive("lambda_ratio", lambda_ratio)
    _require_nonnegative("beta_deg", beta_deg)
    _require_positive("beam_m", beam_m)

    tau = math.radians(tau_deg)
    beta = math.radians(beta_deg)

    tan_tau = math.tan(tau)
    if tan_tau <= 0:
        raise ValueError("tan(tau) must be positive")

    geom_term = math.tan(beta) / (2.0 * tan_tau)

    Lk = beam_m * (lambda_ratio + geom_term)
    Lc = beam_m * (lambda_ratio - geom_term)

    if Lk <= 0:
        raise ValueError("wetted keel length is non-positive")
    if Lc < 0:
        raise ValueError("wetted chine length is negative")

    cos_beta = math.cos(beta)
    if cos_beta <= 0:
        raise ValueError("cos(beta) must be positive")

    Aw = beam_m**2 * lambda_ratio / cos_beta

    if Aw <= 0:
        raise ValueError("wetted area is non-positive")

    return Lk, Lc, Aw


def ittc57_friction_coefficient(Re: float) -> float:
    """ITTC-57 friction coefficient."""
    _require_positive("Re", Re)
    if Re <= 100:
        raise ValueError("Reynolds number too small for ITTC-57")

    denom = (math.log10(Re) - 2.0) ** 2
    if denom <= 0:
        raise ValueError("invalid ITTC-57 denominator")

    return 0.075 / denom


def moment_residual_for_trim(
    *,
    tau_deg: float,
    beta_deg: float,
    target_CL_beta: float,
    cv: float,
    beam_m: float,
    lcg_m: float,
) -> float:
    """
    Moment residual for a fixed trim angle.

    Solves lambda_ratio from force balance, then computes the
    centre of pressure location. The simplified equilibrium condition is:

        residual = lp - lcg_m

    where both lp and lcg_m are measured from the transom.
    """
    _require_positive("tau_deg", tau_deg)
    _require_nonnegative("beta_deg", beta_deg)
    _require_positive("target_CL_beta", target_CL_beta)
    _require_positive("cv", cv)
    _require_positive("beam_m", beam_m)
    _require_positive("lcg_m", lcg_m)

    lambda_ratio = solve_lambda_for_force_balance(
        tau_deg=tau_deg,
        beta_deg=beta_deg,
        target_CL_beta=target_CL_beta,
        cv=cv,
    )

    lp_m = centre_of_pressure(
        lambda_ratio=lambda_ratio,
        cv=cv,
        beam_m=beam_m,
    )

    return lp_m - lcg_m


def solve_trim_for_moment_balance(
    *,
    beta_deg: float,
    target_CL_beta: float,
    cv: float,
    beam_m: float,
    lcg_m: float,
    tau_min_deg: float = 0.5,
    tau_max_deg: float = 15.0,
    tol: float = 1e-5,
    max_iter: int = 100,
) -> float:
    """
    Solve trim angle from the simplified Savitsky moment balance.

    The residual is:

        lp(tau) - lcg_m

    where lp is the centre of dynamic pressure from the transom.
    Bisection is used over tau_deg.
    """
    _require_nonnegative("beta_deg", beta_deg)
    _require_positive("target_CL_beta", target_CL_beta)
    _require_positive("cv", cv)
    _require_positive("beam_m", beam_m)
    _require_positive("lcg_m", lcg_m)
    _require_positive("tau_min_deg", tau_min_deg)
    _require_positive("tau_max_deg", tau_max_deg)

    if tau_min_deg >= tau_max_deg:
        raise ValueError("tau_min_deg must be smaller than tau_max_deg")
    if tol <= 0:
        raise ValueError("tol must be positive")
    if max_iter <= 0:
        raise ValueError("max_iter must be positive")

    def residual(tau_deg: float) -> float:
        return moment_residual_for_trim(
            tau_deg=tau_deg,
            beta_deg=beta_deg,
            target_CL_beta=target_CL_beta,
            cv=cv,
            beam_m=beam_m,
            lcg_m=lcg_m,
        )

    # Not every trim angle admits a force-balance lambda solution.  In
    # particular, very high trim values can make the target lift coefficient
    # fall outside the lambda bracket.  Therefore, first scan the requested
    # trim interval and keep only valid residual evaluations, then bisect the
    # first sign-changing sub-interval.
    n_scan = 80
    valid_points: list[tuple[float, float]] = []
    for i in range(n_scan + 1):
        tau = tau_min_deg + (tau_max_deg - tau_min_deg) * i / n_scan
        try:
            f_tau = residual(tau)
        except ValueError:
            continue
        if abs(f_tau) < tol:
            return tau
        valid_points.append((tau, f_tau))

    if len(valid_points) < 2:
        raise ValueError(
            "moment residual could not be evaluated over enough trim points"
        )

    bracket: tuple[float, float, float, float] | None = None
    for (tau_a, f_a), (tau_b, f_b) in zip(valid_points, valid_points[1:]):
        if f_a * f_b <= 0:
            bracket = (tau_a, tau_b, f_a, f_b)
            break

    if bracket is None:
        raise ValueError(
            "moment residual is not bracketed within tau_min_deg/tau_max_deg"
        )

    lo, hi, f_min, _f_max = bracket

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = residual(mid)

        if abs(f_mid) < tol:
            return mid

        if f_min * f_mid <= 0:
            hi = mid
            f_max = f_mid
        else:
            lo = mid
            f_min = f_mid

    return 0.5 * (lo + hi)


# ---------------------------------------------------------
# Full staged Savitsky resistance estimate
def estimate_full(
    *,
    deadrise_deg: float,
    speed_kn: float,
    displacement_kg: float,
    beam_m: float,
    lcg_m: float,
    rho_kg_m3: float = 1025.0,
    nu_m2_s: float = 1.0e-6,
) -> dict:
    """
    Estimate planing-hull resistance using the staged Savitsky solver.

    This function combines the helper equations into a complete low-fidelity
    resistance estimate:

    1. Convert speed and displacement to SI units.
    2. Compute beam Froude number and target lift coefficient.
    3. Solve trim from the simplified moment balance.
    4. Solve wetted length ratio from force balance.
    5. Compute wetted geometry, friction resistance, pressure resistance,
       and total resistance.

    The current moment balance is simplified as lp ~= lcg_m.  VCG and thrust
    effects are not yet included, so the result should be treated as a
    low-fidelity physics advisor rather than ground truth.
    """
    _require_nonnegative("deadrise_deg", deadrise_deg)
    _require_positive("speed_kn", speed_kn)
    _require_positive("displacement_kg", displacement_kg)
    _require_positive("beam_m", beam_m)
    _require_positive("lcg_m", lcg_m)
    _require_positive("rho_kg_m3", rho_kg_m3)
    _require_positive("nu_m2_s", nu_m2_s)

    V_ms = speed_kn * 0.514444
    weight_N = displacement_kg * G

    cv = beam_froude_number(V_ms, beam_m)
    target_CL_beta = target_lift_coefficient(
        weight_N=weight_N,
        rho_kg_m3=rho_kg_m3,
        V_ms=V_ms,
        beam_m=beam_m,
    )

    trim_deg = solve_trim_for_moment_balance(
        beta_deg=deadrise_deg,
        target_CL_beta=target_CL_beta,
        cv=cv,
        beam_m=beam_m,
        lcg_m=lcg_m,
    )

    lambda_ratio = solve_lambda_for_force_balance(
        tau_deg=trim_deg,
        beta_deg=deadrise_deg,
        target_CL_beta=target_CL_beta,
        cv=cv,
    )

    Lk_m, Lc_m, Aw_m2 = wetted_geometry(
        tau_deg=trim_deg,
        lambda_ratio=lambda_ratio,
        beta_deg=deadrise_deg,
        beam_m=beam_m,
    )

    Re = V_ms * Lk_m / nu_m2_s
    Cf = ittc57_friction_coefficient(Re)

    friction_resistance_N = 0.5 * rho_kg_m3 * V_ms**2 * Aw_m2 * Cf
    pressure_resistance_N = weight_N * math.tan(math.radians(trim_deg))
    resistance_N = friction_resistance_N + pressure_resistance_N

    cp_location_m = centre_of_pressure(
        lambda_ratio=lambda_ratio,
        cv=cv,
        beam_m=beam_m,
    )

    return {
        "status": "ok",
        "tool_name": "t2_savitsky_full",
        "resistance_N": resistance_N,
        "friction_resistance_N": friction_resistance_N,
        "pressure_resistance_N": pressure_resistance_N,
        "trim_deg": trim_deg,
        "lambda_ratio": lambda_ratio,
        "beam_froude_number": cv,
        "target_CL_beta": target_CL_beta,
        "Lk_m": Lk_m,
        "Lc_m": Lc_m,
        "Aw_m2": Aw_m2,
        "Re": Re,
        "Cf": Cf,
        "cp_location_m": cp_location_m,
        "lcg_m": lcg_m,
        "warnings": [
            "Simplified moment balance: VCG and thrust-line effects are not included."
        ],
    }
