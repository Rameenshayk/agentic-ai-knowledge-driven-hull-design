import json
import math

import pytest

from planing_hull_agent.tools.t2_savitsky_full import (
    beam_froude_number,
    centre_of_pressure,
    deadrise_corrected_lift,
    estimate_full,
    flat_plate_lift_coefficient,
    ittc57_friction_coefficient,
    moment_residual_for_trim,
    solve_lambda_for_force_balance,
    solve_trim_for_moment_balance,
    target_lift_coefficient,
    wetted_geometry,
)


def _benchmark_target_cl():
    V_ms = 30.0 * 0.514444
    beam_m = 3.4
    weight_N = 7000.0 * 9.81
    rho_kg_m3 = 997.56
    cv = beam_froude_number(V_ms, beam_m)
    target = target_lift_coefficient(weight_N, rho_kg_m3, V_ms, beam_m)
    return cv, target


def test_import_succeeds():
    import planing_hull_agent.tools.t2_savitsky_full as mod
    assert mod is not None


def test_beam_froude_number_positive():
    cv = beam_froude_number(15.42, 3.4)
    assert isinstance(cv, float)
    assert math.isfinite(cv)
    assert cv > 0


def test_target_lift_coefficient_positive():
    cl = target_lift_coefficient(
        weight_N=7000 * 9.81,
        rho_kg_m3=997.56,
        V_ms=15.42,
        beam_m=3.4,
    )
    assert isinstance(cl, float)
    assert math.isfinite(cl)
    assert cl > 0


def test_flat_plate_lift_coefficient_positive():
    cl0 = flat_plate_lift_coefficient(
        tau_deg=3.0,
        lambda_ratio=2.0,
        cv=2.67,
    )
    assert isinstance(cl0, float)
    assert math.isfinite(cl0)
    assert cl0 > 0


def test_deadrise_corrected_lift_less_than_flat_plate():
    cl0 = 0.2
    clb = deadrise_corrected_lift(cl0, beta_deg=15.0)
    assert clb < cl0
    assert clb > 0


def test_deadrise_zero_returns_same_lift():
    cl0 = 0.2
    clb = deadrise_corrected_lift(cl0, beta_deg=0.0)
    assert clb == pytest.approx(cl0)


def test_centre_of_pressure_positive():
    lp = centre_of_pressure(lambda_ratio=2.0, cv=2.67, beam_m=3.4)
    assert isinstance(lp, float)
    assert math.isfinite(lp)
    assert lp > 0


def test_wetted_geometry_valid_case():
    Lk, Lc, Aw = wetted_geometry(
        tau_deg=6.0,
        lambda_ratio=2.0,
        beta_deg=10.0,
        beam_m=3.4,
    )
    assert Lk >= Lc >= 0
    assert Aw > 0
    assert math.isfinite(Lk)
    assert math.isfinite(Lc)
    assert math.isfinite(Aw)


def test_ittc57_friction_coefficient_positive():
    cf = ittc57_friction_coefficient(1.0e8)
    assert isinstance(cf, float)
    assert math.isfinite(cf)
    assert cf > 0


def test_ittc57_friction_coefficient_decreases_with_reynolds_number():
    cf_low = ittc57_friction_coefficient(1.0e6)
    cf_high = ittc57_friction_coefficient(1.0e8)
    assert cf_high < cf_low


@pytest.mark.parametrize(
    "func,args",
    [
        (beam_froude_number, (0.0, 3.4)),
        (beam_froude_number, (15.42, 0.0)),
        (target_lift_coefficient, (0.0, 997.56, 15.42, 3.4)),
        (flat_plate_lift_coefficient, (0.0, 2.0, 2.67)),
        (deadrise_corrected_lift, (0.0, 10.0)),
        (centre_of_pressure, (0.0, 2.67, 3.4)),
        (ittc57_friction_coefficient, (0.0,)),
    ],
)
def test_invalid_zero_inputs_raise_value_error(func, args):
    with pytest.raises(ValueError):
        func(*args)


def test_negative_deadrise_raises_value_error():
    with pytest.raises(ValueError):
        deadrise_corrected_lift(0.2, beta_deg=-1.0)


def test_wetted_geometry_negative_chine_length_raises():
    with pytest.raises(ValueError):
        wetted_geometry(
            tau_deg=1.0,
            lambda_ratio=0.2,
            beta_deg=25.0,
            beam_m=3.4,
        )


def test_helper_outputs_are_json_serialisable():
    cv = beam_froude_number(15.42, 3.4)
    cl_target = target_lift_coefficient(7000 * 9.81, 997.56, 15.42, 3.4)
    cl0 = flat_plate_lift_coefficient(3.0, 2.0, cv)
    clb = deadrise_corrected_lift(cl0, 10.0)
    lp = centre_of_pressure(2.0, cv, 3.4)
    Lk, Lc, Aw = wetted_geometry(6.0, 2.0, 10.0, 3.4)
    cf = ittc57_friction_coefficient(1.0e8)

    payload = {
        "cv": cv,
        "cl_target": cl_target,
        "cl0": cl0,
        "clb": clb,
        "lp": lp,
        "Lk": Lk,
        "Lc": Lc,
        "Aw": Aw,
        "cf": cf,
    }

    serialised = json.dumps(payload)
    assert isinstance(serialised, str)


def test_solve_lambda_for_force_balance_positive():
    cv, target = _benchmark_target_cl()
    lam = solve_lambda_for_force_balance(
        tau_deg=3.0,
        beta_deg=0.0,
        target_CL_beta=target,
        cv=cv,
    )
    assert isinstance(lam, float)
    assert math.isfinite(lam)
    assert lam > 0


def test_solve_lambda_reproduces_target_lift():
    cv, target = _benchmark_target_cl()
    lam = solve_lambda_for_force_balance(
        tau_deg=3.0,
        beta_deg=0.0,
        target_CL_beta=target,
        cv=cv,
    )
    CL0 = flat_plate_lift_coefficient(3.0, lam, cv)
    CLb = deadrise_corrected_lift(CL0, 0.0)
    assert CLb == pytest.approx(target, rel=1e-4)


def test_solve_lambda_increases_with_target_lift():
    cv, target = _benchmark_target_cl()
    lam_low = solve_lambda_for_force_balance(
        tau_deg=3.0,
        beta_deg=0.0,
        target_CL_beta=0.8 * target,
        cv=cv,
    )
    lam_high = solve_lambda_for_force_balance(
        tau_deg=3.0,
        beta_deg=0.0,
        target_CL_beta=1.2 * target,
        cv=cv,
    )
    assert lam_high > lam_low


def test_solve_lambda_changes_with_trim():
    cv, target = _benchmark_target_cl()
    lam_low_trim = solve_lambda_for_force_balance(
        tau_deg=2.0,
        beta_deg=0.0,
        target_CL_beta=target,
        cv=cv,
    )
    lam_high_trim = solve_lambda_for_force_balance(
        tau_deg=5.0,
        beta_deg=0.0,
        target_CL_beta=target,
        cv=cv,
    )
    assert lam_low_trim != lam_high_trim


def test_solve_lambda_invalid_target_raises():
    cv, _ = _benchmark_target_cl()
    with pytest.raises(ValueError):
        solve_lambda_for_force_balance(
            tau_deg=3.0,
            beta_deg=0.0,
            target_CL_beta=0.0,
            cv=cv,
        )


def test_solve_lambda_unbracketed_target_raises():
    cv, _ = _benchmark_target_cl()
    with pytest.raises(ValueError):
        solve_lambda_for_force_balance(
            tau_deg=3.0,
            beta_deg=0.0,
            target_CL_beta=1000.0,
            cv=cv,
            lambda_min=0.05,
            lambda_max=0.1,
        )


def test_solve_lambda_output_json_serialisable():
    cv, target = _benchmark_target_cl()
    lam = solve_lambda_for_force_balance(
        tau_deg=3.0,
        beta_deg=0.0,
        target_CL_beta=target,
        cv=cv,
    )
    assert isinstance(json.dumps({"lambda_ratio": lam}), str)


def test_moment_residual_for_trim_returns_float():
    cv, target = _benchmark_target_cl()
    residual = moment_residual_for_trim(
        tau_deg=3.0,
        beta_deg=0.0,
        target_CL_beta=target,
        cv=cv,
        beam_m=3.4,
        lcg_m=3.571,
    )
    assert isinstance(residual, float)
    assert math.isfinite(residual)


def test_moment_residual_changes_with_trim():
    cv, target = _benchmark_target_cl()
    r_low = moment_residual_for_trim(
        tau_deg=2.0,
        beta_deg=0.0,
        target_CL_beta=target,
        cv=cv,
        beam_m=3.4,
        lcg_m=3.571,
    )
    r_high = moment_residual_for_trim(
        tau_deg=5.0,
        beta_deg=0.0,
        target_CL_beta=target,
        cv=cv,
        beam_m=3.4,
        lcg_m=3.571,
    )
    assert r_low != r_high


def test_moment_residual_changes_with_lcg():
    cv, target = _benchmark_target_cl()
    r_aft = moment_residual_for_trim(
        tau_deg=3.0,
        beta_deg=0.0,
        target_CL_beta=target,
        cv=cv,
        beam_m=3.4,
        lcg_m=3.333,
    )
    r_forward = moment_residual_for_trim(
        tau_deg=3.0,
        beta_deg=0.0,
        target_CL_beta=target,
        cv=cv,
        beam_m=3.4,
        lcg_m=4.047,
    )
    assert r_aft != r_forward
    assert r_forward < r_aft


def test_moment_residual_invalid_lcg_raises():
    cv, target = _benchmark_target_cl()
    with pytest.raises(ValueError):
        moment_residual_for_trim(
            tau_deg=3.0,
            beta_deg=0.0,
            target_CL_beta=target,
            cv=cv,
            beam_m=3.4,
            lcg_m=0.0,
        )


def test_solve_trim_for_moment_balance_returns_positive_trim():
    cv, target = _benchmark_target_cl()
    tau = solve_trim_for_moment_balance(
        beta_deg=0.0,
        target_CL_beta=target,
        cv=cv,
        beam_m=3.4,
        lcg_m=3.571,
    )
    assert isinstance(tau, float)
    assert math.isfinite(tau)
    assert tau > 0


def test_solve_trim_residual_near_zero():
    cv, target = _benchmark_target_cl()
    tau = solve_trim_for_moment_balance(
        beta_deg=0.0,
        target_CL_beta=target,
        cv=cv,
        beam_m=3.4,
        lcg_m=3.571,
    )
    residual = moment_residual_for_trim(
        tau_deg=tau,
        beta_deg=0.0,
        target_CL_beta=target,
        cv=cv,
        beam_m=3.4,
        lcg_m=3.571,
    )
    assert abs(residual) < 1e-4


def test_solve_trim_changes_with_lcg():
    cv, target = _benchmark_target_cl()
    tau_aft = solve_trim_for_moment_balance(
        beta_deg=0.0,
        target_CL_beta=target,
        cv=cv,
        beam_m=3.4,
        lcg_m=3.333,
    )
    tau_forward = solve_trim_for_moment_balance(
        beta_deg=0.0,
        target_CL_beta=target,
        cv=cv,
        beam_m=3.4,
        lcg_m=4.047,
    )
    assert tau_aft != tau_forward


def test_solve_trim_output_json_serialisable():
    cv, target = _benchmark_target_cl()
    tau = solve_trim_for_moment_balance(
        beta_deg=0.0,
        target_CL_beta=target,
        cv=cv,
        beam_m=3.4,
        lcg_m=3.571,
    )
    assert isinstance(json.dumps({"trim_deg": tau}), str)


def test_estimate_full_returns_ok():
    result = estimate_full(
        deadrise_deg=0.0,
        speed_kn=30.0,
        displacement_kg=7000.0,
        beam_m=3.4,
        lcg_m=3.571,
        rho_kg_m3=997.56,
    )

    assert result["status"] == "ok"
    assert result["resistance_N"] > 0
    assert result["trim_deg"] > 0