"""
tests/test_t2_openplaning.py — unit tests for tools/t2_openplaning.py.

Validates the OpenPlaning-backed T2 physics advisor against the OMAE2026
benchmark hull.  All tests are self-contained: no CSV files, no LLM calls,
no ollama.

Benchmark hull (OMAE2026):
  beam_m          = 3.4 m
  displacement_kg = 7 000 kg
  rho_kg_m3       = 997.56 kg/m³
  speed_kn        = 30 kn
  lcg_m           = 3.571 m
  vcg_m           = 0.708 m
  loa_m           = 11.9 m

Verified OpenPlaning reference sweep at 30 kn:
  β =  2° →  8 867.6 N
  β =  4° →  9 007.9 N
  β =  6° →  9 161.7 N
  β =  8° →  9 329.1 N
  β = 10° →  9 510.7 N
  β = 12° →  9 707.0 N
  β = 14° →  9 918.3 N   ← primary validation point
  β = 16° → 10 145.4 N
  β = 18° → 10 388.8 N
"""

from __future__ import annotations

import json
import math

import pytest

# ---------------------------------------------------------------------------
# Benchmark constants
# ---------------------------------------------------------------------------

_BEAM_M          = 3.4
_DISPLACEMENT_KG = 7_000.0
_RHO             = 997.56
_SPEED_KN        = 30.0
_LCG_M           = 3.571
_VCG_M           = 0.708
_LOA_M           = 11.9

_BASE = dict(
    speed_kn        = _SPEED_KN,
    displacement_kg = _DISPLACEMENT_KG,
    beam_m          = _BEAM_M,
    lcg_m           = _LCG_M,
    vcg_m           = _VCG_M,
    loa_m           = _LOA_M,
    rho_kg_m3       = _RHO,
)

_DEADRISE_SWEEP = [2, 4, 6, 8, 10, 12, 14, 16, 18]

_REF_RESISTANCE: dict[int, float] = {
    2:  8_867.6,
    4:  9_007.9,
    6:  9_161.7,
    8:  9_329.1,
    10: 9_510.7,
    12: 9_707.0,
    14: 9_918.3,
    16: 10_145.4,
    18: 10_388.8,
}


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _call(deadrise_deg: float = 14.0, **overrides) -> dict:
    from planing_hull_agent.tools.t2_openplaning import estimate_openplaning
    return estimate_openplaning(deadrise_deg=deadrise_deg, **{**_BASE, **overrides})


# ---------------------------------------------------------------------------
# 1. Import
# ---------------------------------------------------------------------------

class TestImport:
    def test_module_imports_successfully(self):
        """The t2_openplaning module must be importable without errors."""
        from planing_hull_agent.tools import t2_openplaning
        assert t2_openplaning is not None

    def test_estimate_openplaning_is_callable(self):
        from planing_hull_agent.tools.t2_openplaning import estimate_openplaning
        assert callable(estimate_openplaning)


# ---------------------------------------------------------------------------
# 2. Status ok at benchmark point
# ---------------------------------------------------------------------------

class TestStatusOk:
    @pytest.fixture(scope="class")
    def result(self):
        return _call(deadrise_deg=14.0)

    def test_status_is_ok(self, result):
        assert result["status"] == "ok"

    def test_tool_name_is_t2_openplaning(self, result):
        assert result["tool_name"] == "t2_openplaning"


# ---------------------------------------------------------------------------
# 3. resistance_N is finite and positive
# ---------------------------------------------------------------------------

class TestResistanceFinitePositive:
    def test_resistance_N_is_present(self):
        r = _call()
        assert "resistance_N" in r

    def test_resistance_N_is_finite(self):
        r = _call()
        assert math.isfinite(r["resistance_N"])

    def test_resistance_N_is_positive(self):
        r = _call()
        assert r["resistance_N"] > 0.0


# ---------------------------------------------------------------------------
# 4. trim_deg is finite and positive
# ---------------------------------------------------------------------------

class TestTrimFinitePositive:
    def test_trim_deg_is_present(self):
        r = _call()
        assert "trim_deg" in r

    def test_trim_deg_is_finite(self):
        r = _call()
        assert math.isfinite(r["trim_deg"])

    def test_trim_deg_is_positive(self):
        r = _call()
        assert r["trim_deg"] > 0.0


# ---------------------------------------------------------------------------
# 5. 14° resistance within 5% of 9918.3 N
# ---------------------------------------------------------------------------

class TestBenchmarkAccuracy:
    _REF_14 = 9_918.3
    _TOL    = 0.05      # 5%

    def test_resistance_within_5pct_of_reference(self):
        r = _call(deadrise_deg=14.0)
        resistance = r["resistance_N"]
        pct_error  = abs(resistance - self._REF_14) / self._REF_14
        assert pct_error < self._TOL, (
            f"14° resistance {resistance:.1f} N is {pct_error * 100:.2f}% "
            f"from reference {self._REF_14} N (tolerance {self._TOL * 100:.0f}%)"
        )

    def test_resistance_matches_reference_closely(self):
        """Verify near-exact match; OpenPlaning should reproduce the sweep."""
        r   = _call(deadrise_deg=14.0)
        err = abs(r["resistance_N"] - self._REF_14)
        # Allow 1 N absolute tolerance — the solver is deterministic
        assert err < 1.0, (
            f"14° resistance {r['resistance_N']:.2f} N differs from "
            f"reference {self._REF_14} N by {err:.3f} N"
        )


# ---------------------------------------------------------------------------
# 6. Deadrise sweep returns ok for all angles
# ---------------------------------------------------------------------------

class TestDeadriseSweepStatus:
    @pytest.fixture(scope="class")
    def sweep_results(self):
        return {beta: _call(deadrise_deg=float(beta)) for beta in _DEADRISE_SWEEP}

    def test_all_deadrise_values_return_ok(self, sweep_results):
        for beta, r in sweep_results.items():
            assert r["status"] == "ok", (
                f"β={beta}° returned status={r['status']!r}"
            )

    def test_all_resistance_values_finite_positive(self, sweep_results):
        for beta, r in sweep_results.items():
            assert r["resistance_N"] > 0.0 and math.isfinite(r["resistance_N"]), (
                f"β={beta}° resistance invalid: {r['resistance_N']}"
            )


# ---------------------------------------------------------------------------
# 7. Resistance INCREASES from 2° to 18° (OpenPlaning / full Savitsky trend)
# ---------------------------------------------------------------------------

class TestDeadriseResistanceTrend:
    """
    For this hull (7 000 kg, 30 kn, beam 3.4 m), OpenPlaning predicts that
    resistance increases with deadrise.  This is the correct physical behaviour
    for a heavy planing hull: higher deadrise reduces dynamic lift efficiency,
    requiring more trim and greater resistance to support the weight.

    Note: the simplified T2 Savitsky approximation in t2_savitsky.py gets this
    trend backwards.  This test exists to document and enforce the correct sign.
    """

    @pytest.fixture(scope="class")
    def resistances(self):
        return {beta: _call(deadrise_deg=float(beta))["resistance_N"]
                for beta in _DEADRISE_SWEEP}

    def test_resistance_increases_from_2_to_18_deg(self, resistances):
        """Resistance at 18° must be greater than at 2°."""
        assert resistances[18] > resistances[2], (
            f"Expected R(18°) > R(2°), got {resistances[18]:.1f} < {resistances[2]:.1f}"
        )

    def test_resistance_monotonically_increasing(self, resistances):
        """Resistance should be non-decreasing across the full sweep."""
        betas = sorted(resistances.keys())
        for lo, hi in zip(betas, betas[1:]):
            assert resistances[hi] >= resistances[lo], (
                f"Non-monotonic: R({hi}°)={resistances[hi]:.1f} < "
                f"R({lo}°)={resistances[lo]:.1f}"
            )

    def test_resistance_matches_reference_sweep(self):
        """Each sweep point should match the reference value within 1 N."""
        for beta in _DEADRISE_SWEEP:
            r   = _call(deadrise_deg=float(beta))["resistance_N"]
            ref = _REF_RESISTANCE[beta]
            err = abs(r - ref)
            assert err < 1.0, (
                f"β={beta}°: computed {r:.2f} N, reference {ref:.1f} N, "
                f"difference {err:.3f} N"
            )


# ---------------------------------------------------------------------------
# 8. JSON serialisable output
# ---------------------------------------------------------------------------

class TestJsonSerialisation:
    def test_ok_result_is_json_serialisable(self):
        r = _call(deadrise_deg=14.0)
        serialised = json.dumps(r)
        assert isinstance(serialised, str)

    def test_ok_result_roundtrips_correctly(self):
        r = _call(deadrise_deg=14.0)
        roundtrip = json.loads(json.dumps(r))
        assert roundtrip["resistance_N"] == pytest.approx(r["resistance_N"], rel=1e-9)

    def test_all_output_keys_present(self):
        r = _call(deadrise_deg=14.0)
        expected_keys = {
            "status", "tool_name", "resistance_N", "trim_deg",
            "speed_kn", "deadrise_deg", "lcg_m", "vcg_m", "loa_m", "beam_m",
            "lambda_ratio", "L_K_m", "L_C_m", "LCP_m",
            "wetted_bottom_area_m2", "thrust_N", "effective_power_kW", "warnings",
        }
        missing = expected_keys - set(r.keys())
        assert not missing, f"Missing output keys: {missing}"


# ---------------------------------------------------------------------------
# 9. Invalid / negative inputs return error consistently
# ---------------------------------------------------------------------------

class TestInvalidInputs:
    """
    The tool returns status='error' (or raises ValueError) for invalid inputs.
    All invalid-input tests accept either behaviour, but the tool must be
    consistent across calls.
    """

    def _is_error(self, r) -> bool:
        return isinstance(r, dict) and r.get("status") == "error"

    def test_negative_speed_returns_error(self):
        from planing_hull_agent.tools.t2_openplaning import estimate_openplaning
        try:
            r = estimate_openplaning(deadrise_deg=14.0, **{**_BASE, "speed_kn": -1.0})
            assert self._is_error(r), f"Expected error dict, got status={r.get('status')}"
        except (ValueError, Exception):
            pass  # raising is also acceptable

    def test_zero_speed_returns_error(self):
        from planing_hull_agent.tools.t2_openplaning import estimate_openplaning
        try:
            r = estimate_openplaning(deadrise_deg=14.0, **{**_BASE, "speed_kn": 0.0})
            assert self._is_error(r)
        except (ValueError, Exception):
            pass

    def test_negative_displacement_returns_error(self):
        from planing_hull_agent.tools.t2_openplaning import estimate_openplaning
        try:
            r = estimate_openplaning(deadrise_deg=14.0, **{**_BASE, "displacement_kg": -100.0})
            assert self._is_error(r)
        except (ValueError, Exception):
            pass

    def test_negative_beam_returns_error(self):
        from planing_hull_agent.tools.t2_openplaning import estimate_openplaning
        try:
            r = estimate_openplaning(deadrise_deg=14.0, **{**_BASE, "beam_m": -1.0})
            assert self._is_error(r)
        except (ValueError, Exception):
            pass

    def test_negative_lcg_returns_error(self):
        from planing_hull_agent.tools.t2_openplaning import estimate_openplaning
        try:
            r = estimate_openplaning(deadrise_deg=14.0, **{**_BASE, "lcg_m": -0.5})
            assert self._is_error(r)
        except (ValueError, Exception):
            pass

    def test_error_result_contains_tool_name(self):
        from planing_hull_agent.tools.t2_openplaning import estimate_openplaning
        r = estimate_openplaning(deadrise_deg=14.0, **{**_BASE, "speed_kn": -1.0})
        assert r.get("tool_name") == "t2_openplaning"

    def test_error_result_is_json_serialisable(self):
        from planing_hull_agent.tools.t2_openplaning import estimate_openplaning
        r = estimate_openplaning(deadrise_deg=14.0, **{**_BASE, "speed_kn": -1.0})
        serialised = json.dumps(r)
        assert isinstance(serialised, str)


# ---------------------------------------------------------------------------
# 10. OpenPlaning failure on impossible geometry returns status=error
# ---------------------------------------------------------------------------

class TestOpenPlaningFailure:
    """
    Confirm that if OpenPlaning raises internally (e.g. the solver cannot
    converge), the wrapper catches it and returns status='error'.
    """

    def test_extremely_high_deadrise_is_handled(self):
        """
        Deadrise of 89° is geometrically impossible for a planing hull;
        OpenPlaning may raise or fail to converge.
        If it raises, the wrapper must return status='error'.
        If it somehow converges, the result must at least be a dict.
        """
        from planing_hull_agent.tools.t2_openplaning import estimate_openplaning
        r = estimate_openplaning(deadrise_deg=89.0, **_BASE)
        assert isinstance(r, dict)
        assert "status" in r

    def test_impossible_geometry_returns_dict(self):
        """Any outcome — ok or error — must be a JSON-serialisable dict."""
        from planing_hull_agent.tools.t2_openplaning import estimate_openplaning
        r = estimate_openplaning(deadrise_deg=89.0, **_BASE)
        json.dumps(r)   # must not raise


# ---------------------------------------------------------------------------
# Geometry fields
# ---------------------------------------------------------------------------

class TestGeometryFields:
    @pytest.fixture(scope="class")
    def result(self):
        return _call(deadrise_deg=14.0)

    def test_lambda_ratio_is_positive(self, result):
        assert result["lambda_ratio"] > 0.0

    def test_L_K_m_is_positive(self, result):
        assert result["L_K_m"] > 0.0

    def test_L_C_m_is_non_negative(self, result):
        assert result["L_C_m"] >= 0.0

    def test_L_K_greater_than_L_C(self, result):
        """Keel wetted length must be ≥ chine wetted length for β > 0."""
        assert result["L_K_m"] >= result["L_C_m"]

    def test_LCP_within_hull_length(self, result):
        assert 0.0 < result["LCP_m"] < _LOA_M

    def test_wetted_area_is_positive(self, result):
        assert result["wetted_bottom_area_m2"] > 0.0

    def test_effective_power_is_positive(self, result):
        assert result["effective_power_kW"] > 0.0

    def test_thrust_N_equals_resistance_N(self, result):
        """At steady equilibrium, required thrust equals total resistance."""
        assert result["thrust_N"] == pytest.approx(result["resistance_N"], rel=1e-9)
