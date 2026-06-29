"""
tests/test_t2_savitsky.py — unit tests for t2_savitsky.

All inputs are constructed directly.
No CSV files are read; no LLM or ollama calls are made.
"""

import json
import math

import pytest

from planing_hull_agent.tools.t2_savitsky import estimate


# ---------------------------------------------------------------------------
# Shared reference inputs — representative planing hull at moderate speed
# ---------------------------------------------------------------------------

BASE = dict(
    deadrise_deg=10.0,
    speed_kn=25.0,
    displacement_kg=3000.0,
    beam_m=3.5,
)


# ---------------------------------------------------------------------------
# Status ok
# ---------------------------------------------------------------------------

class TestStatusOk:
    def test_returns_status_ok_for_valid_inputs(self):
        result = estimate(**BASE)
        assert result["status"] == "ok"

    def test_tool_name_present(self):
        result = estimate(**BASE)
        assert result["tool_name"] == "t2_savitsky"

    def test_all_expected_keys_present(self):
        result = estimate(**BASE)
        expected = {
            "status", "tool_name", "deadrise_deg", "speed_kn",
            "resistance_N", "trim_deg", "beam_froude_number",
            "wetted_area_m2", "warnings",
        }
        assert expected.issubset(result.keys())


# ---------------------------------------------------------------------------
# Resistance
# ---------------------------------------------------------------------------

class TestResistance:
    def test_resistance_N_is_positive(self):
        result = estimate(**BASE)
        assert result["resistance_N"] > 0.0

    def test_higher_speed_produces_higher_resistance(self):
        low  = estimate(**{**BASE, "speed_kn": 15.0})
        high = estimate(**{**BASE, "speed_kn": 30.0})
        assert high["resistance_N"] > low["resistance_N"]

    def test_resistance_is_finite(self):
        result = estimate(**BASE)
        assert math.isfinite(result["resistance_N"])


# ---------------------------------------------------------------------------
# Trim
# ---------------------------------------------------------------------------

class TestTrim:
    def test_trim_deg_within_bounds(self):
        result = estimate(**BASE)
        assert 1.0 <= result["trim_deg"] <= 15.0

    def test_trim_deg_clamped_at_minimum(self):
        """Very high deadrise, low speed → raw trim formula could go below 1°."""
        result = estimate(deadrise_deg=28.0, speed_kn=8.0,
                          displacement_kg=3000.0, beam_m=3.5)
        assert result["trim_deg"] >= 1.0

    def test_trim_deg_clamped_at_maximum(self):
        """Very high speed could push raw trim above 15°."""
        result = estimate(deadrise_deg=0.0, speed_kn=60.0,
                          displacement_kg=3000.0, beam_m=3.5)
        assert result["trim_deg"] <= 15.0

    def test_higher_deadrise_reduces_trim(self):
        """All else equal, higher deadrise should give lower (or equal) trim."""
        low_dr  = estimate(**{**BASE, "deadrise_deg": 4.0})
        high_dr = estimate(**{**BASE, "deadrise_deg": 18.0})
        assert high_dr["trim_deg"] <= low_dr["trim_deg"]


# ---------------------------------------------------------------------------
# Wetted area
# ---------------------------------------------------------------------------

class TestWettedArea:
    def test_wetted_area_m2_is_positive(self):
        result = estimate(**BASE)
        assert result["wetted_area_m2"] > 0.0

    def test_higher_deadrise_increases_wetted_area(self):
        """cos(deadrise_rad) decreases as deadrise increases → Aw increases."""
        low_dr  = estimate(**{**BASE, "deadrise_deg": 4.0})
        high_dr = estimate(**{**BASE, "deadrise_deg": 18.0})
        assert high_dr["wetted_area_m2"] > low_dr["wetted_area_m2"]

    def test_wetted_area_is_finite(self):
        result = estimate(**BASE)
        assert math.isfinite(result["wetted_area_m2"])


# ---------------------------------------------------------------------------
# Beam Froude number
# ---------------------------------------------------------------------------

class TestBeamFroude:
    def test_beam_froude_number_is_positive(self):
        result = estimate(**BASE)
        assert result["beam_froude_number"] > 0.0

    def test_beam_froude_number_increases_with_speed(self):
        slow = estimate(**{**BASE, "speed_kn": 10.0})
        fast = estimate(**{**BASE, "speed_kn": 35.0})
        assert fast["beam_froude_number"] > slow["beam_froude_number"]

    def test_beam_froude_number_is_finite(self):
        result = estimate(**BASE)
        assert math.isfinite(result["beam_froude_number"])


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------

class TestWarnings:
    def test_warnings_is_always_a_list(self):
        result = estimate(**BASE)
        assert isinstance(result["warnings"], list)

    def test_no_warnings_for_normal_inputs(self):
        result = estimate(**BASE)
        assert result["warnings"] == []

    def test_cv_below_1_produces_warning(self):
        """Cv < 1 at low speed with large beam."""
        result = estimate(deadrise_deg=10.0, speed_kn=5.0,
                          displacement_kg=3000.0, beam_m=6.0)
        assert any("Cv < 1.0" in w for w in result["warnings"])

    def test_cv_above_5_produces_warning(self):
        """Very high speed → Cv > 5."""
        result = estimate(deadrise_deg=10.0, speed_kn=70.0,
                          displacement_kg=3000.0, beam_m=3.5)
        assert any("Cv > 5.0" in w for w in result["warnings"])

    def test_deadrise_above_30_produces_warning(self):
        result = estimate(**{**BASE, "deadrise_deg": 35.0})
        assert any("30 deg" in w for w in result["warnings"])

    def test_negative_deadrise_produces_warning(self):
        result = estimate(**{**BASE, "deadrise_deg": -5.0})
        assert any("Negative deadrise" in w for w in result["warnings"])

    def test_warnings_list_empty_for_baseline(self):
        """BASE inputs are in the normal operating range — no warnings."""
        result = estimate(**BASE)
        assert result["warnings"] == []


# ---------------------------------------------------------------------------
# Error responses
# ---------------------------------------------------------------------------

class TestErrors:
    def test_displacement_zero_returns_error(self):
        result = estimate(**{**BASE, "displacement_kg": 0.0})
        assert result["status"] == "error"

    def test_displacement_negative_returns_error(self):
        result = estimate(**{**BASE, "displacement_kg": -100.0})
        assert result["status"] == "error"

    def test_beam_zero_returns_error(self):
        result = estimate(**{**BASE, "beam_m": 0.0})
        assert result["status"] == "error"

    def test_beam_negative_returns_error(self):
        result = estimate(**{**BASE, "beam_m": -1.0})
        assert result["status"] == "error"

    def test_speed_zero_returns_error(self):
        result = estimate(**{**BASE, "speed_kn": 0.0})
        assert result["status"] == "error"

    def test_speed_negative_returns_error(self):
        result = estimate(**{**BASE, "speed_kn": -5.0})
        assert result["status"] == "error"

    def test_error_response_has_tool_name(self):
        result = estimate(**{**BASE, "displacement_kg": 0.0})
        assert result["tool_name"] == "t2_savitsky"

    def test_error_response_has_message(self):
        result = estimate(**{**BASE, "displacement_kg": 0.0})
        assert "message" in result
        assert len(result["message"]) > 0

    def test_error_response_has_warnings_list(self):
        result = estimate(**{**BASE, "displacement_kg": 0.0})
        assert isinstance(result["warnings"], list)

    def test_error_response_does_not_have_resistance_N(self):
        """Error response must not include physics outputs."""
        result = estimate(**{**BASE, "beam_m": 0.0})
        assert "resistance_N" not in result


# ---------------------------------------------------------------------------
# Numerical spot-checks
# ---------------------------------------------------------------------------

class TestNumericalSpotChecks:
    def test_zero_deadrise_cos_is_one(self):
        """deadrise=0 → cos(0)=1 → Aw = Lk * beam_m."""
        result = estimate(deadrise_deg=0.0, speed_kn=25.0,
                          displacement_kg=3000.0, beam_m=3.5)
        assert result["status"] == "ok"
        assert result["wetted_area_m2"] > 0.0

    def test_resistance_increases_with_displacement(self):
        light = estimate(**{**BASE, "displacement_kg": 1000.0})
        heavy = estimate(**{**BASE, "displacement_kg": 6000.0})
        assert heavy["resistance_N"] > light["resistance_N"]

    def test_custom_density_affects_friction(self):
        """Fresh water (1000 kg/m³) should give slightly lower resistance than seawater."""
        sea   = estimate(**BASE, rho_kg_m3=1025.0)
        fresh = estimate(**BASE, rho_kg_m3=1000.0)
        assert sea["resistance_N"] > fresh["resistance_N"]


# ---------------------------------------------------------------------------
# JSON serialisability
# ---------------------------------------------------------------------------

class TestSerialisation:
    def test_ok_response_is_json_serialisable(self):
        result = estimate(**BASE)
        serialised = json.dumps(result)
        assert isinstance(serialised, str)

    def test_error_response_is_json_serialisable(self):
        result = estimate(**{**BASE, "speed_kn": 0.0})
        serialised = json.dumps(result)
        assert isinstance(serialised, str)

    def test_ok_response_with_warnings_is_json_serialisable(self):
        result = estimate(**{**BASE, "deadrise_deg": -2.0})
        serialised = json.dumps(result)
        assert isinstance(serialised, str)
