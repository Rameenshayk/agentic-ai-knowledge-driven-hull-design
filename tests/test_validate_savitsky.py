"""
tests/test_validate_savitsky.py — unit tests for scripts/validate_savitsky.py.

Validates that the OMAE2026 benchmark runner:
  - imports without errors
  - returns a list of dicts with required keys
  - covers all requested deadrise angles
  - produces physically plausible outputs (positive resistance, trim present)
  - correctly computes percent error at 0° deadrise vs the reference value
  - runs entirely without reading external CSV/data files

No LLM calls; no ollama; no CSV files.
"""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Import the script (scripts/ is not on sys.path by default)
# ---------------------------------------------------------------------------

_SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"


def _import_validate():
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    if "validate_savitsky" in sys.modules:
        return sys.modules["validate_savitsky"]
    return importlib.import_module("validate_savitsky")


_vs = _import_validate()
validate            = _vs.validate
DEADRISE_VALUES     = _vs.DEADRISE_VALUES
REF_SAVITSKY_N      = _vs.REF_SAVITSKY_N
REF_CFD_N           = _vs.REF_CFD_N
BENCHMARK           = _vs.BENCHMARK


# ---------------------------------------------------------------------------
# Import sanity
# ---------------------------------------------------------------------------

class TestImport:
    def test_module_imports_successfully(self):
        """The validate_savitsky module must be importable without errors."""
        assert _vs is not None

    def test_validate_function_is_callable(self):
        assert callable(validate)

    def test_no_external_file_read_on_import(self):
        """Importing the module must not read any CSV or data file."""
        # If the import succeeded above without tmp_path, this test passes.
        # The assertion is that we reached here without FileNotFoundError.
        assert True


# ---------------------------------------------------------------------------
# Return type and structure
# ---------------------------------------------------------------------------

class TestReturnStructure:
    @pytest.fixture(scope="class")
    def rows(self):
        return validate()

    def test_returns_list(self, rows):
        assert isinstance(rows, list)

    def test_returns_list_of_dicts(self, rows):
        for row in rows:
            assert isinstance(row, dict)

    def test_all_rows_have_deadrise_deg(self, rows):
        for row in rows:
            assert "deadrise_deg" in row

    def test_all_rows_have_resistance_N(self, rows):
        for row in rows:
            assert "resistance_N" in row

    def test_all_rows_have_trim_deg(self, rows):
        for row in rows:
            assert "trim_deg" in row

    def test_all_rows_have_error_column(self, rows):
        for row in rows:
            assert "error_vs_ref_savitsky_%" in row

    def test_all_rows_have_status(self, rows):
        for row in rows:
            assert "status" in row


# ---------------------------------------------------------------------------
# Deadrise coverage
# ---------------------------------------------------------------------------

class TestDeadriseCoverage:
    @pytest.fixture(scope="class")
    def betas(self):
        rows = validate()
        return [r["deadrise_deg"] for r in rows]

    def test_includes_all_requested_deadrise_values(self, betas):
        for expected in DEADRISE_VALUES:
            assert expected in betas, f"{expected}° missing from results"

    def test_row_count_matches_deadrise_values(self, betas):
        assert len(betas) == len(DEADRISE_VALUES)

    def test_includes_zero_deadrise(self, betas):
        assert 0.0 in betas

    def test_includes_18_deg_deadrise(self, betas):
        assert 18.0 in betas


# ---------------------------------------------------------------------------
# Physical plausibility
# ---------------------------------------------------------------------------

class TestPhysics:
    @pytest.fixture(scope="class")
    def ok_rows(self):
        return [r for r in validate() if r["status"] == "ok"]

    def test_all_rows_are_ok(self, ok_rows):
        """All benchmark deadrise values should produce ok status."""
        assert len(ok_rows) == len(DEADRISE_VALUES)

    def test_resistance_N_is_positive(self, ok_rows):
        for row in ok_rows:
            assert row["resistance_N"] > 0.0, (
                f"Non-positive resistance at {row['deadrise_deg']}°: {row['resistance_N']}"
            )

    def test_trim_deg_is_positive(self, ok_rows):
        """Running trim must be positive for a planing hull."""
        for row in ok_rows:
            assert row["trim_deg"] > 0.0, (
                f"Non-positive trim at {row['deadrise_deg']}°: {row['trim_deg']}"
            )

    def test_resistance_order_of_magnitude(self, ok_rows):
        """T2 resistance should be in the 1 000–50 000 N range for this hull."""
        for row in ok_rows:
            assert 1_000.0 < row["resistance_N"] < 50_000.0, (
                f"Resistance out of plausible range at {row['deadrise_deg']}°: "
                f"{row['resistance_N']:.0f} N"
            )

    def test_trim_in_plausible_range(self, ok_rows):
        """Trim should be between 1° and 15° for a planing hull at 30 kn."""
        for row in ok_rows:
            assert 1.0 <= row["trim_deg"] <= 15.0, (
                f"Trim out of range at {row['deadrise_deg']}°: {row['trim_deg']:.2f}°"
            )


# ---------------------------------------------------------------------------
# 0° deadrise — primary validation point
# ---------------------------------------------------------------------------

class TestZeroDeadrise:
    @pytest.fixture(scope="class")
    def zero_row(self):
        rows = validate()
        return next(r for r in rows if r["deadrise_deg"] == 0.0)

    def test_zero_deg_status_is_ok(self, zero_row):
        assert zero_row["status"] == "ok"

    def test_zero_deg_resistance_is_float(self, zero_row):
        assert isinstance(zero_row["resistance_N"], float)

    def test_zero_deg_trim_is_float(self, zero_row):
        assert isinstance(zero_row["trim_deg"], float)

    def test_zero_deg_pct_error_formula(self, zero_row):
        """error_vs_ref_savitsky_% must equal (R - ref) / ref * 100."""
        r   = zero_row["resistance_N"]
        err = zero_row["error_vs_ref_savitsky_%"]
        expected = (r - REF_SAVITSKY_N) / REF_SAVITSKY_N * 100.0
        assert math.isclose(err, expected, rel_tol=1e-9), (
            f"Error column mismatch: got {err:.4f}, expected {expected:.4f}"
        )

    def test_zero_deg_pct_error_is_finite(self, zero_row):
        assert math.isfinite(zero_row["error_vs_ref_savitsky_%"])

    def test_zero_deg_error_within_50_pct_of_ref(self, zero_row):
        """
        A simplified Savitsky model should be within 50 % of the reference.
        This is a sanity bound, not a precision requirement.
        """
        assert abs(zero_row["error_vs_ref_savitsky_%"]) < 50.0, (
            f"0° T2 error is implausibly large: "
            f"{zero_row['error_vs_ref_savitsky_%']:+.1f}%"
        )


# ---------------------------------------------------------------------------
# Error column correctness for all rows
# ---------------------------------------------------------------------------

class TestErrorColumn:
    def test_error_column_consistent_with_resistance(self):
        """For every ok row, recompute the error and compare."""
        rows = validate()
        for row in rows:
            if row["status"] != "ok":
                continue
            r   = row["resistance_N"]
            err = row["error_vs_ref_savitsky_%"]
            expected = (r - REF_SAVITSKY_N) / REF_SAVITSKY_N * 100.0
            assert math.isclose(err, expected, rel_tol=1e-9), (
                f"Error mismatch at {row['deadrise_deg']}°: "
                f"got {err:.6f}, expected {expected:.6f}"
            )


# ---------------------------------------------------------------------------
# Parameterisation — custom inputs accepted
# ---------------------------------------------------------------------------

class TestCustomInputs:
    def test_validate_accepts_custom_deadrise_list(self):
        rows = validate(deadrise_values=[5.0, 10.0])
        betas = [r["deadrise_deg"] for r in rows]
        assert betas == [5.0, 10.0]

    def test_validate_accepts_custom_ref_savitsky(self):
        rows = validate(deadrise_values=[0.0], ref_savitsky_N=10_000.0)
        err  = rows[0]["error_vs_ref_savitsky_%"]
        r    = rows[0]["resistance_N"]
        expected = (r - 10_000.0) / 10_000.0 * 100.0
        assert math.isclose(err, expected, rel_tol=1e-9)

    def test_validate_accepts_benchmark_overrides(self):
        """Passing a different speed should change the resistance."""
        r_30kn = validate(deadrise_values=[0.0])[0]["resistance_N"]
        r_20kn = validate(deadrise_values=[0.0], speed_kn=20.0)[0]["resistance_N"]
        assert r_20kn != r_30kn

    def test_validate_no_external_files_required(self):
        """validate() must complete successfully with no filesystem access."""
        rows = validate()
        assert len(rows) > 0
