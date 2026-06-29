"""
tests/test_t4_orca3d_oracle.py — unit tests for the ORCA3D oracle tool.

SharedState is built directly from CaseRecord objects.
No CSV files are read; no LLM or ollama calls are made.
"""

import pytest

from planing_hull_agent.state import CaseRecord, SharedState
from planing_hull_agent.tools.t4_orca3d_oracle import query_oracle


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

def make_record(
    case_id: str,
    deadrise_deg: float,
    speed_kn: float,
    resistance: float | None = 8000.0,
    trim_deg: float | None = -3.0,
    heave: float | None = None,
    source: str = "ORCA3D",
) -> CaseRecord:
    return CaseRecord(
        case_id=case_id,
        source=source,
        deadrise_deg=deadrise_deg,
        speed_kn=speed_kn,
        resistance=resistance,
        trim_deg=trim_deg,
        heave=heave,
    )


def make_state(*records: CaseRecord) -> SharedState:
    """Build a minimal SharedState with records in oracle_records (T4 store)."""
    state = SharedState()
    for r in records:
        state.add_oracle_record(r)
    return state


# ---------------------------------------------------------------------------
# Exact match
# ---------------------------------------------------------------------------

class TestExactMatch:
    def test_returns_status_ok(self):
        state = make_state(make_record("R1", 6.0, 25.0, resistance=7800.0))
        result = query_oracle(state, deadrise_deg=6.0, speed_kn=25.0)
        assert result["status"] == "ok"

    def test_returns_correct_resistance(self):
        state = make_state(make_record("R1", 6.0, 25.0, resistance=7800.0))
        result = query_oracle(state, deadrise_deg=6.0, speed_kn=25.0)
        assert result["resistance_N"] == pytest.approx(7800.0)

    def test_returns_correct_case_id(self):
        state = make_state(make_record("ORCA-042", 10.0, 28.0, resistance=9100.0))
        result = query_oracle(state, deadrise_deg=10.0, speed_kn=28.0)
        assert result["case_id"] == "ORCA-042"

    def test_returns_source(self):
        state = make_state(make_record("R1", 6.0, 25.0, source="orca3d_study"))
        result = query_oracle(state, deadrise_deg=6.0, speed_kn=25.0)
        assert result["source"] == "orca3d_study"

    def test_returns_trim_and_heave(self):
        state = make_state(
            make_record("R1", 6.0, 25.0, trim_deg=-3.5, heave=-0.02)
        )
        result = query_oracle(state, deadrise_deg=6.0, speed_kn=25.0)
        assert result["trim_deg"] == pytest.approx(-3.5)
        assert result["heave_m"] == pytest.approx(-0.02)

    def test_trim_none_passed_through(self):
        state = make_state(make_record("R1", 6.0, 25.0, trim_deg=None))
        result = query_oracle(state, deadrise_deg=6.0, speed_kn=25.0)
        assert result["trim_deg"] is None

    def test_heave_none_passed_through(self):
        state = make_state(make_record("R1", 6.0, 25.0, heave=None))
        result = query_oracle(state, deadrise_deg=6.0, speed_kn=25.0)
        assert result["heave_m"] is None


# ---------------------------------------------------------------------------
# Within-tolerance match
# ---------------------------------------------------------------------------

class TestWithinTolerance:
    def test_match_within_deadrise_tolerance(self):
        state = make_state(make_record("R1", 6.0, 25.0, resistance=7800.0))
        result = query_oracle(state, deadrise_deg=6.4, speed_kn=25.0,
                              tolerance_deg=0.5)
        assert result["status"] == "ok"
        assert result["resistance_N"] == pytest.approx(7800.0)

    def test_match_within_speed_tolerance(self):
        state = make_state(make_record("R1", 6.0, 25.0, resistance=7800.0))
        result = query_oracle(state, deadrise_deg=6.0, speed_kn=25.4,
                              tolerance_kn=0.5)
        assert result["status"] == "ok"

    def test_match_at_exact_tolerance_boundary(self):
        """Boundary is inclusive: distance == tolerance must match."""
        state = make_state(make_record("R1", 6.0, 25.0, resistance=7800.0))
        result = query_oracle(state, deadrise_deg=6.5, speed_kn=25.5,
                              tolerance_deg=0.5, tolerance_kn=0.5)
        assert result["status"] == "ok"

    def test_no_match_just_outside_tolerance(self):
        state = make_state(make_record("R1", 6.0, 25.0, resistance=7800.0))
        result = query_oracle(state, deadrise_deg=6.6, speed_kn=25.0,
                              tolerance_deg=0.5)
        assert result["status"] == "not_found"

    def test_custom_tolerance_widens_search(self):
        state = make_state(make_record("R1", 6.0, 25.0, resistance=7800.0))
        result = query_oracle(state, deadrise_deg=7.5, speed_kn=25.0,
                              tolerance_deg=2.0)
        assert result["status"] == "ok"


# ---------------------------------------------------------------------------
# Not found
# ---------------------------------------------------------------------------

class TestNotFound:
    def test_empty_state_returns_not_found(self):
        result = query_oracle(SharedState(), deadrise_deg=6.0, speed_kn=25.0)
        assert result["status"] == "not_found"

    def test_not_found_echoes_query_deadrise(self):
        result = query_oracle(SharedState(), deadrise_deg=12.0, speed_kn=30.0)
        assert result["deadrise_deg"] == 12.0

    def test_not_found_echoes_query_speed(self):
        result = query_oracle(SharedState(), deadrise_deg=12.0, speed_kn=30.0)
        assert result["speed_kn"] == 30.0

    def test_not_found_contains_message(self):
        result = query_oracle(SharedState(), deadrise_deg=6.0, speed_kn=25.0)
        assert "message" in result
        assert isinstance(result["message"], str)
        assert len(result["message"]) > 0


# ---------------------------------------------------------------------------
# Tie-breaking
# ---------------------------------------------------------------------------

class TestTieBreaking:
    def test_closest_deadrise_wins(self):
        """Record with smaller deadrise distance wins over farther one."""
        state = make_state(
            make_record("FAR",   6.0, 25.0, resistance=9000.0),   # Δβ = 2.0
            make_record("CLOSE", 8.5, 25.0, resistance=7500.0),   # Δβ = 0.5
        )
        result = query_oracle(state, deadrise_deg=9.0, speed_kn=25.0,
                              tolerance_deg=3.0, tolerance_kn=1.0)
        assert result["status"] == "ok"
        assert result["case_id"] == "CLOSE"

    def test_closest_speed_breaks_deadrise_tie(self):
        """Equal deadrise distance: record with smaller speed distance wins."""
        state = make_state(
            make_record("SLOW", 8.0, 23.0, resistance=8200.0),   # Δβ=0, Δv=2
            make_record("FAST", 8.0, 27.0, resistance=8800.0),   # Δβ=0, Δv=2
            make_record("MID",  8.0, 25.5, resistance=8500.0),   # Δβ=0, Δv=0.5
        )
        result = query_oracle(state, deadrise_deg=8.0, speed_kn=25.0,
                              tolerance_deg=0.5, tolerance_kn=3.0)
        assert result["status"] == "ok"
        assert result["case_id"] == "MID"

    def test_lexicographic_case_id_breaks_full_tie(self):
        """Equal deadrise and speed distances: lex-smallest case_id wins."""
        state = make_state(
            make_record("ORCA-Z", 8.0, 25.0, resistance=8500.0),
            make_record("ORCA-A", 8.0, 25.0, resistance=8600.0),
            make_record("ORCA-M", 8.0, 25.0, resistance=8400.0),
        )
        result = query_oracle(state, deadrise_deg=8.0, speed_kn=25.0)
        assert result["status"] == "ok"
        assert result["case_id"] == "ORCA-A"


# ---------------------------------------------------------------------------
# Resistance-None records skipped
# ---------------------------------------------------------------------------

class TestResistanceNoneSkipped:
    def test_none_resistance_record_not_returned(self):
        state = make_state(
            make_record("NO-RES", 6.0, 25.0, resistance=None),
        )
        result = query_oracle(state, deadrise_deg=6.0, speed_kn=25.0)
        assert result["status"] == "not_found"

    def test_valid_record_returned_when_none_also_present(self):
        state = make_state(
            make_record("NO-RES", 6.0, 25.0, resistance=None),
            make_record("VALID",  6.0, 25.0, resistance=7800.0),
        )
        result = query_oracle(state, deadrise_deg=6.0, speed_kn=25.0)
        assert result["status"] == "ok"
        assert result["case_id"] == "VALID"

    def test_all_none_resistance_returns_not_found(self):
        state = make_state(
            make_record("A", 6.0, 25.0, resistance=None),
            make_record("B", 6.0, 25.0, resistance=None),
        )
        result = query_oracle(state, deadrise_deg=6.0, speed_kn=25.0)
        assert result["status"] == "not_found"


# ---------------------------------------------------------------------------
# tool_name field present in all responses
# ---------------------------------------------------------------------------

class TestToolName:
    def test_tool_name_in_ok_response(self):
        state = make_state(make_record("R1", 6.0, 25.0))
        result = query_oracle(state, deadrise_deg=6.0, speed_kn=25.0)
        assert result["tool_name"] == "t4_orca3d_oracle"

    def test_tool_name_in_not_found_response(self):
        result = query_oracle(SharedState(), deadrise_deg=6.0, speed_kn=25.0)
        assert result["tool_name"] == "t4_orca3d_oracle"
