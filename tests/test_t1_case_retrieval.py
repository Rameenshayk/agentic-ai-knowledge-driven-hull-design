"""
tests/test_t1_case_retrieval.py — unit tests for t1_case_retrieval.

SharedState and CaseRecord objects are built directly in each test.
No CSV files are read; no LLM or ollama calls are made.
"""

import json
import math

import pytest

from planing_hull_agent.state import CaseRecord, SharedState
from planing_hull_agent.tools.t1_case_retrieval import retrieve_cases


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_record(
    case_id: str,
    deadrise_deg: float,
    speed_kn: float = 25.0,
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
    state = SharedState()
    for r in records:
        state.add_case(r)
    return state


# ---------------------------------------------------------------------------
# Empty / guard conditions
# ---------------------------------------------------------------------------

class TestEmptyAndGuards:
    def test_empty_state_returns_status_empty(self):
        result = retrieve_cases(SharedState(), deadrise_deg=6.0)
        assert result["status"] == "empty"

    def test_empty_state_has_empty_matches(self):
        result = retrieve_cases(SharedState(), deadrise_deg=6.0)
        assert result["matches"] == []

    def test_empty_state_has_message(self):
        result = retrieve_cases(SharedState(), deadrise_deg=6.0)
        assert "message" in result
        assert len(result["message"]) > 0

    def test_empty_state_message_content(self):
        result = retrieve_cases(SharedState(), deadrise_deg=6.0)
        assert result["message"] == "No case records available for retrieval."

    def test_k_zero_returns_status_empty(self):
        state = make_state(make_record("R1", 6.0))
        result = retrieve_cases(state, deadrise_deg=6.0, k=0)
        assert result["status"] == "empty"

    def test_k_negative_returns_status_empty(self):
        state = make_state(make_record("R1", 6.0))
        result = retrieve_cases(state, deadrise_deg=6.0, k=-1)
        assert result["status"] == "empty"

    def test_k_nonpositive_message(self):
        state = make_state(make_record("R1", 6.0))
        result = retrieve_cases(state, deadrise_deg=6.0, k=0)
        assert result["message"] == "k must be positive to retrieve cases."

    def test_k_nonpositive_has_empty_matches(self):
        state = make_state(make_record("R1", 6.0))
        result = retrieve_cases(state, deadrise_deg=6.0, k=0)
        assert result["matches"] == []


# ---------------------------------------------------------------------------
# tool_name always present
# ---------------------------------------------------------------------------

class TestToolName:
    def test_tool_name_in_ok_response(self):
        state = make_state(make_record("R1", 6.0))
        result = retrieve_cases(state, deadrise_deg=6.0)
        assert result["tool_name"] == "t1_case_retrieval"

    def test_tool_name_in_empty_state_response(self):
        result = retrieve_cases(SharedState(), deadrise_deg=6.0)
        assert result["tool_name"] == "t1_case_retrieval"

    def test_tool_name_in_k_nonpositive_response(self):
        state = make_state(make_record("R1", 6.0))
        result = retrieve_cases(state, deadrise_deg=6.0, k=0)
        assert result["tool_name"] == "t1_case_retrieval"


# ---------------------------------------------------------------------------
# Successful retrieval — deadrise only
# ---------------------------------------------------------------------------

class TestRetrievalDeadriseOnly:
    def test_returns_status_ok(self):
        state = make_state(make_record("R1", 6.0))
        result = retrieve_cases(state, deadrise_deg=6.0)
        assert result["status"] == "ok"

    def test_returns_nearest_cases_sorted_by_distance(self):
        state = make_state(
            make_record("FAR",   2.0),
            make_record("CLOSE", 7.0),
            make_record("MID",   4.0),
        )
        result = retrieve_cases(state, deadrise_deg=6.0, k=3)
        distances = [m["distance"] for m in result["matches"]]
        assert distances == sorted(distances)

    def test_nearest_case_first(self):
        state = make_state(
            make_record("NEAR", 6.0),
            make_record("FAR",  14.0),
        )
        result = retrieve_cases(state, deadrise_deg=6.5, k=2)
        assert result["matches"][0]["case_id"] == "NEAR"

    def test_exact_match_has_zero_distance(self):
        state = make_state(make_record("EXACT", 8.0))
        result = retrieve_cases(state, deadrise_deg=8.0, k=1)
        assert result["matches"][0]["distance"] == pytest.approx(0.0)

    def test_k_limits_number_of_matches(self):
        state = make_state(*[make_record(f"R{i}", float(i * 2)) for i in range(6)])
        result = retrieve_cases(state, deadrise_deg=5.0, k=3)
        assert len(result["matches"]) == 3

    def test_k_larger_than_records_returns_all(self):
        state = make_state(make_record("A", 4.0), make_record("B", 8.0))
        result = retrieve_cases(state, deadrise_deg=6.0, k=100)
        assert result["status"] == "ok"
        assert len(result["matches"]) == 2


# ---------------------------------------------------------------------------
# Successful retrieval — with speed_kn
# ---------------------------------------------------------------------------

class TestRetrievalWithSpeed:
    def test_returns_ok_with_speed(self):
        state = make_state(make_record("R1", 6.0, speed_kn=25.0))
        result = retrieve_cases(state, deadrise_deg=6.0, speed_kn=25.0)
        assert result["status"] == "ok"

    def test_speed_influences_distance(self):
        """Record closer in speed should rank above record with equal deadrise but far speed."""
        state = make_state(
            make_record("CLOSE_SPD", 6.0, speed_kn=25.0),
            make_record("FAR_SPD",   6.0, speed_kn=10.0),
        )
        result = retrieve_cases(state, deadrise_deg=6.0, speed_kn=24.0, k=2)
        assert result["matches"][0]["case_id"] == "CLOSE_SPD"

    def test_speed_weight_zero_collapses_to_deadrise_only(self):
        """With speed_weight=0 both records at same deadrise have distance 0."""
        state = make_state(
            make_record("A", 6.0, speed_kn=10.0),
            make_record("B", 6.0, speed_kn=50.0),
        )
        result = retrieve_cases(state, deadrise_deg=6.0, speed_kn=25.0,
                                k=2, speed_weight=0.0)
        distances = [m["distance"] for m in result["matches"]]
        assert all(d == pytest.approx(0.0) for d in distances)


# ---------------------------------------------------------------------------
# Query echo
# ---------------------------------------------------------------------------

class TestQueryEcho:
    def test_query_contains_deadrise(self):
        state = make_state(make_record("R1", 6.0))
        result = retrieve_cases(state, deadrise_deg=10.0)
        assert result["query"]["deadrise_deg"] == 10.0

    def test_query_contains_speed_kn_when_provided(self):
        state = make_state(make_record("R1", 6.0))
        result = retrieve_cases(state, deadrise_deg=6.0, speed_kn=28.0)
        assert result["query"]["speed_kn"] == 28.0

    def test_query_speed_kn_is_none_when_omitted(self):
        state = make_state(make_record("R1", 6.0))
        result = retrieve_cases(state, deadrise_deg=6.0)
        assert result["query"]["speed_kn"] is None

    def test_query_contains_k(self):
        state = make_state(make_record("R1", 6.0))
        result = retrieve_cases(state, deadrise_deg=6.0, k=5)
        assert result["query"]["k"] == 5

    def test_query_contains_speed_weight(self):
        state = make_state(make_record("R1", 6.0))
        result = retrieve_cases(state, deadrise_deg=6.0, speed_weight=0.5)
        assert result["query"]["speed_weight"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Match field naming convention
# ---------------------------------------------------------------------------

class TestMatchFields:
    def test_match_has_resistance_N(self):
        state = make_state(make_record("R1", 6.0, resistance=7800.0))
        match = retrieve_cases(state, deadrise_deg=6.0)["matches"][0]
        assert "resistance_N" in match
        assert match["resistance_N"] == pytest.approx(7800.0)

    def test_match_has_heave_m(self):
        state = make_state(make_record("R1", 6.0, heave=-0.02))
        match = retrieve_cases(state, deadrise_deg=6.0)["matches"][0]
        assert "heave_m" in match
        assert match["heave_m"] == pytest.approx(-0.02)

    def test_match_has_trim_deg(self):
        state = make_state(make_record("R1", 6.0, trim_deg=-3.5))
        match = retrieve_cases(state, deadrise_deg=6.0)["matches"][0]
        assert "trim_deg" in match
        assert match["trim_deg"] == pytest.approx(-3.5)

    def test_match_resistance_N_none_when_missing(self):
        state = make_state(make_record("R1", 6.0, resistance=None))
        match = retrieve_cases(state, deadrise_deg=6.0)["matches"][0]
        assert match["resistance_N"] is None

    def test_match_heave_m_none_when_missing(self):
        state = make_state(make_record("R1", 6.0, heave=None))
        match = retrieve_cases(state, deadrise_deg=6.0)["matches"][0]
        assert match["heave_m"] is None

    def test_match_has_all_expected_keys(self):
        state = make_state(make_record("R1", 6.0))
        match = retrieve_cases(state, deadrise_deg=6.0)["matches"][0]
        expected = {
            "case_id", "source", "deadrise_deg", "speed_kn",
            "distance", "resistance_N", "trim_deg", "heave_m", "metadata",
        }
        assert expected.issubset(match.keys())

    def test_match_metadata_is_dict(self):
        state = make_state(make_record("R1", 6.0))
        match = retrieve_cases(state, deadrise_deg=6.0)["matches"][0]
        assert isinstance(match["metadata"], dict)

    def test_no_raw_resistance_or_heave_keys(self):
        """Internal CaseRecord field names must not leak into the output."""
        state = make_state(make_record("R1", 6.0, resistance=7800.0, heave=-0.01))
        match = retrieve_cases(state, deadrise_deg=6.0)["matches"][0]
        assert "resistance" not in match
        assert "heave" not in match


# ---------------------------------------------------------------------------
# Ordering preserved
# ---------------------------------------------------------------------------

class TestOrdering:
    def test_ordering_preserved_from_find_similar(self):
        """
        Insert records in unsorted deadrise order; verify retrieve_cases returns
        them nearest-first (i.e. in the same order CaseMemory.find_similar would).

        Query at 6.3° → D6 (0.3) < D8 (1.7) < D2 (4.3) < D14 (7.7)
        so D6 is unambiguously the nearest record.
        """
        state = make_state(
            make_record("D14", 14.0),
            make_record("D2",   2.0),
            make_record("D8",   8.0),
            make_record("D6",   6.0),
        )
        result = retrieve_cases(state, deadrise_deg=6.3, k=4)
        deadrises = [m["deadrise_deg"] for m in result["matches"]]
        distances = [m["distance"] for m in result["matches"]]
        # distances must be non-decreasing
        assert distances == sorted(distances)
        # first match is unambiguously closest to 6.3°
        assert deadrises[0] == pytest.approx(6.0)


# ---------------------------------------------------------------------------
# JSON serialisability
# ---------------------------------------------------------------------------

class TestSerialisation:
    def test_ok_response_is_json_serialisable(self):
        state = make_state(
            make_record("R1", 6.0, resistance=7800.0, trim_deg=-3.2, heave=-0.01),
            make_record("R2", 10.0, resistance=None),
        )
        result = retrieve_cases(state, deadrise_deg=7.0, speed_kn=25.0, k=2)
        serialised = json.dumps(result)
        assert isinstance(serialised, str)

    def test_empty_response_is_json_serialisable(self):
        serialised = json.dumps(retrieve_cases(SharedState(), deadrise_deg=6.0))
        assert isinstance(serialised, str)

    def test_k_nonpositive_response_is_json_serialisable(self):
        state = make_state(make_record("R1", 6.0))
        serialised = json.dumps(retrieve_cases(state, deadrise_deg=6.0, k=0))
        assert isinstance(serialised, str)
