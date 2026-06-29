"""
tests/test_case_memory.py — unit tests for CaseMemory.

No external dependencies; no LLM calls.
"""

import json
import math

import pytest

from planing_hull_agent.memory.case_memory import CaseMemory
from planing_hull_agent.state import CaseRecord


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_record(
    case_id: str,
    deadrise_deg: float,
    speed_kn: float = 25.0,
    resistance: float | None = None,
) -> CaseRecord:
    return CaseRecord(
        case_id=case_id,
        source="test",
        deadrise_deg=deadrise_deg,
        speed_kn=speed_kn,
        resistance=resistance,
    )


# ---------------------------------------------------------------------------
# add
# ---------------------------------------------------------------------------

class TestAdd:
    def test_add_single_record(self):
        mem = CaseMemory()
        mem.add(make_record("C1", deadrise_deg=6.0))
        assert len(mem.records) == 1
        assert mem.records[0].case_id == "C1"

    def test_add_preserves_order(self):
        mem = CaseMemory()
        for i in range(4):
            mem.add(make_record(f"C{i}", deadrise_deg=float(i * 3)))
        assert [r.case_id for r in mem.records] == ["C0", "C1", "C2", "C3"]


# ---------------------------------------------------------------------------
# extend
# ---------------------------------------------------------------------------

class TestExtend:
    def test_extend_adds_all_records(self):
        mem = CaseMemory()
        batch = [make_record(f"B{i}", deadrise_deg=float(i)) for i in range(5)]
        mem.extend(batch)
        assert len(mem.records) == 5

    def test_extend_appends_to_existing(self):
        mem = CaseMemory()
        mem.add(make_record("existing", deadrise_deg=4.0))
        mem.extend([make_record("new1", 8.0), make_record("new2", 12.0)])
        assert len(mem.records) == 3
        assert mem.records[0].case_id == "existing"

    def test_extend_empty_list_is_noop(self):
        mem = CaseMemory()
        mem.add(make_record("C1", 6.0))
        mem.extend([])
        assert len(mem.records) == 1


# ---------------------------------------------------------------------------
# by_case_id
# ---------------------------------------------------------------------------

class TestByCaseId:
    def test_returns_matching_record(self):
        mem = CaseMemory()
        mem.extend([make_record("A", 4.0), make_record("B", 8.0), make_record("C", 12.0)])
        result = mem.by_case_id("B")
        assert result is not None
        assert result.deadrise_deg == 8.0

    def test_returns_none_when_not_found(self):
        mem = CaseMemory()
        mem.add(make_record("A", 4.0))
        assert mem.by_case_id("MISSING") is None

    def test_returns_none_on_empty_memory(self):
        assert CaseMemory().by_case_id("X") is None

    def test_returns_first_match(self):
        """Duplicate case IDs: first record is returned."""
        mem = CaseMemory()
        mem.add(make_record("DUP", 4.0))
        mem.add(make_record("DUP", 8.0))
        result = mem.by_case_id("DUP")
        assert result is not None
        assert result.deadrise_deg == 4.0


# ---------------------------------------------------------------------------
# find_similar — deadrise only
# ---------------------------------------------------------------------------

class TestFindSimilarDeadriseOnly:
    def _memory_with_angles(self, angles: list[float]) -> CaseMemory:
        mem = CaseMemory()
        mem.extend([make_record(f"C{a}", deadrise_deg=a) for a in angles])
        return mem

    def test_nearest_by_deadrise(self):
        mem = self._memory_with_angles([2.0, 6.0, 10.0, 14.0, 18.0])
        results = mem.find_similar(deadrise_deg=9.0, k=2)
        returned_angles = [r.deadrise_deg for r, _ in results]
        assert returned_angles == [10.0, 6.0]  # 9→10 = 1.0, 9→6 = 3.0

    def test_results_sorted_by_distance_ascending(self):
        mem = self._memory_with_angles([4.0, 8.0, 12.0, 16.0])
        results = mem.find_similar(deadrise_deg=10.0, k=4)
        distances = [d for _, d in results]
        assert distances == sorted(distances)

    def test_exact_match_has_zero_distance(self):
        mem = self._memory_with_angles([6.0, 12.0])
        results = mem.find_similar(deadrise_deg=6.0, k=1)
        assert results[0][1] == pytest.approx(0.0)

    def test_k_limits_results(self):
        mem = self._memory_with_angles([2.0, 4.0, 6.0, 8.0, 10.0])
        assert len(mem.find_similar(deadrise_deg=5.0, k=3)) == 3

    def test_k_larger_than_records_returns_all(self):
        mem = self._memory_with_angles([4.0, 8.0])
        assert len(mem.find_similar(deadrise_deg=6.0, k=100)) == 2

    def test_k_zero_returns_empty(self):
        mem = self._memory_with_angles([4.0, 8.0, 12.0])
        assert mem.find_similar(deadrise_deg=6.0, k=0) == []

    def test_k_negative_returns_empty(self):
        mem = self._memory_with_angles([4.0, 8.0, 12.0])
        assert mem.find_similar(deadrise_deg=6.0, k=-5) == []

    def test_empty_memory_returns_empty(self):
        assert CaseMemory().find_similar(deadrise_deg=6.0, k=3) == []


# ---------------------------------------------------------------------------
# find_similar — with speed_kn
# ---------------------------------------------------------------------------

class TestFindSimilarWithSpeed:
    def test_speed_influences_ranking(self):
        """
        Two records with the same deadrise but different speeds:
        the one closer in speed should rank first.
        """
        mem = CaseMemory()
        mem.add(make_record("close_speed", deadrise_deg=6.0, speed_kn=25.0))
        mem.add(make_record("far_speed",   deadrise_deg=6.0, speed_kn=15.0))
        results = mem.find_similar(deadrise_deg=6.0, speed_kn=24.0, k=2)
        assert results[0][0].case_id == "close_speed"

    def test_distance_formula_with_speed(self):
        """Verify distance = sqrt(Δβ² + w·Δv²) numerically."""
        mem = CaseMemory()
        mem.add(make_record("R", deadrise_deg=10.0, speed_kn=20.0))
        results = mem.find_similar(deadrise_deg=8.0, speed_kn=25.0, k=1, speed_weight=0.25)
        _, dist = results[0]
        expected = math.sqrt((10.0 - 8.0) ** 2 + 0.25 * (20.0 - 25.0) ** 2)
        assert dist == pytest.approx(expected)

    def test_speed_weight_zero_ignores_speed(self):
        """speed_weight=0 collapses the metric to deadrise-only distance."""
        mem = CaseMemory()
        mem.add(make_record("A", deadrise_deg=5.0, speed_kn=5.0))
        mem.add(make_record("B", deadrise_deg=5.0, speed_kn=50.0))
        results = mem.find_similar(deadrise_deg=5.0, speed_kn=25.0, k=2, speed_weight=0.0)
        # Both have distance 0 (deadrise matches exactly, speed ignored)
        assert results[0][1] == pytest.approx(0.0)
        assert results[1][1] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# to_dict
# ---------------------------------------------------------------------------

class TestToDict:
    def test_returns_dict(self):
        assert isinstance(CaseMemory().to_dict(), dict)

    def test_has_records_key(self):
        assert "records" in CaseMemory().to_dict()

    def test_json_serialisable_empty(self):
        serialised = json.dumps(CaseMemory().to_dict())
        assert isinstance(serialised, str)

    def test_json_serialisable_with_records(self):
        mem = CaseMemory()
        mem.extend([
            make_record("C1", 6.0, resistance=7800.0),
            CaseRecord(
                case_id="C2",
                source="orca3d_study",
                deadrise_deg=10.0,
                speed_kn=30.0,
                resistance=8200.0,
                trim_deg=2.5,
                heave=-0.03,
                metadata={"run": 1, "validated": True},
            ),
        ])
        serialised = json.dumps(mem.to_dict())
        assert isinstance(serialised, str)

    def test_dict_record_count_matches(self):
        mem = CaseMemory()
        mem.extend([make_record(f"C{i}", float(i)) for i in range(4)])
        assert len(mem.to_dict()["records"]) == 4

    def test_dict_fields_present(self):
        mem = CaseMemory()
        mem.add(make_record("C1", 6.0, speed_kn=25.0, resistance=7500.0))
        rec_dict = mem.to_dict()["records"][0]
        expected_keys = {
            "case_id", "source", "deadrise_deg", "speed_kn",
            "resistance", "trim_deg", "heave", "metadata",
        }
        assert expected_keys.issubset(rec_dict.keys())
