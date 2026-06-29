"""
tests/test_episodic_memory.py — unit tests for EpisodicMemory.

No external dependencies; no LLM calls.
"""

import json

import pytest

from planing_hull_agent.memory.episodic_memory import EpisodicMemory
from planing_hull_agent.state import Observation, ReflectionRecord


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_obs(
    iteration: int,
    deadrise_deg: float,
    resistance: float | None = 7500.0,
    speed_kn: float = 25.0,
    status: str = "ok",
) -> Observation:
    return Observation(
        iteration=iteration,
        deadrise_deg=deadrise_deg,
        speed_kn=speed_kn,
        resistance=resistance,
        status=status,
    )


def make_reflection(
    iteration: int,
    hypothesis: str = "Lower deadrise reduces wetted area.",
    trend: str = "decreasing",
    action_taken: str = "query_bo",
    evidence: list[str] | None = None,
) -> ReflectionRecord:
    return ReflectionRecord(
        iteration=iteration,
        hypothesis=hypothesis,
        trend=trend,
        action_taken=action_taken,
        evidence=evidence or [],
    )


# ---------------------------------------------------------------------------
# add_reflection / add_observation
# ---------------------------------------------------------------------------

class TestAdd:
    def test_add_reflection_stores_record(self):
        mem = EpisodicMemory()
        mem.add_reflection(make_reflection(1))
        assert len(mem.reflections) == 1
        assert mem.reflections[0].iteration == 1

    def test_add_multiple_reflections_in_order(self):
        mem = EpisodicMemory()
        for i in range(4):
            mem.add_reflection(make_reflection(i))
        assert [r.iteration for r in mem.reflections] == [0, 1, 2, 3]

    def test_add_observation_stores_obs(self):
        mem = EpisodicMemory()
        mem.add_observation(make_obs(1, 6.0))
        assert len(mem.observations) == 1
        assert mem.observations[0].deadrise_deg == 6.0

    def test_add_multiple_observations_in_order(self):
        mem = EpisodicMemory()
        angles = [4.0, 8.0, 12.0]
        for a in angles:
            mem.add_observation(make_obs(1, a))
        assert [o.deadrise_deg for o in mem.observations] == angles


# ---------------------------------------------------------------------------
# latest_reflection / latest_observation
# ---------------------------------------------------------------------------

class TestLatest:
    def test_latest_reflection_returns_newest(self):
        mem = EpisodicMemory()
        mem.add_reflection(make_reflection(1, hypothesis="first"))
        mem.add_reflection(make_reflection(2, hypothesis="second"))
        latest = mem.latest_reflection()
        assert latest is not None
        assert latest.hypothesis == "second"

    def test_latest_reflection_returns_none_when_empty(self):
        assert EpisodicMemory().latest_reflection() is None

    def test_latest_observation_returns_newest(self):
        mem = EpisodicMemory()
        mem.add_observation(make_obs(1, 4.0))
        mem.add_observation(make_obs(2, 10.0))
        latest = mem.latest_observation()
        assert latest is not None
        assert latest.deadrise_deg == 10.0

    def test_latest_observation_returns_none_when_empty(self):
        assert EpisodicMemory().latest_observation() is None

    def test_latest_after_single_entry(self):
        mem = EpisodicMemory()
        obs = make_obs(1, 6.0)
        mem.add_observation(obs)
        assert mem.latest_observation() is obs


# ---------------------------------------------------------------------------
# reflections_for_iteration / observations_for_iteration
# ---------------------------------------------------------------------------

class TestIterationFilters:
    def test_reflections_for_iteration_filters_correctly(self):
        mem = EpisodicMemory()
        mem.add_reflection(make_reflection(1))
        mem.add_reflection(make_reflection(2))
        mem.add_reflection(make_reflection(2, hypothesis="second in iter 2"))
        mem.add_reflection(make_reflection(3))
        result = mem.reflections_for_iteration(2)
        assert len(result) == 2
        assert all(r.iteration == 2 for r in result)

    def test_reflections_for_iteration_returns_empty_when_no_match(self):
        mem = EpisodicMemory()
        mem.add_reflection(make_reflection(1))
        assert mem.reflections_for_iteration(99) == []

    def test_reflections_for_iteration_empty_memory(self):
        assert EpisodicMemory().reflections_for_iteration(1) == []

    def test_observations_for_iteration_filters_correctly(self):
        mem = EpisodicMemory()
        mem.add_observation(make_obs(1, 4.0))
        mem.add_observation(make_obs(2, 6.0))
        mem.add_observation(make_obs(2, 8.0))
        mem.add_observation(make_obs(3, 10.0))
        result = mem.observations_for_iteration(2)
        assert len(result) == 2
        assert all(o.iteration == 2 for o in result)
        assert {o.deadrise_deg for o in result} == {6.0, 8.0}

    def test_observations_for_iteration_returns_empty_when_no_match(self):
        mem = EpisodicMemory()
        mem.add_observation(make_obs(1, 4.0))
        assert mem.observations_for_iteration(99) == []

    def test_observations_for_iteration_empty_memory(self):
        assert EpisodicMemory().observations_for_iteration(1) == []


# ---------------------------------------------------------------------------
# summarize_recent
# ---------------------------------------------------------------------------

class TestSummarizeRecent:
    def test_empty_memory_returns_sentinel(self):
        assert EpisodicMemory().summarize_recent() == "No episodic memory recorded yet."

    def test_returns_nonempty_string_with_observations(self):
        mem = EpisodicMemory()
        mem.add_observation(make_obs(1, 6.0, resistance=7800.0))
        result = mem.summarize_recent()
        assert isinstance(result, str)
        assert len(result) > 0
        assert result != "No episodic memory recorded yet."

    def test_returns_nonempty_string_with_reflections(self):
        mem = EpisodicMemory()
        mem.add_reflection(make_reflection(1))
        result = mem.summarize_recent()
        assert isinstance(result, str)
        assert len(result) > 0
        assert result != "No episodic memory recorded yet."

    def test_summary_contains_deadrise(self):
        mem = EpisodicMemory()
        mem.add_observation(make_obs(2, 12.0, resistance=8100.0))
        assert "12.0" in mem.summarize_recent()

    def test_summary_contains_resistance(self):
        mem = EpisodicMemory()
        mem.add_observation(make_obs(1, 6.0, resistance=7800.0))
        assert "7800" in mem.summarize_recent()

    def test_summary_none_resistance_shown_as_none(self):
        mem = EpisodicMemory()
        mem.add_observation(make_obs(1, 6.0, resistance=None))
        assert "None" in mem.summarize_recent()

    def test_summary_contains_hypothesis(self):
        mem = EpisodicMemory()
        mem.add_reflection(make_reflection(1, hypothesis="Sharper deadrise suits higher speed."))
        assert "Sharper deadrise suits higher speed." in mem.summarize_recent()

    def test_n_limits_observations_shown(self):
        mem = EpisodicMemory()
        for i in range(6):
            mem.add_observation(make_obs(i, float(i * 2), resistance=7000.0 + i * 100))
        summary = mem.summarize_recent(n=2)
        # Only the last 2 observations should appear: iterations 4 and 5
        assert "iter 5" in summary
        assert "iter 4" in summary
        assert "iter 0" not in summary

    def test_n_zero_with_data_returns_sentinel(self):
        """n=0 means show nothing — sentinel is appropriate."""
        mem = EpisodicMemory()
        mem.add_observation(make_obs(1, 6.0))
        mem.add_reflection(make_reflection(1))
        result = mem.summarize_recent(n=0)
        assert result == "No episodic memory recorded yet."

    def test_n_larger_than_history_returns_all(self):
        mem = EpisodicMemory()
        mem.add_observation(make_obs(1, 4.0))
        mem.add_observation(make_obs(2, 8.0))
        summary = mem.summarize_recent(n=100)
        assert "iter 1" in summary
        assert "iter 2" in summary


# ---------------------------------------------------------------------------
# to_dict
# ---------------------------------------------------------------------------

class TestToDict:
    def test_returns_dict(self):
        assert isinstance(EpisodicMemory().to_dict(), dict)

    def test_has_expected_keys(self):
        d = EpisodicMemory().to_dict()
        assert "observations" in d
        assert "reflections" in d

    def test_json_serialisable_empty(self):
        serialised = json.dumps(EpisodicMemory().to_dict())
        assert isinstance(serialised, str)

    def test_json_serialisable_with_data(self):
        mem = EpisodicMemory()
        mem.add_observation(make_obs(1, 6.0, resistance=7800.0))
        mem.add_reflection(
            make_reflection(
                1,
                hypothesis="Lower deadrise at this speed.",
                evidence=["obs at 6° = 7800 N"],
            )
        )
        serialised = json.dumps(mem.to_dict())
        assert isinstance(serialised, str)

    def test_dict_counts_match(self):
        mem = EpisodicMemory()
        for i in range(3):
            mem.add_observation(make_obs(i, float(i * 4)))
        mem.add_reflection(make_reflection(2))
        d = mem.to_dict()
        assert len(d["observations"]) == 3
        assert len(d["reflections"]) == 1

    def test_observation_fields_present(self):
        mem = EpisodicMemory()
        mem.add_observation(make_obs(1, 6.0, resistance=7500.0))
        rec = mem.to_dict()["observations"][0]
        expected = {
            "iteration", "deadrise_deg", "speed_kn", "resistance",
            "trim_deg", "heave", "tool_name", "status",
        }
        assert expected.issubset(rec.keys())

    def test_reflection_fields_present(self):
        mem = EpisodicMemory()
        mem.add_reflection(make_reflection(1))
        rec = mem.to_dict()["reflections"][0]
        expected = {"iteration", "hypothesis", "trend", "action_taken", "evidence"}
        assert expected.issubset(rec.keys())
