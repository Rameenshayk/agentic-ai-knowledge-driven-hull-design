"""
tests/test_t5_reflection.py — unit tests for t5_reflection.

SharedState and Observation objects are built directly.
No CSV files are read; no LLM or ollama calls are made.
"""

import json

import pytest

from planing_hull_agent.state import Observation, SharedState
from planing_hull_agent.tools.t5_reflection import reflect


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_obs(
    iteration: int,
    deadrise_deg: float,
    resistance: float | None,
    speed_kn: float = 25.0,
    status: str = "ok",
) -> Observation:
    return Observation(
        iteration=iteration,
        deadrise_deg=deadrise_deg,
        speed_kn=speed_kn,
        resistance=resistance,
    )


def state_with_obs(*observations: Observation) -> SharedState:
    """Build a SharedState with the given observations already added."""
    state = SharedState()
    for obs in observations:
        state.add_observation(obs)
    return state


# ---------------------------------------------------------------------------
# Empty / error guards
# ---------------------------------------------------------------------------

class TestGuards:
    def test_empty_state_returns_status_empty(self):
        result = reflect(SharedState())
        assert result["status"] == "empty"

    def test_empty_state_has_tool_name(self):
        result = reflect(SharedState())
        assert result["tool_name"] == "t5_reflection"

    def test_empty_state_has_message(self):
        result = reflect(SharedState())
        assert "No observation available for reflection." == result["message"]

    def test_none_resistance_returns_status_error(self):
        state = state_with_obs(make_obs(1, 6.0, resistance=None))
        result = reflect(state)
        assert result["status"] == "error"

    def test_none_resistance_has_tool_name(self):
        state = state_with_obs(make_obs(1, 6.0, resistance=None))
        result = reflect(state)
        assert result["tool_name"] == "t5_reflection"

    def test_none_resistance_has_message(self):
        state = state_with_obs(make_obs(1, 6.0, resistance=None))
        result = reflect(state)
        assert result["message"] == "Observation has no resistance value."

    def test_error_path_does_not_add_reflection(self):
        """State must remain clean when validation fails."""
        state = state_with_obs(make_obs(1, 6.0, resistance=None))
        reflect(state)
        assert len(state.reflections) == 0

    def test_empty_path_does_not_add_reflection(self):
        state = SharedState()
        reflect(state)
        assert len(state.reflections) == 0


# ---------------------------------------------------------------------------
# Observation resolution
# ---------------------------------------------------------------------------

class TestObservationResolution:
    def test_uses_explicit_observation_argument(self):
        """Explicit obs overrides state.observations[-1]."""
        state = state_with_obs(make_obs(1, 6.0, resistance=8000.0))
        explicit = make_obs(2, 10.0, resistance=7500.0)
        state.add_observation(explicit)
        # pass a different explicit obs; reflect should use *that* one
        other = make_obs(3, 4.0, resistance=9000.0)
        result = reflect(state, observation=other)
        assert result["status"] == "ok"
        assert result["reflection"]["iteration"] == 3

    def test_uses_latest_state_observation_when_none_given(self):
        """When observation=None, reflect uses state.observations[-1]."""
        state = state_with_obs(
            make_obs(1, 6.0, resistance=8000.0),
            make_obs(2, 10.0, resistance=7500.0),
        )
        result = reflect(state)
        assert result["status"] == "ok"
        assert result["reflection"]["iteration"] == 2

    def test_explicit_obs_not_yet_in_state_is_still_processed(self):
        """Explicit obs not added to state yet still generates a valid response."""
        state = SharedState()
        obs = make_obs(1, 8.0, resistance=8200.0)
        result = reflect(state, observation=obs)
        assert result["status"] == "ok"


# ---------------------------------------------------------------------------
# Hypothesis
# ---------------------------------------------------------------------------

class TestHypothesis:
    def test_best_resistance_hypothesis(self):
        """Single observation — it must be the best."""
        state = state_with_obs(make_obs(1, 6.0, resistance=7800.0))
        result = reflect(state)
        assert result["reflection"]["hypothesis"] == (
            "Current evaluation is the best resistance observed so far."
        )

    def test_non_improvement_hypothesis(self):
        """Second observation worse than first — non-improvement hypothesis."""
        state = state_with_obs(
            make_obs(1, 6.0, resistance=7800.0),
            make_obs(2, 10.0, resistance=9000.0),
        )
        result = reflect(state)
        assert result["reflection"]["hypothesis"] == (
            "Current evaluation does not improve upon the best observed resistance."
        )

    def test_new_best_hypothesis_after_improvement(self):
        """Third observation better than all — best hypothesis."""
        state = state_with_obs(
            make_obs(1, 6.0,  resistance=9000.0),
            make_obs(2, 10.0, resistance=8000.0),
            make_obs(3, 4.0,  resistance=7000.0),
        )
        result = reflect(state)
        assert result["reflection"]["hypothesis"] == (
            "Current evaluation is the best resistance observed so far."
        )

    def test_equal_to_best_is_still_best(self):
        """Resistance exactly equal to current best → best hypothesis."""
        state = state_with_obs(
            make_obs(1, 6.0, resistance=7800.0),
            make_obs(2, 8.0, resistance=7800.0),
        )
        result = reflect(state)
        assert result["reflection"]["hypothesis"] == (
            "Current evaluation is the best resistance observed so far."
        )


# ---------------------------------------------------------------------------
# Trend
# ---------------------------------------------------------------------------

class TestTrend:
    def test_first_observation_insufficient_history(self):
        state = state_with_obs(make_obs(1, 6.0, resistance=8000.0))
        result = reflect(state)
        assert result["reflection"]["trend"] == (
            "insufficient history to determine trend"
        )

    def test_trend_resistance_decreased(self):
        state = state_with_obs(
            make_obs(1, 6.0,  resistance=9000.0),
            make_obs(2, 10.0, resistance=7500.0),
        )
        result = reflect(state)
        assert result["reflection"]["trend"] == (
            "resistance decreased compared with previous evaluation"
        )

    def test_trend_resistance_increased(self):
        state = state_with_obs(
            make_obs(1, 6.0,  resistance=7500.0),
            make_obs(2, 10.0, resistance=9000.0),
        )
        result = reflect(state)
        assert result["reflection"]["trend"] == (
            "resistance increased compared with previous evaluation"
        )

    def test_trend_resistance_unchanged(self):
        state = state_with_obs(
            make_obs(1, 6.0, resistance=8000.0),
            make_obs(2, 8.0, resistance=8000.0),
        )
        result = reflect(state)
        assert result["reflection"]["trend"] == (
            "resistance unchanged compared with previous evaluation"
        )

    def test_skips_none_resistance_when_finding_previous(self):
        """None-resistance observations must be skipped when finding the previous valid value."""
        state = state_with_obs(
            make_obs(1, 6.0,  resistance=9000.0),
            make_obs(2, 8.0,  resistance=None),    # skipped
            make_obs(3, 10.0, resistance=7500.0),
        )
        result = reflect(state)
        # Previous valid resistance is 9000; 7500 < 9000 → decreased
        assert result["reflection"]["trend"] == (
            "resistance decreased compared with previous evaluation"
        )

    def test_explicit_obs_not_in_state_uses_full_state_as_previous(self):
        """When obs is explicit and not yet in state, all state observations count as previous."""
        state = state_with_obs(make_obs(1, 6.0, resistance=9000.0))
        explicit = make_obs(2, 10.0, resistance=7000.0)
        result = reflect(state, observation=explicit)
        # Previous valid = 9000; 7000 < 9000 → decreased
        assert result["reflection"]["trend"] == (
            "resistance decreased compared with previous evaluation"
        )

    def test_explicit_obs_already_in_state_excludes_itself(self):
        """When obs is already state.observations[-1], trend looks before it."""
        state = state_with_obs(
            make_obs(1, 6.0,  resistance=9000.0),
            make_obs(2, 10.0, resistance=7000.0),
        )
        # Pass the last obs explicitly — should exclude it from 'previous'
        last_obs = state.observations[-1]
        result = reflect(state, observation=last_obs)
        assert result["reflection"]["trend"] == (
            "resistance decreased compared with previous evaluation"
        )


# ---------------------------------------------------------------------------
# Evidence format
# ---------------------------------------------------------------------------

class TestEvidence:
    def test_evidence_contains_latest_observation(self):
        state = state_with_obs(make_obs(1, 6.0, resistance=7800.0))
        result = reflect(state)
        evidence = result["reflection"]["evidence"]
        assert any("latest:" in e for e in evidence)

    def test_evidence_latest_exact_format(self):
        state = state_with_obs(make_obs(1, 6.0, resistance=7800.0))
        result = reflect(state)
        evidence = result["reflection"]["evidence"]
        assert "latest: deadrise=6.0 deg resistance=7800 N" in evidence

    def test_evidence_contains_best_observation(self):
        state = state_with_obs(make_obs(1, 6.0, resistance=7800.0))
        result = reflect(state)
        evidence = result["reflection"]["evidence"]
        assert any("best:" in e for e in evidence)

    def test_evidence_best_exact_format(self):
        state = state_with_obs(make_obs(1, 6.0, resistance=7800.0))
        result = reflect(state)
        evidence = result["reflection"]["evidence"]
        assert "best: deadrise=6.0 deg resistance=7800 N" in evidence

    def test_evidence_contains_action_when_provided(self):
        state = state_with_obs(make_obs(1, 6.0, resistance=7800.0))
        result = reflect(state, action_taken="query_bo")
        evidence = result["reflection"]["evidence"]
        assert "action: query_bo" in evidence

    def test_evidence_has_no_action_entry_when_empty(self):
        state = state_with_obs(make_obs(1, 6.0, resistance=7800.0))
        result = reflect(state, action_taken="")
        evidence = result["reflection"]["evidence"]
        assert not any("action:" in e for e in evidence)

    def test_evidence_resistance_rounded_to_integer(self):
        """Resistance format string uses :.0f — must be a whole number."""
        state = state_with_obs(make_obs(1, 6.0, resistance=7800.7))
        result = reflect(state)
        evidence = result["reflection"]["evidence"]
        assert "7801 N" in evidence[0]  # :.0f rounds 7800.7 → 7801


# ---------------------------------------------------------------------------
# State mutation
# ---------------------------------------------------------------------------

class TestStateMutation:
    def test_reflection_added_to_state(self):
        state = state_with_obs(make_obs(1, 6.0, resistance=7800.0))
        reflect(state)
        assert len(state.reflections) == 1

    def test_multiple_reflects_add_multiple_records(self):
        state = state_with_obs(
            make_obs(1, 6.0,  resistance=8000.0),
            make_obs(2, 10.0, resistance=7500.0),
        )
        reflect(state)            # reflects on obs 2 (latest)
        reflect(state)            # reflects on obs 2 again
        assert len(state.reflections) == 2

    def test_stored_reflection_matches_returned(self):
        state = state_with_obs(make_obs(1, 6.0, resistance=7800.0))
        result = reflect(state)
        stored = state.reflections[-1]
        assert stored.iteration == result["reflection"]["iteration"]
        assert stored.hypothesis == result["reflection"]["hypothesis"]


# ---------------------------------------------------------------------------
# action_taken
# ---------------------------------------------------------------------------

class TestActionTaken:
    def test_action_taken_in_reflection_output(self):
        state = state_with_obs(make_obs(1, 6.0, resistance=7800.0))
        result = reflect(state, action_taken="t4_orca3d_oracle")
        assert result["reflection"]["action_taken"] == "t4_orca3d_oracle"

    def test_action_taken_empty_string_is_valid(self):
        state = state_with_obs(make_obs(1, 6.0, resistance=7800.0))
        result = reflect(state)
        assert result["status"] == "ok"
        assert result["reflection"]["action_taken"] == ""


# ---------------------------------------------------------------------------
# Best dict and field naming
# ---------------------------------------------------------------------------

class TestBestDictAndNaming:
    def test_best_contains_resistance_N(self):
        state = state_with_obs(make_obs(1, 6.0, resistance=7800.0))
        result = reflect(state)
        assert "resistance_N" in result["best"]

    def test_best_does_not_expose_raw_resistance(self):
        state = state_with_obs(make_obs(1, 6.0, resistance=7800.0))
        result = reflect(state)
        assert "resistance" not in result["best"]

    def test_best_resistance_N_correct_value(self):
        state = state_with_obs(make_obs(1, 6.0, resistance=7800.0))
        result = reflect(state)
        assert result["best"]["resistance_N"] == pytest.approx(7800.0)

    def test_best_points_to_minimum_resistance(self):
        state = state_with_obs(
            make_obs(1, 6.0,  resistance=9000.0),
            make_obs(2, 10.0, resistance=7200.0),  # best
            make_obs(3, 14.0, resistance=8500.0),
        )
        result = reflect(state)
        assert result["best"]["deadrise_deg"] == pytest.approx(10.0)
        assert result["best"]["resistance_N"] == pytest.approx(7200.0)

    def test_best_contains_speed_kn(self):
        state = state_with_obs(make_obs(1, 6.0, resistance=7800.0, speed_kn=28.0))
        result = reflect(state)
        assert result["best"]["speed_kn"] == pytest.approx(28.0)


# ---------------------------------------------------------------------------
# JSON serialisability
# ---------------------------------------------------------------------------

class TestSerialisation:
    def test_ok_response_is_json_serialisable(self):
        state = state_with_obs(
            make_obs(1, 6.0,  resistance=9000.0),
            make_obs(2, 10.0, resistance=7500.0),
        )
        result = reflect(state, action_taken="t1_case_retrieval")
        serialised = json.dumps(result)
        assert isinstance(serialised, str)

    def test_empty_response_is_json_serialisable(self):
        serialised = json.dumps(reflect(SharedState()))
        assert isinstance(serialised, str)

    def test_error_response_is_json_serialisable(self):
        state = state_with_obs(make_obs(1, 6.0, resistance=None))
        serialised = json.dumps(reflect(state))
        assert isinstance(serialised, str)
