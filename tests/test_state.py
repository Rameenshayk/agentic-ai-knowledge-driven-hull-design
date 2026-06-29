"""
tests/test_state.py — unit tests for planing_hull_agent.state.

No external dependencies; no LLM calls.
"""

import json

import pytest

from planing_hull_agent.state import (
    CaseRecord,
    DesignConfig,
    Observation,
    ReflectionRecord,
    SharedState,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_obs(iteration: int, deadrise_deg: float, resistance: float | None) -> Observation:
    return Observation(
        iteration=iteration,
        deadrise_deg=deadrise_deg,
        speed_kn=25.0,
        resistance=resistance,
    )


# ---------------------------------------------------------------------------
# SharedState — defaults
# ---------------------------------------------------------------------------

class TestSharedStateDefaults:
    def test_default_candidate_angles(self):
        state = SharedState()
        assert state.candidate_angles == [2, 4, 6, 8, 10, 12, 14, 16, 18]

    def test_defaults_are_empty_collections(self):
        state = SharedState()
        assert state.evaluated_angles == []
        assert state.observations == []
        assert state.reflections == []
        assert state.case_records == []

    def test_candidate_angles_are_independent_instances(self):
        """Two SharedState instances must not share the same list object."""
        s1 = SharedState()
        s2 = SharedState()
        s1.candidate_angles.append(99.0)
        assert 99.0 not in s2.candidate_angles


# ---------------------------------------------------------------------------
# add_case
# ---------------------------------------------------------------------------

class TestAddCase:
    def test_add_case_appends_record(self):
        state = SharedState()
        record = CaseRecord(
            case_id="C001",
            source="orca3d_study",
            deadrise_deg=12.0,
            speed_kn=25.0,
            resistance=8200.0,
        )
        state.add_case(record)
        assert len(state.case_records) == 1
        assert state.case_records[0].case_id == "C001"

    def test_add_multiple_cases(self):
        state = SharedState()
        for i in range(3):
            state.add_case(
                CaseRecord(case_id=f"C{i}", source="test", deadrise_deg=float(i * 2), speed_kn=20.0)
            )
        assert len(state.case_records) == 3


# ---------------------------------------------------------------------------
# add_observation
# ---------------------------------------------------------------------------

class TestAddObservation:
    def test_observation_is_appended(self):
        state = SharedState()
        obs = make_obs(iteration=1, deadrise_deg=6.0, resistance=7800.0)
        state.add_observation(obs)
        assert len(state.observations) == 1

    def test_evaluated_angles_updated(self):
        state = SharedState()
        state.add_observation(make_obs(1, 6.0, 7800.0))
        assert 6.0 in state.evaluated_angles

    def test_evaluated_angles_no_duplicates(self):
        state = SharedState()
        state.add_observation(make_obs(1, 6.0, 7800.0))
        state.add_observation(make_obs(2, 6.0, 7750.0))  # same angle, second eval
        assert state.evaluated_angles.count(6.0) == 1

    def test_current_iteration_updated(self):
        state = SharedState()
        state.add_observation(make_obs(1, 6.0, 7800.0))
        state.add_observation(make_obs(3, 10.0, 7200.0))
        assert state.current_iteration == 3

    def test_current_iteration_not_decreased(self):
        state = SharedState()
        state.add_observation(make_obs(5, 6.0, 7800.0))
        state.add_observation(make_obs(2, 8.0, 8100.0))  # earlier iteration added later
        assert state.current_iteration == 5


# ---------------------------------------------------------------------------
# unevaluated_angles
# ---------------------------------------------------------------------------

class TestUnevaluatedAngles:
    def test_all_unevaluated_initially(self):
        state = SharedState()
        assert state.unevaluated_angles() == state.candidate_angles

    def test_removes_evaluated_angle(self):
        state = SharedState()
        state.add_observation(make_obs(1, 4.0, 9000.0))
        unevaluated = state.unevaluated_angles()
        assert 4.0 not in unevaluated
        assert len(unevaluated) == len(state.candidate_angles) - 1

    def test_empty_when_all_evaluated(self):
        state = SharedState()
        for angle in state.candidate_angles:
            state.add_observation(make_obs(1, angle, 7000.0))
        assert state.unevaluated_angles() == []


# ---------------------------------------------------------------------------
# best_observation
# ---------------------------------------------------------------------------

class TestBestObservation:
    def test_returns_none_when_no_observations(self):
        assert SharedState().best_observation() is None

    def test_returns_none_when_all_resistance_is_none(self):
        state = SharedState()
        state.add_observation(make_obs(1, 6.0, None))
        assert state.best_observation() is None

    def test_returns_minimum_resistance(self):
        state = SharedState()
        state.add_observation(make_obs(1, 6.0, 9000.0))
        state.add_observation(make_obs(2, 10.0, 7200.0))  # lowest
        state.add_observation(make_obs(3, 14.0, 8500.0))
        best = state.best_observation()
        assert best is not None
        assert best.deadrise_deg == 10.0
        assert best.resistance == 7200.0

    def test_ignores_none_resistance_entries(self):
        state = SharedState()
        state.add_observation(make_obs(1, 4.0, None))
        state.add_observation(make_obs(2, 8.0, 8800.0))
        best = state.best_observation()
        assert best is not None
        assert best.deadrise_deg == 8.0


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------

class TestSummary:
    def test_summary_is_nonempty_string_with_observations(self):
        state = SharedState()
        state.add_observation(make_obs(1, 4.0, 7498.0))
        result = state.summary()
        assert isinstance(result, str)
        assert len(result) > 0

    def test_summary_contains_iteration(self):
        state = SharedState()
        state.add_observation(make_obs(3, 4.0, 7498.0))
        assert "3" in state.summary()

    def test_summary_contains_best_angle(self):
        state = SharedState()
        state.add_observation(make_obs(1, 4.0, 7498.0))
        summary = state.summary()
        assert "4" in summary

    def test_summary_shows_none_yet_before_any_resistance(self):
        state = SharedState()
        state.add_observation(make_obs(1, 4.0, None))
        assert "none yet" in state.summary()


# ---------------------------------------------------------------------------
# to_dict
# ---------------------------------------------------------------------------

class TestToDict:
    def test_to_dict_returns_dict(self):
        state = SharedState()
        assert isinstance(state.to_dict(), dict)

    def test_to_dict_has_expected_keys(self):
        state = SharedState()
        d = state.to_dict()
        expected_keys = {
            "design_brief",
            "candidate_angles",
            "current_iteration",
            "evaluated_angles",
            "observations",
            "reflections",
            "case_records",
        }
        assert expected_keys.issubset(d.keys())

    def test_to_dict_is_json_serialisable(self):
        state = SharedState(design_brief="Minimise resistance at 25 kn")
        state.add_observation(make_obs(1, 6.0, 7800.0))
        state.add_case(
            CaseRecord(case_id="C1", source="test", deadrise_deg=6.0, speed_kn=25.0)
        )
        state.add_reflection(
            ReflectionRecord(
                iteration=1,
                hypothesis="Lower deadrise reduces wetted area at high speed.",
                trend="decreasing",
                action_taken="query_bo",
                evidence=["obs at 6° shows 7800 N"],
            )
        )
        serialised = json.dumps(state.to_dict())  # raises if not serialisable
        assert isinstance(serialised, str)

    def test_to_dict_observations_list(self):
        state = SharedState()
        state.add_observation(make_obs(1, 10.0, 8200.0))
        d = state.to_dict()
        assert len(d["observations"]) == 1
        assert d["observations"][0]["deadrise_deg"] == 10.0


# ---------------------------------------------------------------------------
# DesignConfig
# ---------------------------------------------------------------------------

class TestDesignConfig:
    def test_instantiation_with_required_fields_only(self):
        cfg = DesignConfig(displacement_kg=3000.0, beam_m=3.5)
        assert cfg.displacement_kg == 3000.0
        assert cfg.beam_m == 3.5

    def test_default_rho_kg_m3(self):
        cfg = DesignConfig(displacement_kg=3000.0, beam_m=3.5)
        assert cfg.rho_kg_m3 == 1025.0

    def test_rho_kg_m3_can_be_overridden(self):
        cfg = DesignConfig(displacement_kg=3000.0, beam_m=3.5, rho_kg_m3=1000.0)
        assert cfg.rho_kg_m3 == 1000.0

    def test_is_dataclass(self):
        assert hasattr(DesignConfig, "__dataclass_fields__")

    def test_does_not_have_speed_kn_field(self):
        assert "speed_kn" not in DesignConfig.__dataclass_fields__

    def test_json_serialisable_via_dict(self):
        cfg = DesignConfig(displacement_kg=3000.0, beam_m=3.5)
        serialised = json.dumps(cfg.__dict__)
        assert isinstance(serialised, str)
