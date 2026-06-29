"""
tests/test_t3_bo_assistant.py — unit tests for t3_bo_assistant.

SharedState and Observation objects are built directly.
No CSV files are read; no LLM or ollama calls are made.
"""

import json

import pytest

from planing_hull_agent.state import Observation, SharedState
from planing_hull_agent.tools.t3_bo_assistant import _space_filling_design, suggest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SPEED = 25.0   # reference speed used across most tests

# 10 evenly-spaced candidates used in space-filling tests
CANDIDATES_10 = [float(i * 2) for i in range(10)]  # 0, 2, 4, …, 18


def make_obs(
    iteration: int,
    deadrise_deg: float,
    resistance: float | None,
    speed_kn: float = SPEED,
) -> Observation:
    return Observation(
        iteration=iteration,
        deadrise_deg=deadrise_deg,
        speed_kn=speed_kn,
        resistance=resistance,
    )


def state_with_candidate_angles(
    candidates: list[float],
    observations: list[Observation] | None = None,
) -> SharedState:
    """Build a SharedState with fixed candidate angles and optional observations."""
    state = SharedState(candidate_angles=list(candidates))
    for obs in (observations or []):
        state.add_observation(obs)
    return state


def state_with_n_obs(n: int, candidates: list[float] | None = None) -> SharedState:
    """Build state with n observations at the first n candidate angles."""
    if candidates is None:
        candidates = [float(i * 2) for i in range(1, 10)]   # 2, 4, 6, …, 18
    obs = [make_obs(i + 1, candidates[i], 8000.0 + i * 200) for i in range(n)]
    return state_with_candidate_angles(candidates, obs)


# ---------------------------------------------------------------------------
# _space_filling_design — unit tests for the helper directly
# ---------------------------------------------------------------------------

class TestSpaceFillingDesign:
    def test_ten_candidates_returns_expected_design(self):
        """Docstring example: [0..18 step 2] → [2.0, 16.0, 10.0]."""
        design = _space_filling_design([0, 2, 4, 6, 8, 10, 12, 14, 16, 18])
        assert design == [2.0, 16.0, 10.0]

    def test_three_candidates_returns_only_interior(self):
        """Docstring example: [4, 8, 12] → [8.0] (only interior point)."""
        design = _space_filling_design([4.0, 8.0, 12.0])
        assert design == [8.0]

    def test_empty_list_returns_empty(self):
        assert _space_filling_design([]) == []

    def test_single_element_returns_that_element(self):
        design = _space_filling_design([7.0])
        assert design == [7.0]

    def test_two_elements_returns_both_sorted(self):
        # n=2: fewer than 3 candidates → return all sorted (no interior exists)
        design = _space_filling_design([0.0, 10.0])
        assert design == [0.0, 10.0]
        assert len(design) == len(set(design))  # no duplicates

    def test_no_duplicate_values_in_result(self):
        """Percentiles that collapse to the same index are deduplicated."""
        for n in range(1, 12):
            candidates = [float(i) for i in range(n)]
            design = _space_filling_design(candidates)
            assert len(design) == len(set(design)), (
                f"n={n}: design {design} contains duplicates"
            )

    def test_all_returned_values_are_floats(self):
        design = _space_filling_design([0, 2, 4, 6, 8, 10, 12, 14, 16, 18])
        for v in design:
            assert isinstance(v, float), f"{v!r} is {type(v)}, expected float"

    def test_returned_values_are_subset_of_input(self):
        candidates = [1.0, 3.0, 5.0, 7.0, 9.0]
        design = _space_filling_design(candidates)
        for v in design:
            assert v in candidates

    def test_input_order_does_not_affect_result(self):
        """Function sorts internally; shuffled input gives same design."""
        ordered  = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0]
        shuffled = [14.0, 2.0, 18.0, 6.0, 10.0, 4.0, 0.0, 8.0, 16.0, 12.0]
        assert _space_filling_design(ordered) == _space_filling_design(shuffled)

    def test_max_three_design_points(self):
        """Never returns more than 3 design points."""
        for n in range(1, 20):
            candidates = [float(i) for i in range(n)]
            assert len(_space_filling_design(candidates)) <= 3


# ---------------------------------------------------------------------------
# Space-filling initial design phase — suggest() behaviour
# ---------------------------------------------------------------------------

class TestSpaceFilling:
    """
    CANDIDATES_10 = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]
    sf_design     = [2.0, 16.0, 10.0]  (first / last / mid interior of 10 angles)
    """

    def test_no_obs_suggests_first_interior_point(self):
        """First suggestion is the first interior candidate (2.0)."""
        state = state_with_candidate_angles(CANDIDATES_10)
        result = suggest(state, speed_kn=SPEED)
        assert result["status"] == "ok"
        assert result["suggestion"]["deadrise_deg"] == 2.0

    def test_no_obs_reason_contains_space_filling(self):
        state = state_with_candidate_angles(CANDIDATES_10)
        result = suggest(state, speed_kn=SPEED)
        assert "space-filling" in result["suggestion"]["reason"]

    def test_no_obs_gp_not_fitted(self):
        state = state_with_candidate_angles(CANDIDATES_10)
        result = suggest(state, speed_kn=SPEED)
        assert result["gp_fitted"] is False

    def test_after_first_sf_point_suggests_last_interior(self):
        """After evaluating first interior (2.0), next sf point is last interior (16.0)."""
        state = state_with_candidate_angles(
            CANDIDATES_10,
            [make_obs(1, 2.0, 8000.0)],
        )
        result = suggest(state, speed_kn=SPEED)
        assert result["suggestion"]["deadrise_deg"] == 16.0
        assert "space-filling" in result["suggestion"]["reason"]

    def test_after_two_sf_points_suggests_mid(self):
        """After evaluating first and last interior, next sf point is midpoint (10.0)."""
        state = state_with_candidate_angles(
            CANDIDATES_10,
            [make_obs(1, 2.0, 8000.0), make_obs(2, 16.0, 7800.0)],
        )
        result = suggest(state, speed_kn=SPEED)
        assert result["suggestion"]["deadrise_deg"] == 10.0
        assert "space-filling" in result["suggestion"]["reason"]

    def test_gp_activates_after_three_speed_matched_obs(self):
        """Once n_train ≥ 3, GP phase is active and gp_fitted is True."""
        state = state_with_candidate_angles(
            CANDIDATES_10,
            [
                make_obs(1, 2.0,  8000.0),
                make_obs(2, 16.0, 7800.0),
                make_obs(3, 10.0, 7600.0),
            ],
        )
        result = suggest(state, speed_kn=SPEED)
        assert result["gp_fitted"] is True
        assert result["n_training_points"] == 3

    def test_evaluating_non_sf_point_does_not_advance_sf_sequence(self):
        """Evaluating an angle outside sf_design keeps all 3 sf points pending."""
        # Evaluate 4.0, which is NOT in sf_design=[2.0, 16.0, 10.0]
        state = state_with_candidate_angles(
            CANDIDATES_10,
            [make_obs(1, 4.0, 7900.0)],
        )
        result = suggest(state, speed_kn=SPEED)
        # All 3 sf design points still unevaluated; first remains 2.0
        assert result["suggestion"]["deadrise_deg"] == 2.0
        assert "space-filling" in result["suggestion"]["reason"]

    def test_suggestion_always_in_unevaluated_set(self):
        """Suggestion must be an unevaluated candidate at every step."""
        for n_obs in range(len(CANDIDATES_10) - 1):
            obs = [
                make_obs(i + 1, CANDIDATES_10[i], 8000.0 - i * 100)
                for i in range(n_obs)
            ]
            state = state_with_candidate_angles(CANDIDATES_10, obs)
            result = suggest(state, speed_kn=SPEED)
            if result["status"] == "ok":
                unevaluated = state.unevaluated_angles()
                assert result["suggestion"]["deadrise_deg"] in unevaluated, (
                    f"n_obs={n_obs}: suggestion "
                    f"{result['suggestion']['deadrise_deg']} not in {unevaluated}"
                )

    def test_space_filling_reason_includes_point_ordinal(self):
        """Reason string includes which point in the sequence is being suggested."""
        state = state_with_candidate_angles(CANDIDATES_10)
        result = suggest(state, speed_kn=SPEED)
        # e.g. "space-filling design point 1/3 ..."
        assert "1/" in result["suggestion"]["reason"]


# ---------------------------------------------------------------------------
# Status complete
# ---------------------------------------------------------------------------

class TestComplete:
    def test_all_evaluated_returns_status_complete(self):
        state = state_with_n_obs(5, candidates=[2.0, 4.0, 6.0, 8.0, 10.0])
        result = suggest(state, speed_kn=SPEED)
        assert result["status"] == "complete"

    def test_complete_tool_name(self):
        state = state_with_n_obs(3, candidates=[4.0, 8.0, 12.0])
        result = suggest(state, speed_kn=SPEED)
        assert result["tool_name"] == "t3_bo_assistant"

    def test_complete_has_empty_predictions(self):
        state = state_with_n_obs(3, candidates=[4.0, 8.0, 12.0])
        result = suggest(state, speed_kn=SPEED)
        assert result["predictions"] == []

    def test_complete_gp_fitted_false(self):
        state = state_with_n_obs(3, candidates=[4.0, 8.0, 12.0])
        result = suggest(state, speed_kn=SPEED)
        assert result["gp_fitted"] is False

    def test_complete_n_training_points_zero(self):
        state = state_with_n_obs(3, candidates=[4.0, 8.0, 12.0])
        result = suggest(state, speed_kn=SPEED)
        assert result["n_training_points"] == 0


# ---------------------------------------------------------------------------
# Status ok — structure
# ---------------------------------------------------------------------------

class TestStatusOk:
    def test_returns_status_ok_with_unevaluated_angles(self):
        state = state_with_candidate_angles([4.0, 8.0, 12.0])
        result = suggest(state, speed_kn=SPEED)
        assert result["status"] == "ok"

    def test_tool_name_present(self):
        state = state_with_candidate_angles([4.0, 8.0, 12.0])
        result = suggest(state, speed_kn=SPEED)
        assert result["tool_name"] == "t3_bo_assistant"

    def test_all_expected_keys_present(self):
        state = state_with_candidate_angles([4.0, 8.0])
        result = suggest(state, speed_kn=SPEED)
        expected = {
            "status", "tool_name", "suggestion", "predictions",
            "gp_fitted", "n_training_points", "warnings",
        }
        assert expected.issubset(result.keys())

    def test_suggestion_contains_deadrise_deg_and_reason(self):
        state = state_with_candidate_angles([4.0, 8.0])
        result = suggest(state, speed_kn=SPEED)
        assert "deadrise_deg" in result["suggestion"]
        assert "reason" in result["suggestion"]

    def test_suggestion_is_valid_unevaluated_angle(self):
        candidates = [4.0, 8.0, 12.0, 16.0]
        state = state_with_candidate_angles(candidates)
        result = suggest(state, speed_kn=SPEED)
        assert result["suggestion"]["deadrise_deg"] in candidates

    def test_predictions_covers_all_unevaluated_angles(self):
        candidates = [4.0, 8.0, 12.0, 16.0]
        state = state_with_candidate_angles(candidates)
        result = suggest(state, speed_kn=SPEED)
        pred_angles = {p["deadrise_deg"] for p in result["predictions"]}
        assert pred_angles == set(candidates)

    def test_predictions_has_correct_keys(self):
        state = state_with_candidate_angles([6.0, 10.0])
        result = suggest(state, speed_kn=SPEED)
        for p in result["predictions"]:
            assert "deadrise_deg" in p
            assert "predicted_resistance_N" in p
            assert "uncertainty_N" in p
            assert "acquisition_score" in p


# ---------------------------------------------------------------------------
# GP fitting — threshold is _GP_MIN_POINTS = 3
# ---------------------------------------------------------------------------

class TestGPFitting:
    def test_gp_fitted_false_when_n_train_is_zero(self):
        state = state_with_candidate_angles([4.0, 8.0, 12.0])
        result = suggest(state, speed_kn=SPEED)
        assert result["gp_fitted"] is False
        assert result["n_training_points"] == 0

    def test_gp_fitted_false_when_n_train_is_one(self):
        state = state_with_candidate_angles(
            [4.0, 8.0, 12.0],
            [make_obs(1, 4.0, 8000.0)],
        )
        result = suggest(state, speed_kn=SPEED)
        assert result["gp_fitted"] is False
        assert result["n_training_points"] == 1

    def test_gp_fitted_false_when_n_train_is_two(self):
        """GP requires at least 3 speed-matched points (_GP_MIN_POINTS = 3)."""
        state = state_with_candidate_angles(
            [4.0, 8.0, 12.0, 16.0],
            [make_obs(1, 4.0, 8000.0), make_obs(2, 8.0, 7600.0)],
        )
        result = suggest(state, speed_kn=SPEED)
        assert result["gp_fitted"] is False
        assert result["n_training_points"] == 2

    def test_gp_fitted_true_when_n_train_ge_3(self):
        """GP activates once n_train ≥ 3."""
        state = state_with_candidate_angles(
            [4.0, 8.0, 12.0, 16.0, 20.0],
            [
                make_obs(1, 4.0,  8000.0),
                make_obs(2, 8.0,  7600.0),
                make_obs(3, 12.0, 7300.0),
            ],
        )
        result = suggest(state, speed_kn=SPEED)
        assert result["gp_fitted"] is True
        assert result["n_training_points"] == 3

    def test_gp_predictions_non_none_when_n_train_ge_3(self):
        """All prediction fields are non-None when the GP is fitted."""
        state = state_with_candidate_angles(
            [4.0, 8.0, 12.0, 16.0, 20.0],
            [
                make_obs(1, 4.0,  8000.0),
                make_obs(2, 8.0,  7600.0),
                make_obs(3, 12.0, 7300.0),
            ],
        )
        result = suggest(state, speed_kn=SPEED)
        for p in result["predictions"]:
            assert p["predicted_resistance_N"] is not None
            assert p["uncertainty_N"] is not None
            assert p["acquisition_score"] is not None


# ---------------------------------------------------------------------------
# Predictions sorting
# ---------------------------------------------------------------------------

class TestSorting:
    def test_predictions_sorted_by_acquisition_score_ascending(self):
        """GP-UCB scores are sorted ascending (lowest acquisition = best candidate)."""
        state = state_with_candidate_angles(
            [4.0, 8.0, 12.0, 16.0, 20.0],
            [
                make_obs(1, 4.0,  9000.0),
                make_obs(2, 8.0,  8000.0),
                make_obs(3, 12.0, 7500.0),
            ],
        )
        result = suggest(state, speed_kn=SPEED)
        scores = [p["acquisition_score"] for p in result["predictions"]
                  if p["acquisition_score"] is not None]
        assert scores == sorted(scores)

    def test_none_acquisition_scores_sort_last(self):
        """n_train == 0, no prior → all scores None; they all sort last."""
        state = state_with_candidate_angles([4.0, 8.0, 12.0])
        result = suggest(state, speed_kn=SPEED)
        scores = [p["acquisition_score"] for p in result["predictions"]]
        none_positions     = [i for i, s in enumerate(scores) if s is None]
        non_none_positions = [i for i, s in enumerate(scores) if s is not None]
        if none_positions and non_none_positions:
            assert max(non_none_positions) < min(none_positions)


# ---------------------------------------------------------------------------
# n_train == 0 cases
# ---------------------------------------------------------------------------

class TestNoTrainingData:
    def test_no_prior_gives_none_predictions(self):
        state = state_with_candidate_angles([6.0, 10.0])
        result = suggest(state, speed_kn=SPEED)
        for p in result["predictions"]:
            assert p["predicted_resistance_N"] is None
            assert p["acquisition_score"] is None

    def test_with_prior_returning_float_gives_non_none_predictions(self):
        state = state_with_candidate_angles([6.0, 10.0])

        def mock_prior(*, deadrise_deg, speed_kn):
            return 8000.0 + deadrise_deg * 50

        result = suggest(state, speed_kn=SPEED, prior_mean_fn=mock_prior)
        for p in result["predictions"]:
            assert p["predicted_resistance_N"] is not None
            assert p["acquisition_score"] is not None

    def test_with_prior_returning_dict_gives_non_none_predictions(self):
        state = state_with_candidate_angles([6.0, 10.0])

        def mock_prior(*, deadrise_deg, speed_kn):
            return {"status": "ok", "resistance_N": 8200.0}

        result = suggest(state, speed_kn=SPEED, prior_mean_fn=mock_prior)
        for p in result["predictions"]:
            assert p["predicted_resistance_N"] is not None

    def test_prior_failure_gives_none_predictions_without_crash(self):
        state = state_with_candidate_angles([6.0, 10.0])

        def bad_prior(*, deadrise_deg, speed_kn):
            raise RuntimeError("prior exploded")

        result = suggest(state, speed_kn=SPEED, prior_mean_fn=bad_prior)
        assert result["status"] == "ok"
        for p in result["predictions"]:
            assert p["predicted_resistance_N"] is None

    def test_prior_returning_error_status_gives_none_predictions(self):
        state = state_with_candidate_angles([6.0, 10.0])

        def error_prior(*, deadrise_deg, speed_kn):
            return {"status": "error", "message": "invalid input"}

        result = suggest(state, speed_kn=SPEED, prior_mean_fn=error_prior)
        for p in result["predictions"]:
            assert p["predicted_resistance_N"] is None


# ---------------------------------------------------------------------------
# Speed tolerance
# ---------------------------------------------------------------------------

class TestSpeedTolerance:
    def test_obs_within_tolerance_included(self):
        """Observation at speed ± 0.4 kn should be included."""
        state = state_with_candidate_angles(
            [4.0, 8.0, 12.0],
            [make_obs(1, 4.0, 8000.0, speed_kn=SPEED + 0.4)],
        )
        result = suggest(state, speed_kn=SPEED)
        assert result["n_training_points"] == 1

    def test_obs_outside_tolerance_excluded(self):
        """Observation at speed + 1.0 kn must be excluded."""
        state = state_with_candidate_angles(
            [4.0, 8.0, 12.0],
            [make_obs(1, 4.0, 8000.0, speed_kn=SPEED + 1.0)],
        )
        result = suggest(state, speed_kn=SPEED)
        assert result["n_training_points"] == 0

    def test_obs_at_exact_tolerance_boundary_included(self):
        """Tolerance is inclusive: |Δv| == 0.5 must be included."""
        state = state_with_candidate_angles(
            [4.0, 8.0, 12.0],
            [make_obs(1, 4.0, 8000.0, speed_kn=SPEED + 0.5)],
        )
        result = suggest(state, speed_kn=SPEED)
        assert result["n_training_points"] == 1

    def test_none_resistance_excluded_regardless_of_speed(self):
        state = state_with_candidate_angles(
            [4.0, 8.0, 12.0],
            [make_obs(1, 4.0, None, speed_kn=SPEED)],
        )
        result = suggest(state, speed_kn=SPEED)
        assert result["n_training_points"] == 0


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------

class TestWarnings:
    def test_speed_below_20_produces_warning(self):
        state = state_with_candidate_angles([6.0, 10.0])
        result = suggest(state, speed_kn=15.0)
        assert any("20 kn" in w for w in result["warnings"])

    def test_kappa_negative_produces_warning(self):
        state = state_with_candidate_angles(
            [4.0, 8.0, 12.0],
            [make_obs(1, 4.0, 8000.0), make_obs(2, 8.0, 7500.0)],
        )
        result = suggest(state, speed_kn=SPEED, kappa=-1.0)
        assert any("Negative kappa" in w for w in result["warnings"])

    def test_kappa_above_5_produces_warning(self):
        state = state_with_candidate_angles(
            [4.0, 8.0, 12.0],
            [make_obs(1, 4.0, 8000.0), make_obs(2, 8.0, 7500.0)],
        )
        result = suggest(state, speed_kn=SPEED, kappa=6.0)
        assert any("High kappa" in w for w in result["warnings"])

    def test_no_spurious_warnings_for_normal_inputs(self):
        """Space-filling phase with normal speed/kappa should produce no warnings."""
        state = state_with_candidate_angles(
            [4.0, 8.0, 12.0, 16.0],
            [make_obs(1, 4.0, 8000.0), make_obs(2, 8.0, 7600.0)],
        )
        result = suggest(state, speed_kn=SPEED, kappa=2.0)
        assert result["warnings"] == []

    def test_no_spurious_warnings_in_gp_phase(self):
        """GP phase with normal inputs should produce no warnings."""
        state = state_with_candidate_angles(
            [4.0, 8.0, 12.0, 16.0, 20.0],
            [
                make_obs(1, 4.0,  8000.0),
                make_obs(2, 8.0,  7600.0),
                make_obs(3, 12.0, 7300.0),
            ],
        )
        result = suggest(state, speed_kn=SPEED, kappa=2.0)
        assert result["warnings"] == []

    def test_warnings_is_always_a_list(self):
        state = state_with_candidate_angles([6.0])
        result = suggest(state, speed_kn=SPEED)
        assert isinstance(result["warnings"], list)

    def test_no_warning_for_zero_training_points(self):
        """Space-filling phase emits no warning for n_train == 0."""
        state = state_with_candidate_angles([6.0, 10.0])
        result = suggest(state, speed_kn=SPEED)
        assert not any("training" in w.lower() for w in result["warnings"])

    def test_no_warning_for_one_training_point(self):
        """Space-filling phase emits no warning for n_train == 1."""
        state = state_with_candidate_angles(
            [4.0, 8.0, 12.0],
            [make_obs(1, 4.0, 8000.0)],
        )
        result = suggest(state, speed_kn=SPEED)
        assert not any("training" in w.lower() for w in result["warnings"])


# ---------------------------------------------------------------------------
# Output field naming
# ---------------------------------------------------------------------------

class TestFieldNaming:
    def test_predictions_use_predicted_resistance_N(self):
        state = state_with_candidate_angles([4.0, 8.0, 12.0])
        result = suggest(state, speed_kn=SPEED)
        for p in result["predictions"]:
            assert "predicted_resistance_N" in p
            assert "resistance" not in p  # raw internal name must not leak

    def test_predictions_do_not_expose_raw_resistance(self):
        state = state_with_candidate_angles(
            [4.0, 8.0, 12.0],
            [make_obs(1, 4.0, 8000.0), make_obs(2, 8.0, 7500.0)],
        )
        result = suggest(state, speed_kn=SPEED)
        for p in result["predictions"]:
            assert "resistance" not in p


# ---------------------------------------------------------------------------
# JSON serialisability
# ---------------------------------------------------------------------------

class TestSerialisation:
    def test_ok_no_training_data_serialisable(self):
        state = state_with_candidate_angles([4.0, 8.0, 12.0])
        serialised = json.dumps(suggest(state, speed_kn=SPEED))
        assert isinstance(serialised, str)

    def test_ok_one_training_point_serialisable(self):
        state = state_with_candidate_angles(
            [4.0, 8.0, 12.0],
            [make_obs(1, 4.0, 8000.0)],
        )
        serialised = json.dumps(suggest(state, speed_kn=SPEED))
        assert isinstance(serialised, str)

    def test_ok_two_training_points_serialisable(self):
        state = state_with_candidate_angles(
            [4.0, 8.0, 12.0, 16.0],
            [make_obs(1, 4.0, 8000.0), make_obs(2, 8.0, 7600.0)],
        )
        serialised = json.dumps(suggest(state, speed_kn=SPEED))
        assert isinstance(serialised, str)

    def test_ok_gp_fitted_serialisable(self):
        state = state_with_candidate_angles(
            [4.0, 8.0, 12.0, 16.0, 20.0],
            [
                make_obs(1, 4.0,  8000.0),
                make_obs(2, 8.0,  7600.0),
                make_obs(3, 12.0, 7300.0),
            ],
        )
        serialised = json.dumps(suggest(state, speed_kn=SPEED))
        assert isinstance(serialised, str)

    def test_complete_status_serialisable(self):
        state = state_with_n_obs(3, candidates=[4.0, 8.0, 12.0])
        serialised = json.dumps(suggest(state, speed_kn=SPEED))
        assert isinstance(serialised, str)

    def test_no_numpy_scalars_in_gp_predictions(self):
        """All numeric values in GP-phase predictions must be native Python float."""
        import numpy as np
        state = state_with_candidate_angles(
            [4.0, 8.0, 12.0, 16.0, 20.0],
            [
                make_obs(1, 4.0,  8000.0),
                make_obs(2, 8.0,  7600.0),
                make_obs(3, 12.0, 7300.0),
            ],
        )
        result = suggest(state, speed_kn=SPEED)
        assert result["gp_fitted"] is True
        for p in result["predictions"]:
            for key, val in p.items():
                if val is not None and key != "deadrise_deg":
                    assert isinstance(val, float), (
                        f"{key}={val!r} is {type(val)}, expected float"
                    )
