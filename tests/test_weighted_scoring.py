"""
tests/test_weighted_scoring.py — unit tests for agent/weighted_scoring.py.

All tests are pure arithmetic; no registry, no OpenPlaning, no CSV files,
no LLM calls, no ollama.

Expected values are derived from first-principles arithmetic in each docstring
so the intent is self-documenting even if the test later fails.
"""

from __future__ import annotations

import math

import pytest

from planing_hull_agent.agent.weighted_scoring import (
    ScoringWeights,
    normalise_values,
    rank_candidates,
    score_candidate,
)

# Default weights for reference:
#   bo=0.35, t1=0.15, t2=0.25, lit=0.15, mem=0.10, expl_bonus=0.05
_W = ScoringWeights()


# ===========================================================================
# ScoringWeights dataclass
# ===========================================================================

class TestScoringWeights:
    def test_default_weights_sum_of_penalty_components(self):
        """
        The sum of the five penalty weights (not including exploration bonus)
        should equal exactly 1.0 with the default values:
        0.35 + 0.15 + 0.25 + 0.15 + 0.10 = 1.00.
        """
        w = ScoringWeights()
        total = w.bo_weight + w.t1_weight + w.t2_weight + w.literature_weight + w.memory_weight
        assert math.isclose(total, 1.0, rel_tol=1e-9)

    def test_custom_weights_accepted(self):
        w = ScoringWeights(bo_weight=0.5, t2_weight=0.5, t1_weight=0.0,
                           literature_weight=0.0, memory_weight=0.0,
                           exploration_bonus=0.0)
        assert w.bo_weight == 0.5
        assert w.t2_weight == 0.5


# ===========================================================================
# normalise_values
# ===========================================================================

class TestNormaliseValues:
    def test_empty_list_returns_empty(self):
        assert normalise_values([]) == []

    def test_single_value_returns_half(self):
        """One value has no range; convention is 0.5 (neutral)."""
        assert normalise_values([42.0]) == [0.5]

    def test_all_equal_returns_all_half(self):
        """Zero range → all 0.5."""
        assert normalise_values([7.0, 7.0, 7.0]) == [0.5, 0.5, 0.5]

    def test_min_maps_to_zero(self):
        result = normalise_values([0.0, 5.0, 10.0])
        assert result[0] == pytest.approx(0.0)

    def test_max_maps_to_one(self):
        result = normalise_values([0.0, 5.0, 10.0])
        assert result[-1] == pytest.approx(1.0)

    def test_midpoint_maps_to_half(self):
        result = normalise_values([0.0, 5.0, 10.0])
        assert result[1] == pytest.approx(0.5)

    def test_all_values_in_unit_interval(self):
        values = [1.0, 3.0, 7.0, 2.5, 9.9]
        for v in normalise_values(values):
            assert 0.0 <= v <= 1.0

    def test_length_preserved(self):
        values = [10.0, 20.0, 30.0, 40.0]
        assert len(normalise_values(values)) == len(values)

    def test_negative_values_handled(self):
        result = normalise_values([-10.0, 0.0, 10.0])
        assert result == pytest.approx([0.0, 0.5, 1.0])

    def test_two_values_boundary(self):
        """[lo, hi] → [0.0, 1.0] exactly."""
        assert normalise_values([3.0, 9.0]) == pytest.approx([0.0, 1.0])


# ===========================================================================
# score_candidate
# ===========================================================================

class TestScoreCandidate:
    """
    Numerical reference for all expected values (angle_range = 16, i.e. 2°–18°):

        bo_comp  = |candidate − bo_angle|  / 16
        t1_comp  = |candidate − t1_angle|  / 16
        lit_comp = |candidate − lit_angle| / 16
        score    = 0.35·bo + 0.15·t1 + 0.25·t2 + 0.15·lit + 0.10·mem
                   − 0.05·(1 if unevaluated else 0)
    """

    _RANGE = 16.0   # 18° − 2°

    def test_returns_float(self):
        s = score_candidate(candidate_angle=10.0, angle_range=self._RANGE)
        assert isinstance(s, float)

    def test_candidate_at_bo_angle_has_zero_bo_component(self):
        """
        If candidate == bo_angle, bo_comp = 0.  With t1=None (0.5 neutral),
        t2=0.5, lit=None (0.0), mem=0.0, unevaluated=True:
          score = 0.35·0 + 0.15·0.5 + 0.25·0.5 + 0 + 0 − 0.05
                = 0 + 0.075 + 0.125 + 0 + 0 − 0.05 = 0.150
        """
        s = score_candidate(
            candidate_angle=12.0, angle_range=self._RANGE,
            bo_angle=12.0, t1_angle=None, t2_component=0.5,
            lit_angle=None, memory_penalty=0.0, is_unevaluated=True,
        )
        assert s == pytest.approx(0.150, rel=1e-9)

    def test_candidate_far_from_bo_has_higher_score(self):
        """Candidate at bo_angle scores better than one far from it (all else equal)."""
        s_near = score_candidate(candidate_angle=6.0,  angle_range=self._RANGE, bo_angle=6.0)
        s_far  = score_candidate(candidate_angle=18.0, angle_range=self._RANGE, bo_angle=6.0)
        assert s_near < s_far

    def test_low_t2_component_reduces_score(self):
        """t2_component=0.0 scores better than t2_component=1.0, all else equal."""
        s_low  = score_candidate(candidate_angle=10.0, angle_range=self._RANGE, t2_component=0.0)
        s_high = score_candidate(candidate_angle=10.0, angle_range=self._RANGE, t2_component=1.0)
        assert s_low < s_high

    def test_t2_component_difference_equals_t2_weight_times_difference(self):
        """
        Δscore from t2 alone = t2_weight × (1.0 − 0.0) = 0.25.
        """
        s0 = score_candidate(candidate_angle=10.0, angle_range=self._RANGE, t2_component=0.0)
        s1 = score_candidate(candidate_angle=10.0, angle_range=self._RANGE, t2_component=1.0)
        assert (s1 - s0) == pytest.approx(_W.t2_weight * 1.0, rel=1e-9)

    def test_unevaluated_scores_lower_than_evaluated(self):
        """exploration_bonus is subtracted for unevaluated; evaluated pays no bonus."""
        s_uneval = score_candidate(candidate_angle=10.0, angle_range=self._RANGE,
                                   is_unevaluated=True)
        s_eval   = score_candidate(candidate_angle=10.0, angle_range=self._RANGE,
                                   is_unevaluated=False)
        assert s_uneval < s_eval

    def test_exploration_bonus_difference_is_exact(self):
        """
        The only difference between evaluated and unevaluated is the bonus:
        Δscore = exploration_bonus = 0.05.
        """
        s_uneval = score_candidate(candidate_angle=10.0, angle_range=self._RANGE,
                                   is_unevaluated=True)
        s_eval   = score_candidate(candidate_angle=10.0, angle_range=self._RANGE,
                                   is_unevaluated=False)
        assert (s_eval - s_uneval) == pytest.approx(_W.exploration_bonus, rel=1e-9)

    def test_memory_penalty_increases_score(self):
        """Non-zero memory_penalty must raise the score proportionally."""
        s0 = score_candidate(candidate_angle=10.0, angle_range=self._RANGE, memory_penalty=0.0)
        s1 = score_candidate(candidate_angle=10.0, angle_range=self._RANGE, memory_penalty=1.0)
        assert s1 > s0

    def test_memory_penalty_difference_equals_memory_weight(self):
        """
        Δscore from memory alone (0.0→1.0) = memory_weight × 1.0 = 0.10.
        """
        s0 = score_candidate(candidate_angle=10.0, angle_range=self._RANGE, memory_penalty=0.0)
        s1 = score_candidate(candidate_angle=10.0, angle_range=self._RANGE, memory_penalty=1.0)
        assert (s1 - s0) == pytest.approx(_W.memory_weight, rel=1e-9)

    def test_no_lit_angle_contributes_zero_literature_component(self):
        """
        lit_angle=None → lit_comp = 0.0 regardless of candidate position.
        Confirm by computing score with lit_angle=None and lit_angle equal to
        candidate (which also gives lit_comp=0):  scores should be identical.
        """
        s_none = score_candidate(candidate_angle=10.0, angle_range=self._RANGE,
                                 lit_angle=None)
        s_zero = score_candidate(candidate_angle=10.0, angle_range=self._RANGE,
                                 lit_angle=10.0)   # distance = 0 → component = 0
        assert s_none == pytest.approx(s_zero, rel=1e-9)

    def test_all_neutral_inputs_known_value(self):
        """
        All reference angles None, t2=0.5, mem=0, unevaluated=True:
          score = 0.35·0.5 + 0.15·0.5 + 0.25·0.5 + 0.15·0 + 0.10·0 − 0.05
                = 0.175 + 0.075 + 0.125 + 0 + 0 − 0.05
                = 0.325
        """
        s = score_candidate(candidate_angle=10.0, angle_range=self._RANGE)
        assert s == pytest.approx(0.325, rel=1e-9)

    def test_zero_angle_range_does_not_raise(self):
        """angle_range=0 should not raise ZeroDivisionError."""
        s = score_candidate(candidate_angle=10.0, angle_range=0.0,
                            bo_angle=10.0, t1_angle=10.0, lit_angle=10.0)
        assert math.isfinite(s)

    def test_deterministic(self):
        """Calling with the same arguments always returns the same value."""
        kwargs = dict(
            candidate_angle=8.0, angle_range=self._RANGE,
            bo_angle=18.0, t1_angle=10.0, t2_component=0.3,
            lit_angle=6.0, memory_penalty=0.2, is_unevaluated=True,
        )
        assert score_candidate(**kwargs) == score_candidate(**kwargs)

    def test_full_known_value(self):
        """
        Fully specified case (unevaluated=True):
          candidate=10, bo=18, t1=10, t2=0.5, lit=6, mem=0.0, range=16

          bo_comp  = |10−18| / 16 = 8/16 = 0.5
          t1_comp  = |10−10| / 16 = 0/16 = 0.0
          t2       = 0.5
          lit_comp = |10−6|  / 16 = 4/16 = 0.25
          mem      = 0.0

          score = 0.35·0.5 + 0.15·0 + 0.25·0.5 + 0.15·0.25 + 0.10·0 − 0.05
                = 0.175 + 0 + 0.125 + 0.0375 + 0 − 0.05
                = 0.2875
        """
        s = score_candidate(
            candidate_angle=10.0, angle_range=self._RANGE,
            bo_angle=18.0, t1_angle=10.0, t2_component=0.5,
            lit_angle=6.0, memory_penalty=0.0, is_unevaluated=True,
        )
        assert s == pytest.approx(0.2875, rel=1e-9)


# ===========================================================================
# rank_candidates
# ===========================================================================

class TestRankCandidates:
    """
    Numerical setup shared across tests:

        candidates  = [6.0, 10.0, 14.0, 18.0]
        angle_range = 12.0  (18 − 6)

    T2 components (pre-normalised, increasing with deadrise — OpenPlaning trend):
        6°  → 0.00   (lowest resistance)
        10° → 0.33
        14° → 0.67
        18° → 1.00   (highest resistance)
    """

    _CANDS   = [6.0, 10.0, 14.0, 18.0]
    _RANGE   = 12.0   # 18 − 6
    _T2_MAP  = {6.0: 0.00, 10.0: 0.33, 14.0: 0.67, 18.0: 1.00}

    def test_returns_list_of_tuples(self):
        result = rank_candidates(self._CANDS, angle_range=self._RANGE)
        assert isinstance(result, list)
        for item in result:
            assert isinstance(item, tuple)
            assert len(item) == 2

    def test_length_equals_candidate_count(self):
        result = rank_candidates(self._CANDS, angle_range=self._RANGE)
        assert len(result) == len(self._CANDS)

    def test_sorted_ascending_by_score(self):
        result = rank_candidates(self._CANDS, angle_range=self._RANGE,
                                 bo_angle=18.0, t2_components=self._T2_MAP)
        scores = [sc for _, sc in result]
        assert scores == sorted(scores)

    def test_empty_candidates_returns_empty(self):
        assert rank_candidates([], angle_range=self._RANGE) == []

    def test_single_candidate_returns_one_pair(self):
        result = rank_candidates([10.0], angle_range=self._RANGE)
        assert len(result) == 1
        assert result[0][0] == 10.0

    def test_t3_overridden_by_t2_and_literature(self):
        """
        T3 suggests 18°.  T2 increasing → penalises 18°.
        T1=10°, literature=6°.  With default weights, 18° must NOT be ranked first.

        Manual check (range=12):
          bo=18 → bo_comp(18)=0.0, bo_comp(6)=1.0, bo_comp(10)=0.667
          t1=10 → t1_comp(18)=0.667, t1_comp(10)=0.0
          lit=6 → lit_comp(18)=1.0, lit_comp(6)=0.0

          score(18) = 0.35·0  + 0.15·0.667 + 0.25·1.00 + 0.15·1.0 − 0.05
                    = 0 + 0.100 + 0.250 + 0.150 − 0.05 = 0.450

          score(10) = 0.35·0.667 + 0.15·0   + 0.25·0.33 + 0.15·0.333 − 0.05
                    = 0.233 + 0 + 0.083 + 0.050 − 0.05 = 0.316

          10° wins; 18° is last.
        """
        result = rank_candidates(
            self._CANDS, angle_range=self._RANGE,
            bo_angle=18.0, t1_angle=10.0,
            t2_components=self._T2_MAP,
            lit_angle=6.0,
        )
        best_angle = result[0][0]
        worst_angle = result[-1][0]
        assert best_angle != 18.0,  "18° should NOT be ranked first when T2/lit oppose T3"
        assert worst_angle == 18.0, "18° should be ranked last (highest score)"

    def test_t3_followed_when_t2_and_literature_agree(self):
        """
        T3=6, T1=6, literature=6, T2 lowest at 6° → 6° clearly wins.

        score(6) = 0.35·0 + 0.15·0 + 0.25·0 + 0.15·0 − 0.05 = −0.05
        All others > −0.05.
        """
        result = rank_candidates(
            self._CANDS, angle_range=self._RANGE,
            bo_angle=6.0, t1_angle=6.0,
            t2_components=self._T2_MAP,
            lit_angle=6.0,
        )
        assert result[0][0] == 6.0

    def test_exploration_bonus_favours_unevaluated_candidate(self):
        """
        Two candidates: 8° and 12°.  All other components are equal
        (no bo/t1/lit angles → neutral; same t2 component = 0.5; no memory).
        8° is unevaluated; 12° is already evaluated.

        score(8°,  unevaluated=True)  = neutral − exploration_bonus
        score(12°, unevaluated=False) = neutral   (no bonus subtracted)

        So 8° should rank first.
        """
        cands = [8.0, 12.0]
        result = rank_candidates(
            cands, angle_range=16.0,
            unevaluated_set={8.0},     # only 8° is unevaluated
        )
        assert result[0][0] == 8.0

    def test_exploration_bonus_difference_is_exact(self):
        """
        With identical scoring inputs, score difference between evaluated and
        unevaluated candidate equals exactly exploration_bonus (0.05).
        """
        cands = [8.0, 12.0]
        # Make all angle-distance components equal by setting bo=t1=lit to midpoint
        mid = 10.0
        result = rank_candidates(
            cands, angle_range=4.0,    # 12-8 = 4, both are equidistant from mid=10
            bo_angle=mid, t1_angle=mid, lit_angle=mid,
            t2_components={8.0: 0.5, 12.0: 0.5},
            unevaluated_set={8.0},
        )
        _, s_uneval = next(pair for pair in result if pair[0] == 8.0)
        _, s_eval   = next(pair for pair in result if pair[0] == 12.0)
        assert (s_eval - s_uneval) == pytest.approx(_W.exploration_bonus, rel=1e-9)

    def test_memory_penalty_pushes_candidate_down(self):
        """
        With all other scoring signals neutral and equal, 6° and 14° are tied
        (both score 0.325 with default weights and t2=0.5).  Adding
        memory_penalty=1.0 to 6° adds memory_weight × 1.0 = 0.10 to its score,
        making 14° rank first.

        Without memory  → score(6°) = score(14°) = 0.325  → 6° wins by list order
        With memory=1.0 → score(6°) = 0.425, score(14°) = 0.325 → 14° wins
        """
        cands = [6.0, 14.0]

        # No directional signals: all reference angles are None,
        # t2 component is 0.5 for both → identical base scores.
        result_no_mem = rank_candidates(
            cands, angle_range=self._RANGE,
            t2_components={6.0: 0.5, 14.0: 0.5},
        )
        # Scores are equal; stable sort preserves list order → 6.0 first.
        assert result_no_mem[0][0] == 6.0

        # Add memory_penalty=1.0 to 6°: score(6°) += memory_weight × 1.0 = 0.10
        result_mem = rank_candidates(
            cands, angle_range=self._RANGE,
            t2_components={6.0: 0.5, 14.0: 0.5},
            memory_penalties={6.0: 1.0},
        )
        assert result_mem[0][0] == 14.0

    def test_known_scores_t3_overridden(self):
        """
        Exact score check for the T3-override scenario (see docstring above).

        score(18°) = 0.450, score(10°) = 0.316  (both unevaluated).
        """
        result = rank_candidates(
            self._CANDS, angle_range=self._RANGE,
            bo_angle=18.0, t1_angle=10.0,
            t2_components=self._T2_MAP,
            lit_angle=6.0,
        )
        score_map = {angle: sc for angle, sc in result}
        assert score_map[18.0] == pytest.approx(0.450, abs=1e-3)
        assert score_map[10.0] == pytest.approx(0.316, abs=1e-3)

    def test_known_scores_t3_followed(self):
        """
        When T3=6, T1=6, lit=6, t2 lowest at 6°:
        score(6°) = 0.35·0 + 0.15·0 + 0.25·0 + 0.15·0 − 0.05 = −0.05.
        """
        result = rank_candidates(
            self._CANDS, angle_range=self._RANGE,
            bo_angle=6.0, t1_angle=6.0,
            t2_components=self._T2_MAP,
            lit_angle=6.0,
        )
        score_map = {angle: sc for angle, sc in result}
        assert score_map[6.0] == pytest.approx(-0.05, rel=1e-9)

    def test_output_angles_match_input_candidates(self):
        """Every input candidate must appear exactly once in the output."""
        result = rank_candidates(self._CANDS, angle_range=self._RANGE)
        output_angles = sorted(angle for angle, _ in result)
        assert output_angles == sorted(self._CANDS)

    def test_missing_t2_entry_defaults_to_neutral(self):
        """
        A candidate absent from t2_components dict gets t2_component=0.5.
        Score of 10° with t2_components={} should equal score with t2=0.5.
        """
        result_default = rank_candidates(
            [10.0], angle_range=self._RANGE, t2_components={}
        )
        result_explicit = rank_candidates(
            [10.0], angle_range=self._RANGE, t2_components={10.0: 0.5}
        )
        assert result_default[0][1] == pytest.approx(result_explicit[0][1], rel=1e-9)
