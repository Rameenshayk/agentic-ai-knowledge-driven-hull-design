"""
tests/test_campaign_similarity.py — Unit tests for campaign_similarity module.

Covers:
  - Identical hulls → distance = 0.0, similarity = 1.0
  - Normalized relative distance formula (symmetric, bounded)
  - Required vs optional dimension handling
  - Custom weights
  - Similarity = max(0, 1 - distance)
"""

from __future__ import annotations

import pytest

from planing_hull_agent.memory.campaign_similarity import (
    HullParams,
    campaign_distance,
    campaign_similarity,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def base_hull() -> HullParams:
    return HullParams(
        displacement_kg = 5000.0,
        beam_m          = 4.0,
        speed_kn        = 25.0,
    )


@pytest.fixture
def full_hull() -> HullParams:
    return HullParams(
        displacement_kg = 5000.0,
        beam_m          = 4.0,
        speed_kn        = 25.0,
        lcg_m           = 3.2,
        vcg_m           = 0.8,
        loa_m           = 10.0,
    )


# ---------------------------------------------------------------------------
# Identical hulls → distance = 0
# ---------------------------------------------------------------------------

class TestIdenticalHulls:
    def test_identical_required_only(self, base_hull):
        """Identical required params → distance = 0.0."""
        assert campaign_distance(base_hull, base_hull) == pytest.approx(0.0)

    def test_identical_full(self, full_hull):
        """Identical all params → distance = 0.0."""
        assert campaign_distance(full_hull, full_hull) == pytest.approx(0.0)

    def test_identical_similarity_is_one(self, base_hull):
        """Identical hulls → similarity = 1.0."""
        assert campaign_similarity(0.0) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Normalized relative distance formula
# ---------------------------------------------------------------------------

class TestNormalizedDistance:
    def test_single_dimension_10pct_difference(self):
        """10% displacement difference with equal weights → d ≈ 0.1/3."""
        a = HullParams(displacement_kg=1000.0, beam_m=3.0, speed_kn=20.0)
        b = HullParams(displacement_kg=1100.0, beam_m=3.0, speed_kn=20.0)
        # Only displacement differs: |1000 - 1100| / max(1100) ≈ 0.0909
        # 3 equal-weight dimensions: weighted mean = 0.0909 / 3 ≈ 0.0303
        d = campaign_distance(a, b)
        expected = 100.0 / 1100.0 / 3
        assert d == pytest.approx(expected, rel=1e-5)

    def test_normalized_not_raw_value(self):
        """Distance must not be dominated by large raw values (kg vs m)."""
        # 500 kg difference on 5000 kg hull = 10% → same normalized impact as
        # 0.4 m difference on 4.0 m beam = 10%
        a = HullParams(displacement_kg=5000.0, beam_m=4.0, speed_kn=20.0)
        b = HullParams(displacement_kg=5500.0, beam_m=4.0, speed_kn=20.0)
        c = HullParams(displacement_kg=5000.0, beam_m=4.4, speed_kn=20.0)
        d_disp = campaign_distance(a, b)
        d_beam = campaign_distance(a, c)
        # Both are ~10% differences; normalized they should be equal
        assert d_disp == pytest.approx(d_beam, rel=1e-5)

    def test_distance_bounded_at_one(self):
        """Very different hulls produce distance ≤ 1.0."""
        a = HullParams(displacement_kg=100.0,   beam_m=1.0, speed_kn=5.0)
        b = HullParams(displacement_kg=100000.0, beam_m=20.0, speed_kn=50.0)
        d = campaign_distance(a, b)
        assert d <= 1.0

    def test_distance_non_negative(self):
        """Distance is always ≥ 0.0."""
        a = HullParams(displacement_kg=3000.0, beam_m=3.5, speed_kn=22.0)
        b = HullParams(displacement_kg=7000.0, beam_m=5.0, speed_kn=30.0)
        assert campaign_distance(a, b) >= 0.0


# ---------------------------------------------------------------------------
# Symmetry
# ---------------------------------------------------------------------------

class TestSymmetry:
    def test_distance_is_symmetric(self):
        """distance(A, B) == distance(B, A)."""
        a = HullParams(displacement_kg=5000.0, beam_m=4.0, speed_kn=25.0)
        b = HullParams(displacement_kg=6500.0, beam_m=3.5, speed_kn=28.0)
        assert campaign_distance(a, b) == pytest.approx(campaign_distance(b, a))

    def test_symmetry_with_optional_dims(self):
        """Symmetry holds when optional dimensions are present."""
        a = HullParams(
            displacement_kg=5000.0, beam_m=4.0, speed_kn=25.0,
            lcg_m=3.2, vcg_m=0.8, loa_m=10.0,
        )
        b = HullParams(
            displacement_kg=5500.0, beam_m=4.2, speed_kn=26.0,
            lcg_m=3.4, vcg_m=0.9, loa_m=10.5,
        )
        assert campaign_distance(a, b) == pytest.approx(campaign_distance(b, a))


# ---------------------------------------------------------------------------
# Optional dimensions
# ---------------------------------------------------------------------------

class TestOptionalDimensions:
    def test_optional_dims_only_when_both_present(self):
        """Optional dims are excluded when only one hull has them."""
        a_with  = HullParams(displacement_kg=5000.0, beam_m=4.0, speed_kn=25.0, lcg_m=3.2)
        a_none  = HullParams(displacement_kg=5000.0, beam_m=4.0, speed_kn=25.0)
        b       = HullParams(displacement_kg=5000.0, beam_m=4.0, speed_kn=25.0)
        # b has no lcg_m, so even though a_with does, lcg is excluded
        d_with = campaign_distance(a_with, b)
        d_none = campaign_distance(a_none, b)
        assert d_with == pytest.approx(d_none), (
            "Optional dim should be excluded when library hull lacks it"
        )

    def test_optional_dims_included_when_both_present(self):
        """Optional dims increase distance when both hulls have them and they differ."""
        a = HullParams(
            displacement_kg=5000.0, beam_m=4.0, speed_kn=25.0,
            lcg_m=3.2, vcg_m=0.8, loa_m=10.0,
        )
        b = HullParams(
            displacement_kg=5000.0, beam_m=4.0, speed_kn=25.0,
            lcg_m=6.4,   # 2× — large relative difference
            vcg_m=1.6,   # 2×
            loa_m=20.0,  # 2×
        )
        b_no_opt = HullParams(displacement_kg=5000.0, beam_m=4.0, speed_kn=25.0)
        d_full   = campaign_distance(a, b)
        d_no_opt = campaign_distance(a, b_no_opt)
        assert d_full > d_no_opt, "Including differing optional dims should increase distance"

    def test_identical_optional_dims_dont_increase_distance(self):
        """Identical optional dims contribute 0 to the distance."""
        a = HullParams(
            displacement_kg=5000.0, beam_m=4.0, speed_kn=25.0,
            lcg_m=3.2, vcg_m=0.8, loa_m=10.0,
        )
        b = HullParams(
            displacement_kg=5000.0, beam_m=4.0, speed_kn=25.0,
            lcg_m=3.2, vcg_m=0.8, loa_m=10.0,
        )
        assert campaign_distance(a, b) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Custom weights
# ---------------------------------------------------------------------------

class TestCustomWeights:
    def test_custom_weight_speed_2x(self):
        """Doubling speed weight gives speed 2× influence over beam."""
        base  = HullParams(displacement_kg=5000.0, beam_m=4.0, speed_kn=25.0)
        other = HullParams(displacement_kg=5000.0, beam_m=4.8, speed_kn=30.0)
        # Both beam and speed differ by 20% relative to other (max denominator).
        # With 2× speed weight, speed should dominate more → higher distance
        # than equal-weight scenario per-dimension, but weighted average shifts.
        d_equal  = campaign_distance(base, other)
        d_speed2 = campaign_distance(base, other, weights={"speed_kn": 2.0})
        assert d_speed2 != d_equal, "Custom speed weight should change distance"

    def test_weight_zero_excludes_dimension(self):
        """Weight = 0 for a dimension effectively excludes it."""
        a = HullParams(displacement_kg=5000.0, beam_m=4.0, speed_kn=25.0)
        b = HullParams(displacement_kg=5000.0, beam_m=4.0, speed_kn=50.0)  # 2× speed
        # Zero out speed weight: distance should reflect beam only, which is 0
        d_no_speed = campaign_distance(a, b, weights={"speed_kn": 0.0})
        # Displacement and beam identical → d ≈ 0 (speed excluded)
        assert d_no_speed == pytest.approx(0.0)

    def test_custom_weights_preserved_result(self):
        """Hand-compute a custom-weight case."""
        a = HullParams(displacement_kg=5000.0, beam_m=4.0, speed_kn=25.0)
        b = HullParams(displacement_kg=5500.0, beam_m=4.0, speed_kn=25.0)
        # displacement: |5000-5500|/5500 = 500/5500 ≈ 0.09091
        # beam: 0, speed: 0
        # With weights {"displacement_kg": 3.0, "beam_m": 1.0, "speed_kn": 1.0}:
        #   total_weight = 5.0
        #   weighted_sum = 3.0 * 0.09091 + 1.0 * 0 + 1.0 * 0 = 0.27273
        #   mean = 0.27273 / 5.0 = 0.054545
        custom_weights = {"displacement_kg": 3.0, "beam_m": 1.0, "speed_kn": 1.0}
        d = campaign_distance(a, b, weights=custom_weights)
        expected = (3.0 * (500.0 / 5500.0)) / 5.0
        assert d == pytest.approx(expected, rel=1e-5)


# ---------------------------------------------------------------------------
# campaign_similarity
# ---------------------------------------------------------------------------

class TestCampaignSimilarity:
    def test_zero_distance_gives_one(self):
        assert campaign_similarity(0.0) == pytest.approx(1.0)

    def test_distance_half_gives_half(self):
        assert campaign_similarity(0.5) == pytest.approx(0.5)

    def test_distance_one_gives_zero(self):
        assert campaign_similarity(1.0) == pytest.approx(0.0)

    def test_distance_exceeds_one_clamped(self):
        """Similarity is clamped to 0 when distance > 1."""
        assert campaign_similarity(1.5) == pytest.approx(0.0)

    def test_similarity_decreases_with_distance(self):
        """Higher distance → lower similarity."""
        sims = [campaign_similarity(d) for d in [0.0, 0.1, 0.3, 0.5, 1.0]]
        assert all(sims[i] >= sims[i + 1] for i in range(len(sims) - 1))


# ---------------------------------------------------------------------------
# Typical threshold checks
# ---------------------------------------------------------------------------

class TestThresholds:
    def test_same_campaign_threshold(self):
        """Hulls differing by ≤ 2% per dimension are 'same campaign'."""
        a = HullParams(displacement_kg=5000.0, beam_m=4.0, speed_kn=25.0)
        # 1% difference in each required dimension
        b = HullParams(
            displacement_kg=5050.0,   # +1%
            beam_m          = 4.04,   # +1%
            speed_kn        = 25.25,  # +1%
        )
        d = campaign_distance(a, b)
        assert d < 0.02, f"Expected d < 0.02 for 1% diffs, got {d:.4f}"

    def test_min_similarity_threshold(self):
        """Hulls within ~30% per dimension still meet the 0.70 threshold."""
        a = HullParams(displacement_kg=5000.0, beam_m=4.0, speed_kn=25.0)
        # ~15% differences across required dims
        b = HullParams(
            displacement_kg=5750.0,  # +15%
            beam_m          = 4.6,   # +15%
            speed_kn        = 28.75, # +15%
        )
        sim = campaign_similarity(campaign_distance(a, b))
        assert sim >= 0.70, f"Expected sim ≥ 0.70 for ~15% diffs, got {sim:.4f}"
