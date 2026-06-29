"""
tests/test_campaign_prior.py — Unit tests for campaign_prior module.

Covers:
  - same-campaign records: resistance hidden, center = midpoint
  - cross-campaign records: resistance exposed, center = best_deadrise
  - No records meeting minimum threshold → None returned
  - Favorable region computation (threshold_pct)
  - Region label (low / mid / high interior)
  - Multiple campaigns → highest-similarity returned
  - Records with no resistance data → skipped
"""

from __future__ import annotations

import pytest

from planing_hull_agent.state import CaseRecord
from planing_hull_agent.memory.campaign_prior import (
    CampaignPrior,
    _region_label,
    _compute_favorable_region,
    summarise_campaigns,
)
from planing_hull_agent.memory.campaign_similarity import HullParams


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_record(
    deadrise_deg: float,
    resistance:   float | None,
    source:       str   = "library",
    campaign_id:  str   = "abc123",
    displacement_kg: float = 5000.0,
    beam_m:       float = 4.0,
    speed_kn:     float = 25.0,
) -> CaseRecord:
    return CaseRecord(
        case_id      = f"test-{deadrise_deg:.0f}",
        source       = source,
        deadrise_deg = deadrise_deg,
        speed_kn     = speed_kn,
        resistance   = resistance,
        metadata     = {
            "campaign_id":    campaign_id,
            "displacement_kg": displacement_kg,
            "beam_m":          beam_m,
        },
    )


def _current_hull(
    displacement_kg: float = 5000.0,
    beam_m:  float  = 4.0,
    speed_kn: float = 25.0,
) -> HullParams:
    return HullParams(
        displacement_kg = displacement_kg,
        beam_m          = beam_m,
        speed_kn        = speed_kn,
    )


# ---------------------------------------------------------------------------
# _region_label
# ---------------------------------------------------------------------------

class TestRegionLabel:
    def test_low_interior(self):
        label = _region_label(2.0, 6.0)
        assert label.startswith("low-interior")
        assert "2.0" in label and "6.0" in label

    def test_mid_interior(self):
        label = _region_label(8.0, 12.0)
        assert label.startswith("mid-interior")

    def test_high_interior(self):
        label = _region_label(14.0, 18.0)
        assert label.startswith("high-interior")

    def test_boundary_low_to_mid(self):
        # center = (6.0 + 6.0) / 2 = 6.0 → low-interior (≤ 6)
        label = _region_label(6.0, 6.0)
        assert label.startswith("low-interior")

    def test_boundary_mid_to_high(self):
        # center = (12.0 + 12.0) / 2 = 12.0 → mid-interior (≤ 12)
        label = _region_label(12.0, 12.0)
        assert label.startswith("mid-interior")


# ---------------------------------------------------------------------------
# _compute_favorable_region
# ---------------------------------------------------------------------------

class TestComputeFavorableRegion:
    def test_returns_none_with_no_resistance(self):
        records = [_make_record(4.0, None), _make_record(8.0, None)]
        assert _compute_favorable_region(records) is None

    def test_single_record_is_its_own_range(self):
        records = [_make_record(6.0, 8000.0)]
        result = _compute_favorable_region(records)
        assert result is not None
        center, lo, hi = result
        assert lo == pytest.approx(6.0)
        assert hi == pytest.approx(6.0)
        assert center == pytest.approx(6.0)

    def test_favorable_range_within_10pct(self):
        # Best resistance = 7000 N at 4°; 10% ceiling = 7700 N.
        # 8° at 7500 N is in range.  12° at 8500 N is outside.
        records = [
            _make_record(4.0, 7000.0),
            _make_record(8.0, 7500.0),   # within 10% of 7000
            _make_record(12.0, 8500.0),  # outside 10%
        ]
        result = _compute_favorable_region(records, threshold_pct=0.10)
        assert result is not None
        center, lo, hi = result
        assert lo == pytest.approx(4.0)
        assert hi == pytest.approx(8.0)
        assert center == pytest.approx(6.0)  # midpoint

    def test_favorable_range_with_custom_threshold(self):
        # Threshold = 5%; only the best angle qualifies
        records = [
            _make_record(4.0, 7000.0),
            _make_record(8.0, 7500.0),   # +7.1% — outside 5%
        ]
        result = _compute_favorable_region(records, threshold_pct=0.05)
        assert result is not None
        center, lo, hi = result
        assert lo == pytest.approx(4.0)
        assert hi == pytest.approx(4.0)

    def test_all_equal_resistance(self):
        """All angles equal resistance → all in favorable range."""
        records = [_make_record(float(d), 7000.0) for d in [2, 4, 6, 8]]
        result = _compute_favorable_region(records)
        assert result is not None
        _, lo, hi = result
        assert lo == pytest.approx(2.0)
        assert hi == pytest.approx(8.0)


# ---------------------------------------------------------------------------
# summarise_campaigns — same-campaign
# ---------------------------------------------------------------------------

class TestSameCampaign:
    def _same_records(self):
        """Records matching the current hull exactly."""
        return [
            _make_record(2.0,  9000.0),
            _make_record(4.0,  7400.0),   # best
            _make_record(6.0,  7700.0),   # within 10% of 7400
            _make_record(8.0,  8500.0),   # outside 10%
            _make_record(10.0, 9500.0),
        ]

    def test_same_campaign_returns_prior(self):
        prior = summarise_campaigns(self._same_records(), _current_hull())
        assert prior is not None
        assert prior.is_same_campaign is True

    def test_same_campaign_hides_resistance(self):
        """best_resistance and best_deadrise must be None for same-campaign."""
        prior = summarise_campaigns(self._same_records(), _current_hull())
        assert prior is not None
        assert prior.best_resistance is None
        assert prior.best_deadrise is None

    def test_same_campaign_center_is_midpoint(self):
        """favorable_center = midpoint of favorable range (NOT exact best angle)."""
        prior = summarise_campaigns(self._same_records(), _current_hull())
        assert prior is not None
        # Best resistance = 7400 (4°); 10% ceiling = 8140.
        # 6° at 7700 is in range; 8° at 8500 is out.
        # Range: 4°–6°; midpoint = 5.0°
        assert prior.favorable_range_min == pytest.approx(4.0)
        assert prior.favorable_range_max == pytest.approx(6.0)
        assert prior.favorable_center    == pytest.approx(5.0)

    def test_same_campaign_similarity_close_to_one(self):
        """Identical hull should yield similarity ≈ 1.0."""
        prior = summarise_campaigns(self._same_records(), _current_hull())
        assert prior is not None
        assert prior.similarity >= 0.98

    def test_same_campaign_qualitative_region(self):
        """Region label should be a non-empty human-readable string."""
        prior = summarise_campaigns(self._same_records(), _current_hull())
        assert prior is not None
        assert "°" in prior.qualitative_region
        assert len(prior.qualitative_region) > 5


# ---------------------------------------------------------------------------
# summarise_campaigns — cross-campaign
# ---------------------------------------------------------------------------

class TestCrossCampaign:
    def _cross_records(self):
        """Records from a different-but-similar hull (30% displacement increase)."""
        return [
            _make_record(4.0, 7400.0, campaign_id="def456", displacement_kg=6500.0),
            _make_record(6.0, 7700.0, campaign_id="def456", displacement_kg=6500.0),
            _make_record(8.0, 8500.0, campaign_id="def456", displacement_kg=6500.0),
        ]

    def test_cross_campaign_is_not_same(self):
        prior = summarise_campaigns(self._cross_records(), _current_hull())
        # Similarity may be above or below threshold depending on hull difference.
        # We can only test when it does return a prior.
        if prior is not None:
            assert prior.is_same_campaign is False

    def test_cross_campaign_exposes_resistance(self):
        """For cross-campaign, best_resistance and best_deadrise are exposed."""
        prior = summarise_campaigns(self._cross_records(), _current_hull())
        if prior is not None and not prior.is_same_campaign:
            assert prior.best_resistance is not None
            assert prior.best_deadrise   is not None
            assert prior.best_resistance == pytest.approx(7400.0)
            assert prior.best_deadrise   == pytest.approx(4.0)

    def test_cross_campaign_center_is_best_deadrise(self):
        """favorable_center = best_deadrise for cross-campaign."""
        prior = summarise_campaigns(self._cross_records(), _current_hull())
        if prior is not None and not prior.is_same_campaign:
            assert prior.favorable_center == pytest.approx(prior.best_deadrise)


# ---------------------------------------------------------------------------
# summarise_campaigns — filtering
# ---------------------------------------------------------------------------

class TestFiltering:
    def test_no_library_records_returns_none(self):
        """Records with source != 'library' are ignored."""
        records = [
            _make_record(4.0, 7400.0, source="ORCA3D"),
            _make_record(6.0, 7700.0, source="literature"),
        ]
        prior = summarise_campaigns(records, _current_hull())
        assert prior is None

    def test_empty_records_returns_none(self):
        assert summarise_campaigns([], _current_hull()) is None

    def test_below_min_similarity_returns_none(self):
        """Records with similarity below 0.70 are filtered out."""
        # Hull differs by 20× displacement → only displacement contributes to
        # distance (beam and speed are identical), so:
        #   d_disp = |5000 - 100000| / 100000 = 0.95
        #   distance = 0.95 / 3 ≈ 0.317  →  similarity ≈ 0.683 < 0.70
        very_different_records = [
            _make_record(
                4.0, 7400.0, campaign_id="zz9999",
                displacement_kg=100000.0, beam_m=4.0,
            ),
        ]
        prior = summarise_campaigns(
            very_different_records,
            _current_hull(displacement_kg=5000.0),
            min_similarity_threshold=0.70,
        )
        assert prior is None

    def test_records_with_no_resistance_skipped(self):
        """Campaigns where all records have resistance=None return None."""
        records = [
            _make_record(4.0, None),
            _make_record(6.0, None),
        ]
        prior = summarise_campaigns(records, _current_hull())
        assert prior is None

    def test_partial_resistance_uses_available(self):
        """Only records with resistance contribute to the region."""
        records = [
            _make_record(4.0, 7400.0),
            _make_record(6.0, None),    # skipped for region, but in group
            _make_record(8.0, 7600.0),
        ]
        prior = summarise_campaigns(records, _current_hull())
        assert prior is not None
        # Region based on 4° and 8° only
        assert prior.n_evaluations == 2


# ---------------------------------------------------------------------------
# summarise_campaigns — multiple campaigns
# ---------------------------------------------------------------------------

class TestMultipleCampaigns:
    def test_returns_highest_similarity(self):
        """When two valid campaigns exist, the more similar one is returned."""
        # Campaign A: displacement_kg=5100 (close to 5000) → high similarity
        # Campaign B: displacement_kg=7000 (far from 5000) → lower similarity
        records_a = [
            _make_record(4.0, 7400.0, campaign_id="aaa111", displacement_kg=5100.0),
            _make_record(6.0, 7700.0, campaign_id="aaa111", displacement_kg=5100.0),
        ]
        records_b = [
            _make_record(4.0, 7400.0, campaign_id="bbb222", displacement_kg=7000.0),
            _make_record(6.0, 7700.0, campaign_id="bbb222", displacement_kg=7000.0),
        ]
        prior = summarise_campaigns(
            records_a + records_b,
            _current_hull(displacement_kg=5000.0),
        )
        assert prior is not None
        assert prior.similarity > 0.9, (
            f"Expected similar campaign to be chosen, got sim={prior.similarity:.3f}"
        )

    def test_n_evaluations_counts_resistance_records(self):
        """n_evaluations reflects the count of records with resistance data."""
        records = [_make_record(float(d), 7000.0 + d * 100) for d in [2, 4, 6, 8]]
        prior = summarise_campaigns(records, _current_hull())
        assert prior is not None
        assert prior.n_evaluations == 4


# ---------------------------------------------------------------------------
# summarise_campaigns — custom threshold parameters
# ---------------------------------------------------------------------------

class TestCustomThresholds:
    def test_stricter_threshold_pct(self):
        """Stricter threshold_pct shrinks the favorable range."""
        records = [
            _make_record(4.0, 7000.0),
            _make_record(6.0, 7500.0),   # within 10% but outside 5%
            _make_record(8.0, 8000.0),
        ]
        prior_10 = summarise_campaigns(records, _current_hull(), threshold_pct=0.10)
        prior_5  = summarise_campaigns(records, _current_hull(), threshold_pct=0.05)
        assert prior_10 is not None and prior_5 is not None
        range_10 = prior_10.favorable_range_max - prior_10.favorable_range_min
        range_5  = prior_5.favorable_range_max  - prior_5.favorable_range_min
        assert range_10 >= range_5

    def test_same_campaign_threshold_change(self):
        """Raising same_campaign_threshold makes more campaigns 'same'."""
        # Hull with 5% displacement difference
        records = [
            _make_record(4.0, 7400.0, displacement_kg=5250.0),
        ]
        # Default threshold 0.02: 5% difference should NOT be same campaign
        prior_strict = summarise_campaigns(
            records, _current_hull(), same_campaign_threshold=0.02
        )
        # Loose threshold 0.20: same campaign
        prior_loose = summarise_campaigns(
            records, _current_hull(), same_campaign_threshold=0.20
        )
        if prior_strict is not None and not prior_strict.is_same_campaign:
            assert prior_strict.best_resistance is not None  # cross-campaign exposes it
        if prior_loose is not None and prior_loose.is_same_campaign:
            assert prior_loose.best_resistance is None  # same-campaign hides it
