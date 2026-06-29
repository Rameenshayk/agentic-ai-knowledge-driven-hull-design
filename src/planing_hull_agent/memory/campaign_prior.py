"""
memory/campaign_prior.py — Campaign-level prior summarisation.

Groups case library records by campaign (same campaign_id or close hull
parameters), computes similarity to the current hull, and returns a
qualitative CampaignPrior summarising the historically favourable deadrise
region.

Information-barrier rules
--------------------------
same-campaign records (is_same_campaign=True)
    Exact resistance values are hidden.  The prior exposes only the
    qualitative deadrise region (e.g. "low-interior (2°–6°)") so the
    optimisation loop is not reduced to a plain answer lookup.

cross-campaign records (is_same_campaign=False)
    Resistance values are allowed as historical evidence, because they
    describe a genuinely different hull.  The T1 prior is labelled with
    its similarity score so the LLM can calibrate confidence.

Favourable region definition
-----------------------------
An angle is in the favourable region if its resistance is within
``threshold_pct`` (default 10 %) of the campaign-best resistance:

    R_threshold = R_best × (1 + threshold_pct)

    favourable_range_min = min angle satisfying the threshold
    favourable_range_max = max angle satisfying the threshold
    favorable_center     = midpoint of [min, max]  (same-campaign)
                         = angle of lowest resistance  (cross-campaign)

The same-campaign midpoint prevents the exact optimum from leaking via
the scoring anchor.  The cross-campaign exact angle is legitimate prior
knowledge.
"""

from __future__ import annotations

from dataclasses import dataclass

from planing_hull_agent.state import CaseRecord
from planing_hull_agent.memory.campaign_similarity import (
    HullParams,
    campaign_distance,
    campaign_similarity,
)


# ---------------------------------------------------------------------------
# CampaignPrior
# ---------------------------------------------------------------------------

@dataclass
class CampaignPrior:
    """
    Qualitative summary of the historically favourable deadrise region
    from one past campaign.

    Attributes
    ----------
    favorable_center : float
        Scoring anchor for the T1 component.
        Midpoint of the favourable range for same-campaign records;
        angle of best resistance for cross-campaign records.
    favorable_range_min : float
        Lower bound of the favourable deadrise region.
    favorable_range_max : float
        Upper bound of the favourable deadrise region.
    similarity : float
        Campaign similarity score in (0, 1].
    n_evaluations : int
        Number of oracle evaluations in the campaign.
    is_same_campaign : bool
        True when the library campaign matches the current hull within the
        same-campaign distance threshold.
    best_resistance : float | None
        Resistance at the best angle.  None for same-campaign records to
        prevent answer lookup.
    best_deadrise : float | None
        Best deadrise angle.  None for same-campaign records.
    qualitative_region : str
        Human-readable label, e.g. ``"low-interior (2.0°–6.0°)"``.
    """

    favorable_center:    float
    favorable_range_min: float
    favorable_range_max: float
    similarity:          float
    n_evaluations:       int
    is_same_campaign:    bool
    best_resistance:     float | None
    best_deadrise:       float | None
    qualitative_region:  str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _region_label(range_min: float, range_max: float) -> str:
    """
    Return a human-readable label for a deadrise region.

    Examples
    --------
    >>> _region_label(2.0, 6.0)
    'low-interior (2.0°–6.0°)'
    >>> _region_label(10.0, 14.0)
    'mid-interior (10.0°–14.0°)'
    >>> _region_label(14.0, 18.0)
    'high-interior (14.0°–18.0°)'
    """
    center = (range_min + range_max) / 2.0
    if center <= 6.0:
        zone = "low-interior"
    elif center <= 12.0:
        zone = "mid-interior"
    else:
        zone = "high-interior"
    return f"{zone} ({range_min:.1f}°–{range_max:.1f}°)"


def _hull_params_from_record(record: CaseRecord) -> HullParams | None:
    """
    Reconstruct a HullParams from metadata stored in a library CaseRecord.

    Returns None when required fields are missing or malformed.
    """
    meta = record.metadata or {}
    try:
        disp  = float(meta["displacement_kg"])
        beam  = float(meta["beam_m"])
        speed = float(record.speed_kn)
    except (KeyError, TypeError, ValueError):
        return None

    def _opt(key: str) -> float | None:
        v = meta.get(key)
        if v is None:
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    return HullParams(
        displacement_kg = disp,
        beam_m          = beam,
        speed_kn        = speed,
        lcg_m           = _opt("lcg_m"),
        vcg_m           = _opt("vcg_m"),
        loa_m           = _opt("loa_m"),
    )


def _compute_favorable_region(
    records:       list[CaseRecord],
    threshold_pct: float = 0.10,
) -> tuple[float, float, float] | None:
    """
    Compute (center, range_min, range_max) for the favourable deadrise region.

    Includes all angles whose resistance is within ``threshold_pct`` of the
    campaign minimum.  Returns None when no records have resistance data.

    Parameters
    ----------
    records : list[CaseRecord]
        All records from one campaign (any source).
    threshold_pct : float
        Fractional resistance tolerance above the minimum.  Default 0.10
        means angles within 10 % of the best resistance are included.

    Returns
    -------
    tuple[float, float, float] | None
        ``(center, range_min, range_max)`` or None.
    """
    valid = [(r.deadrise_deg, r.resistance) for r in records if r.resistance is not None]
    if not valid:
        return None

    best_r   = min(res for _, res in valid)
    ceiling  = best_r * (1.0 + threshold_pct)
    fav_degs = [d for d, r in valid if r <= ceiling]

    if not fav_degs:
        # Fallback: just use the single best angle
        best_d = min(valid, key=lambda x: x[1])[0]
        return best_d, best_d, best_d

    lo     = min(fav_degs)
    hi     = max(fav_degs)
    center = (lo + hi) / 2.0
    return center, lo, hi


# ---------------------------------------------------------------------------
# Main API
# ---------------------------------------------------------------------------

def summarise_campaigns(
    library_records:         list[CaseRecord],
    current_hull:            HullParams,
    same_campaign_threshold: float = 0.02,
    min_similarity_threshold: float = 0.70,
    threshold_pct:           float = 0.10,
    weights:                 dict[str, float] | None = None,
) -> CampaignPrior | None:
    """
    Find the most similar past campaign and return a qualitative prior.

    Filters library records to those with ``source == "library"``, groups
    them by ``campaign_id``, computes hull-parameter similarity for each
    group, and returns the single highest-similarity ``CampaignPrior``
    above ``min_similarity_threshold``.

    Same-campaign records (distance ≤ same_campaign_threshold) are
    returned with resistance hidden; cross-campaign records expose
    resistance as historical evidence.

    Parameters
    ----------
    library_records : list[CaseRecord]
        Records from ``state.case_records`` with ``source == "library"``.
    current_hull : HullParams
        Hull parameters of the current optimisation run.
    same_campaign_threshold : float
        Distance threshold for classifying a campaign as "same".
    min_similarity_threshold : float
        Campaigns with similarity below this are ignored.
    threshold_pct : float
        Resistance tolerance for the favourable region computation.
    weights : dict[str, float] | None
        Per-dimension weights passed to :func:`campaign_distance`.

    Returns
    -------
    CampaignPrior | None
        The highest-similarity prior, or None when no records meet the
        minimum similarity threshold.
    """
    lib = [r for r in library_records if r.source == "library"]
    if not lib:
        return None

    # Group records by campaign_id stored in metadata
    groups: dict[str, list[CaseRecord]] = {}
    for r in lib:
        cid = (r.metadata or {}).get("campaign_id") or "unknown"
        groups.setdefault(cid, []).append(r)

    best_prior:      CampaignPrior | None = None
    best_similarity: float               = -1.0

    for cid, records in groups.items():
        # Reconstruct HullParams from the first record in the group.
        lib_hull = _hull_params_from_record(records[0])
        if lib_hull is None:
            continue

        dist = campaign_distance(current_hull, lib_hull, weights)
        sim  = campaign_similarity(dist)
        is_same = dist <= same_campaign_threshold

        # Skip cross-campaign records below the similarity floor.
        if not is_same and sim < min_similarity_threshold:
            continue

        region = _compute_favorable_region(records, threshold_pct)
        if region is None:
            continue  # no resistance data — cannot form a prior

        fav_center, fav_min, fav_max = region

        # Identify the absolute best for cross-campaign evidence.
        valid = [(r.deadrise_deg, r.resistance) for r in records if r.resistance is not None]
        best_deadrise_val, best_resistance_val = min(valid, key=lambda x: x[1])

        if is_same:
            # Hide exact values for same-campaign records.
            prior = CampaignPrior(
                favorable_center    = fav_center,        # midpoint, not exact best
                favorable_range_min = fav_min,
                favorable_range_max = fav_max,
                similarity          = sim,
                n_evaluations       = len(valid),
                is_same_campaign    = True,
                best_resistance     = None,              # hidden
                best_deadrise       = None,              # hidden
                qualitative_region  = _region_label(fav_min, fav_max),
            )
        else:
            prior = CampaignPrior(
                favorable_center    = best_deadrise_val, # exact best for cross-campaign
                favorable_range_min = fav_min,
                favorable_range_max = fav_max,
                similarity          = sim,
                n_evaluations       = len(valid),
                is_same_campaign    = False,
                best_resistance     = best_resistance_val,
                best_deadrise       = best_deadrise_val,
                qualitative_region  = _region_label(fav_min, fav_max),
            )

        if sim > best_similarity:
            best_prior      = prior
            best_similarity = sim

    return best_prior
