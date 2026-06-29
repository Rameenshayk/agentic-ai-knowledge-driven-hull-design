"""
memory/campaign_similarity.py — Normalized hull-parameter similarity metric.

Campaign similarity is computed from vessel parameters (displacement, beam,
speed, and optionally lcg, vcg, loa) rather than from the deadrise angle
being optimised.  Deadrise is the design variable, not a campaign descriptor —
using it as a retrieval key risks oracle leakage.

Distance metric
---------------
Normalized mean relative distance over the N active dimensions:

    d = (Σ  wᵢ · |pᵢ_current − pᵢ_library| / max(|pᵢ_current|, |pᵢ_library|, ε))
        / Σ wᵢ

Properties
~~~~~~~~~~
- **Symmetric**: distance(A, B) = distance(B, A).  The denominator
  ``max(|a|, |b|, ε)`` is the same regardless of which hull is "current".
- **Bounded**: d ∈ [0, 1] for positive hull parameters (all physical
  values are positive).
- **Unit-free**: each dimension contributes as a dimensionless fraction,
  so kg, m, and kn are directly comparable.
- **Optional-dimension safe**: lcg_m, vcg_m, loa_m are only included
  when both campaigns recorded them.  Campaigns with sparse metadata are
  not penalised relative to fully-documented ones.

Weights are equal by default (1.0 per active dimension) and configurable
for future physics-informed tuning (e.g. weighting speed more heavily
because it sets the Froude number and therefore the planing regime).

Similarity is the linear complement of distance:

    similarity = max(0.0, 1.0 − d)

Typical thresholds
------------------
same_campaign     d ≤ 0.02   All params within ~2 %
very_similar      d ≤ 0.10   All params within ~10 %
usable_prior      d ≤ 0.30   Mean divergence ≤ 30 %  (similarity ≥ 0.70)
"""

from __future__ import annotations

from dataclasses import dataclass

_REQUIRED_DIMS: tuple[str, ...] = ("displacement_kg", "beam_m", "speed_kn")
_OPTIONAL_DIMS: tuple[str, ...] = ("lcg_m", "vcg_m", "loa_m")
_DEFAULT_WEIGHT: float = 1.0
_EPSILON: float = 1e-9


@dataclass
class HullParams:
    """
    Campaign identification parameters for similarity computation.

    All three required fields must be positive non-zero values.
    Optional fields (lcg_m, vcg_m, loa_m) are included in the distance
    metric only when both campaigns have recorded them.
    """

    displacement_kg: float
    beam_m:          float
    speed_kn:        float
    lcg_m:           float | None = None
    vcg_m:           float | None = None
    loa_m:           float | None = None


def campaign_distance(
    current: HullParams,
    library: HullParams,
    weights: dict[str, float] | None = None,
) -> float:
    """
    Compute the normalized mean relative distance between two hull
    parameter sets.

    Parameters
    ----------
    current : HullParams
        Parameters of the hull currently being optimised.
    library : HullParams
        Parameters of a hull stored in the case library.
    weights : dict[str, float] | None
        Per-dimension weight overrides.  Unspecified dimensions use the
        default weight of 1.0.  Pass ``{"speed_kn": 2.0}`` to give
        twice as much weight to speed.

    Returns
    -------
    float
        Normalized mean relative distance in [0, 1].
        0.0 means identical; 1.0 means all dimensions are maximally
        different (100 % relative difference in every dimension).
    """
    w = weights or {}

    # Build list of (dimension_name, current_value, library_value) tuples.
    # Required dimensions are always included.
    dims: list[tuple[str, float, float]] = [
        (name, getattr(current, name), getattr(library, name))
        for name in _REQUIRED_DIMS
    ]
    # Optional dimensions: only included when both campaigns recorded them.
    for name in _OPTIONAL_DIMS:
        a = getattr(current, name)
        b = getattr(library, name)
        if a is not None and b is not None:
            dims.append((name, a, b))

    if not dims:
        return 0.0

    total_weight  = 0.0
    weighted_sum  = 0.0
    for name, a, b in dims:
        wi     = w.get(name, _DEFAULT_WEIGHT)
        denom  = max(abs(a), abs(b), _EPSILON)
        weighted_sum  += wi * abs(a - b) / denom
        total_weight  += wi

    return weighted_sum / total_weight   # weighted mean → [0, 1]


def campaign_similarity(distance: float) -> float:
    """
    Convert a normalized distance to a similarity score in [0, 1].

    similarity = max(0.0, 1.0 − distance)

    Parameters
    ----------
    distance : float
        Output of :func:`campaign_distance`.

    Returns
    -------
    float
        1.0 for identical hulls; 0.0 when distance ≥ 1.0.
    """
    return max(0.0, 1.0 - distance)
