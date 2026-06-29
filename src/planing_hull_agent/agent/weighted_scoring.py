"""
agent/weighted_scoring.py — Pure scoring helpers for the weighted tool policy.

All functions are stateless and dependency-free: no registry calls, no tool
dispatches, no OpenPlaning, no I/O.  They exist so the scoring logic can be
unit-tested in isolation before being wired into a policy class.

Scoring convention
------------------
*Lower score is better.*  The final score for a candidate angle is a weighted
sum of normalised distance components (BO suggestion, T1 nearest case,
literature prior) and a normalised physics estimate component (T2 resistance),
minus an optional exploration bonus for unevaluated candidates and plus a
memory penalty for angles near previously poor observations.

Normalised components are always in [0, 1]; the memory penalty is clamped to
[0, 1].  The exploration bonus is subtracted, so the raw score can be slightly
negative — that is intentional and expected for strongly-favoured unevaluated
candidates.

No LLM calls; no ollama; no side effects.
"""

from __future__ import annotations

from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Weight configuration
# ---------------------------------------------------------------------------

@dataclass
class ScoringWeights:
    """
    Per-component weights used by :func:`score_candidate`.

    All weights are positive reals.  They need not sum to 1.0 — the values
    represent relative importance, not probabilities.

    Attributes
    ----------
    bo_weight : float
        Weight for the distance from the BO suggestion.  Higher values make
        the scorer closely follow T3.
    t1_weight : float
        Weight for the distance from the T1 nearest retrieved case.
    t2_weight : float
        Weight for the normalised T2 resistance prediction.  This is the
        primary physics signal; higher values make the scorer prefer
        low-resistance candidates regardless of T3.
    literature_weight : float
        Weight for the distance from the best literature angle.  Acts as a
        soft prior anchored to published data.
    memory_weight : float
        Weight for the memory penalty, which penalises candidates near
        previously-evaluated high-resistance angles.
    exploration_bonus : float
        Score reduction applied to unevaluated candidates.  Favours
        unexplored design space over regions already visited.
    """

    bo_weight:          float = 0.40
    t1_weight:          float = 0.20
    t2_weight:          float = 0.25
    literature_weight:  float = 0.15
    memory_weight:      float = 0.25
    exploration_bonus:  float = 0.05


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def normalise_values(values: list[float]) -> list[float]:
    """
    Min-max normalise a list of floats to the range [0, 1].

    Parameters
    ----------
    values : list[float]
        Input values to normalise.  May be empty.

    Returns
    -------
    list[float]
        Normalised values in the same order as *values*.

    Notes
    -----
    When all values are equal (zero range) every output is 0.5, indicating
    a neutral, uninformative signal rather than a misleading 0.0 or 1.0.
    An empty input returns an empty list.
    """
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi == lo:
        return [0.5] * len(values)
    span = hi - lo
    return [(v - lo) / span for v in values]


# ---------------------------------------------------------------------------
# Single-candidate score
# ---------------------------------------------------------------------------

def score_candidate(
    *,
    candidate_angle:    float,
    angle_range:        float,
    bo_angle:           float | None = None,
    t1_angle:           float | None = None,
    t2_component:       float        = 0.5,
    lit_angle:          float | None = None,
    memory_penalty:     float        = 0.0,
    is_unevaluated:     bool         = True,
    weights:            ScoringWeights | None = None,
) -> float:
    """
    Compute a weighted score for a single candidate deadrise angle.

    All distance components are normalised by *angle_range* before weighting.
    When a reference angle (bo, t1, lit) is ``None`` the corresponding
    component defaults to a neutral value: 0.5 for BO and T1 (unknown source
    provides no directional signal), 0.0 for literature (absence of literature
    data applies no penalty).

    Parameters
    ----------
    candidate_angle : float
        The candidate deadrise angle being scored, in degrees.
    angle_range : float
        Total span of the design space in degrees (e.g. ``max_angle − min_angle``).
        Used to normalise angle distances to [0, 1].  Clamped to 1.0 if ≤ 0.
    bo_angle : float or None
        Deadrise suggested by the BO assistant (T3).  ``None`` → neutral (0.5).
    t1_angle : float or None
        Nearest-case deadrise from case retrieval (T1).  ``None`` → neutral (0.5).
    t2_component : float
        Pre-normalised [0, 1] physics resistance estimate for this candidate.
        0.0 = lowest resistance (best); 1.0 = highest resistance (worst).
        Default 0.5 (neutral) when T2 is unavailable.
    lit_angle : float or None
        Deadrise of the best literature reference case.  ``None`` → 0.0 (no
        literature penalty — absence of data is not penalised).
    memory_penalty : float
        Pre-computed [0, 1] spatial penalty based on proximity to previously
        evaluated high-resistance observations.  Default 0.0.
    is_unevaluated : bool
        Whether the candidate has not yet been evaluated by T4.  Unevaluated
        candidates receive a score reduction of ``weights.exploration_bonus``.
    weights : ScoringWeights or None
        Weight configuration.  Defaults to :class:`ScoringWeights` with
        standard values when ``None``.

    Returns
    -------
    float
        Weighted score.  Lower is better.  May be slightly negative for
        strongly-favoured unevaluated candidates.
    """
    w         = weights or ScoringWeights()
    safe_range = max(angle_range, 1e-9)

    # Distance components — normalised to [0, 1] by angle_range
    bo_comp  = abs(candidate_angle - bo_angle)  / safe_range if bo_angle  is not None else 0.5
    t1_comp  = abs(candidate_angle - t1_angle)  / safe_range if t1_angle  is not None else 0.5
    lit_comp = abs(candidate_angle - lit_angle) / safe_range if lit_angle is not None else 0.0

    score = (
        w.bo_weight          * bo_comp
        + w.t1_weight        * t1_comp
        + w.t2_weight        * t2_component
        + w.literature_weight * lit_comp
        + w.memory_weight    * memory_penalty
        - (w.exploration_bonus if is_unevaluated else 0.0)
    )
    return score


# ---------------------------------------------------------------------------
# Multi-candidate ranking
# ---------------------------------------------------------------------------

def rank_candidates(
    candidates:       list[float],
    *,
    angle_range:      float,
    bo_angle:         float | None             = None,
    t1_angle:         float | None             = None,
    t2_components:    dict[float, float] | None = None,
    lit_angle:        float | None             = None,
    memory_penalties: dict[float, float] | None = None,
    unevaluated_set:  set[float] | None        = None,
    weights:          ScoringWeights | None    = None,
) -> list[tuple[float, float]]:
    """
    Score every candidate and return them sorted best-first.

    Parameters
    ----------
    candidates : list[float]
        Candidate deadrise angles to rank.
    angle_range : float
        Design-space span; forwarded to :func:`score_candidate`.
    bo_angle : float or None
        T3 BO suggestion; forwarded to :func:`score_candidate`.
    t1_angle : float or None
        T1 nearest-case angle; forwarded to :func:`score_candidate`.
    t2_components : dict[float, float] or None
        Mapping of ``candidate_angle → normalised T2 component [0, 1]``.
        Missing keys default to 0.5 (neutral).
    lit_angle : float or None
        Best literature angle; forwarded to :func:`score_candidate`.
    memory_penalties : dict[float, float] or None
        Mapping of ``candidate_angle → memory penalty [0, 1]``.
        Missing keys default to 0.0.
    unevaluated_set : set[float] or None
        Set of angles that have not yet been T4-evaluated.  When ``None``,
        all candidates are treated as unevaluated.
    weights : ScoringWeights or None
        Weight configuration; forwarded to :func:`score_candidate`.

    Returns
    -------
    list[tuple[float, float]]
        ``(candidate_angle, score)`` pairs sorted ascending by score
        (best candidate first).  Empty when *candidates* is empty.
    """
    t2_map   = t2_components    or {}
    mem_map  = memory_penalties or {}
    uneval   = unevaluated_set if unevaluated_set is not None else set(candidates)

    ranked = []
    for c in candidates:
        sc = score_candidate(
            candidate_angle = c,
            angle_range     = angle_range,
            bo_angle        = bo_angle,
            t1_angle        = t1_angle,
            t2_component    = t2_map.get(c, 0.5),
            lit_angle       = lit_angle,
            memory_penalty  = mem_map.get(c, 0.0),
            is_unevaluated  = c in uneval,
            weights         = weights,
        )
        ranked.append((c, sc))

    ranked.sort(key=lambda pair: pair[1])
    return ranked
