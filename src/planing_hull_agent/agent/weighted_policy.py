"""
agent/weighted_policy.py — Weighted scoring policy for planing hull optimisation.

Uses the pure scoring helpers in ``weighted_scoring`` to combine signals from
T1 (campaign prior), T2 (physics estimate), T3 (BO suggestion), and optionally
a literature prior into a ranked list of candidate angles.  The best-ranked
unevaluated angle is submitted to T4.

This is the primary policy for production use.  It never blindly follows
T3 — the BO suggestion is one input among several, weighted by
``ScoringWeights.bo_weight`` (default 0.35).

Literature prior
----------------
The literature prior is **disabled by default** (``use_literature_prior=False``)
to prevent unrelated reference data from biasing candidate scoring.  Enable it
explicitly when you have literature data that is geometrically comparable to
the current hull.

When disabled, lit_component contributes 0.0 to every candidate's score
(equivalent to literature_weight = 0) and the reason string records:
  "literature prior disabled to avoid unrelated-data bias"

Campaign prior (T1 long-term memory)
--------------------------------------
When the case library contains records from past campaigns, T1 is upgraded
from a nearest-case lookup to a campaign-similarity prior.  The prior is
derived by:

  1. Grouping library records by campaign_id (hull × speed combination).
  2. Computing normalised hull-parameter similarity between the current hull
     and each past campaign.
  3. Returning the highest-similarity campaign's favourable deadrise region
     as a :class:`CampaignPrior`.

**Information-barrier rules**

same-campaign (is_same_campaign=True)
    The prior exposes only the qualitative region label
    (e.g. "low-interior (2.0°–6.0°)") and the midpoint as T1 anchor.
    Exact resistance values are hidden to prevent answer-lookup behaviour.

cross-campaign (is_same_campaign=False)
    The prior exposes the exact historical optimum resistance as
    evidence, labelled with the similarity score so the LLM can
    calibrate confidence.

When no library records meet the minimum similarity threshold (default 0.70),
the policy falls back to the classic ORCA-trend-based T1 dispatch and zeroes
the T1 weight when the trend is non-monotonic.

Scoring sources
---------------
Source              Component        Neutral value when unavailable
──────────────────  ───────────────  ──────────────────────────────
T3 BO angle         bo_component     0.5  (no directional signal)
T1 campaign prior   t1_component     0.5  (no directional signal)
T2 resistance       t2_component     0.5  (neutral physics estimate)
Literature          lit_component    0.0  (disabled or absent → no penalty)
Observations        memory_penalty   0.0  (requires ≥ 2 observations)

No LLM calls; no ollama; fully deterministic.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from planing_hull_agent.state import SharedState
from planing_hull_agent.agent.policy import PolicyDecision
from planing_hull_agent.agent.weighted_scoring import (
    ScoringWeights,
    normalise_values,
    rank_candidates,
)
from planing_hull_agent.memory.campaign_prior import (
    CampaignPrior,
    summarise_campaigns,
)
from planing_hull_agent.memory.campaign_similarity import HullParams

if TYPE_CHECKING:  # pragma: no cover
    from planing_hull_agent.agent.registry import ToolRegistry


class WeightedToolPolicy:
    """
    Weighted-scoring policy for planing hull deadrise optimisation.

    Every T4 decision is preceded by up to three internal consultations:

      1. Campaign prior (T1 long-term memory)
         When the case library has records from similar past campaigns,
         a :class:`CampaignPrior` is computed and its ``favorable_center``
         angle is used directly as the T1 anchor — no T1 dispatch needed.
         When no prior is available, T1 is dispatched as a nearest-case
         lookup against ORCA records and the anchor is trend-biased.

      2. T3 (BO assistant) — provides a UCB-optimal candidate suggestion.
         The BO angle feeds the BO scoring component.

      3. T2 (physics estimate) — estimates resistance for each unevaluated
         candidate.  OpenPlaning is tried first; t2_savitsky is the fallback.
         The normalised estimates feed the T2 scoring component.

    Candidates are ranked by :func:`rank_candidates` from
    ``weighted_scoring``.  The best-ranked angle is submitted to T4 — this
    can override the BO suggestion when the physics model predicts better
    performance elsewhere.

    External PolicyDecision tool names are exclusively:
      "t4_orca3d_oracle"  — evaluate a candidate angle
      "t5_reflection"     — reflect after each evaluation
      ""                  — terminate

    T1, T2, and T3 are never surfaced as outer decisions.

    Early stopping is handled externally by DeterministicRuntime; this
    policy is oblivious to it.

    Parameters
    ----------
    use_literature_prior : bool
        When True, the literature angle (lowest-resistance non-ORCA case) and
        the T1 trend-derived boundary anchor are included in candidate scoring.
        Defaults to False — disabled to prevent geometrically unrelated
        reference data from biasing the search.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self, use_literature_prior: bool = False) -> None:
        self._use_literature_prior = use_literature_prior

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def next_action(self, registry: "ToolRegistry") -> PolicyDecision:
        """
        Return the next PolicyDecision based on the current search state.

        Parameters
        ----------
        registry : ToolRegistry
            Provides shared state (``registry.state``), runtime config
            (``registry.config``), tool dispatch (``registry.dispatch``),
            and the optional Savitsky prior factory (``registry.make_prior_fn``).
        """
        state    = registry.state
        speed_kn = registry.config.speed_kn

        # Rule 1 — Search complete ----------------------------------------
        if not state.unevaluated_angles():
            return PolicyDecision(
                tool_name="",
                args={},
                reason="Search space exhausted.",
            )

        # Rule 2 — Reflect after T4 evaluation ----------------------------
        if state.observations:
            latest_iter    = state.observations[-1].iteration
            has_reflection = any(
                r.iteration == latest_iter for r in state.reflections
            )
            if not has_reflection:
                return PolicyDecision(
                    tool_name="t5_reflection",
                    args={"action_taken": "Evaluated deadrise candidate."},
                    reason=(
                        "Reflect on newly acquired observation before continuing."
                    ),
                )

        # Rule 3 — Weighted-score T4 decision (cold start and steady state)
        return self._weighted_t4_decision(registry, speed_kn, state)

    def is_complete(self, state: SharedState) -> bool:
        """Return True when all candidate angles have been evaluated."""
        return len(state.unevaluated_angles()) == 0

    # ------------------------------------------------------------------
    # Internal scoring pipeline
    # ------------------------------------------------------------------

    def _weighted_t4_decision(
        self,
        registry: "ToolRegistry",
        speed_kn: float,
        state:    SharedState,
    ) -> PolicyDecision:
        """
        Derive T1 anchor from campaign prior (or ORCA trend), call T3 and T2
        per-candidate, rank candidates with weighted scoring, and return the
        best-ranked T4 decision.
        """
        design = getattr(registry.config, "design", None)

        # ── Campaign prior (T1 long-term memory) ─────────────────────────────
        # Compute first so the prior's favourable_center can serve as T1 anchor
        # without a redundant T1 nearest-case dispatch.
        campaign_prior = self._get_campaign_prior(state, speed_kn, design)

        t1_angle:            float | None = None
        t1_trend_meta:       dict         = {}
        t1_match_resistance: float | None = None
        t1_weight_zeroed:    bool         = False

        if campaign_prior is not None:
            # Prior found: use its favourable midpoint as T1 anchor.
            # Weight is scaled by similarity so a marginally-similar campaign
            # (sim=0.70) has half the influence of an identical campaign (sim=1.0).
            t1_angle  = campaign_prior.favorable_center
            t1_weight = ScoringWeights().t1_weight * campaign_prior.similarity
            weights   = ScoringWeights(t1_weight=t1_weight)
        else:
            # No prior: fall back to nearest-case dispatch against ORCA records.
            ref_angle = self._reference_angle(state)
            t1_result = registry.dispatch(
                "t1_case_retrieval",
                # k=3: fetch a small neighbourhood so we can prefer library
                # records (with real resistance) over stripped ORCA records
                # when both are equidistant.
                {"deadrise_deg": ref_angle, "speed_kn": speed_kn, "k": 3},
            )
            if t1_result.get("status") == "ok":
                matches = t1_result.get("matches") or []
                if matches:
                    # Prefer match with real resistance (library) over stripped ORCA.
                    best = next(
                        (m for m in matches if m.get("resistance_N") is not None),
                        matches[0],
                    )
                    t1_angle            = best.get("deadrise_deg")
                    t1_match_resistance = best.get("resistance_N")
                    t1_trend_meta       = dict(best.get("metadata") or {})
                    if not t1_trend_meta.get("resistance_trend_with_deadrise"):
                        for m in matches:
                            meta = m.get("metadata") or {}
                            if meta.get("resistance_trend_with_deadrise"):
                                t1_trend_meta = dict(meta)
                                break

            # Adaptive T1 weight for ORCA-only path.
            # Zero when the match has no real resistance AND the dataset trend
            # is non-monotonic (no directional signal).
            trend              = t1_trend_meta.get("resistance_trend_with_deadrise", "")
            t1_has_resistance  = t1_match_resistance is not None
            t1_weight_zeroed   = (
                not t1_has_resistance
                and trend not in ("increasing", "decreasing")
            )
            weights = (
                ScoringWeights(t1_weight=0.0) if t1_weight_zeroed
                else None  # use ScoringWeights defaults
            )

        # ── T3: Bayesian Optimisation recommendation ──────────────────────
        bo_args: dict = {"speed_kn": speed_kn}
        prior_fn = registry.make_prior_fn()
        if prior_fn is not None:
            bo_args["prior_mean_fn"] = prior_fn

        t3_result = registry.dispatch("t3_bo_assistant", bo_args)
        bo_angle: float | None = None
        if t3_result.get("status") == "ok":
            suggestion = t3_result.get("suggestion") or {}
            bo_angle = suggestion.get("deadrise_deg")

        # ── Candidate set and design space span ───────────────────────────
        candidates  = list(state.unevaluated_angles())
        all_angles  = state.candidate_angles
        angle_range = (
            max(all_angles) - min(all_angles) if len(all_angles) > 1 else 1.0
        )

        # ── T2: per-candidate physics estimates ───────────────────────────
        t2_raw: dict[float, float] = {}
        for c in candidates:
            r = self._estimate_resistance(registry, c, speed_kn, design)
            if r is not None:
                t2_raw[c] = r

        # Normalise raw resistances to [0, 1] (lower = better)
        t2_components: dict[float, float] = {}
        if t2_raw:
            ordered_cands = [c for c in candidates if c in t2_raw]
            raw_values    = [t2_raw[c] for c in ordered_cands]
            norm_values   = normalise_values(raw_values)
            for c, nv in zip(ordered_cands, norm_values):
                t2_components[c] = nv

        # ── Literature prior ──────────────────────────────────────────────
        # Disabled by default to prevent unrelated reference data from biasing
        # candidate scoring.  When enabled and no explicit literature records
        # exist, a soft boundary anchor is derived from the ORCA trend.
        if self._use_literature_prior:
            lit_angle = self._literature_angle(state)
            if lit_angle is None:
                # Derive boundary anchor from dataset-global ORCA trend.
                orca_trend = self._trend_from_state(state)
                if orca_trend == "increasing" and all_angles:
                    lit_angle = float(min(all_angles))
                elif orca_trend == "decreasing" and all_angles:
                    lit_angle = float(max(all_angles))
        else:
            lit_angle = None

        # ── Memory penalties ──────────────────────────────────────────────
        memory_penalties = self._memory_penalties(state, candidates, angle_range)

        # ── Rank candidates ───────────────────────────────────────────────
        unevaluated_set = set(state.unevaluated_angles())
        ranked = rank_candidates(
            candidates,
            angle_range      = angle_range,
            bo_angle         = bo_angle,
            t1_angle         = t1_angle,
            t2_components    = t2_components,
            lit_angle        = lit_angle,
            memory_penalties = memory_penalties,
            unevaluated_set  = unevaluated_set,
            weights          = weights,
        )

        if not ranked:
            return PolicyDecision(
                tool_name="",
                args={},
                reason="No candidates available to evaluate.",
            )

        best_angle, best_score = ranked[0]

        reason = self._build_reason(
            bo_angle, t1_angle, lit_angle, best_angle, best_score, ranked,
            t1_trend_meta       = t1_trend_meta,
            t1_weight_zeroed    = t1_weight_zeroed,
            t1_match_resistance = t1_match_resistance,
            campaign_prior      = campaign_prior,
        )

        return PolicyDecision(
            tool_name="t4_orca3d_oracle",
            args={"deadrise_deg": best_angle, "speed_kn": speed_kn},
            reason=reason,
        )

    # ------------------------------------------------------------------
    # Campaign prior helper
    # ------------------------------------------------------------------

    def _get_campaign_prior(
        self,
        state:    SharedState,
        speed_kn: float,
        design,
    ) -> CampaignPrior | None:
        """
        Derive a qualitative campaign prior from the long-term case library.

        Builds a :class:`HullParams` for the current run from *design* and
        *speed_kn*, then calls :func:`summarise_campaigns` over the library
        records in *state*.

        Returns None when *design* is unavailable or no library campaign
        meets the minimum similarity threshold (default 0.70).

        Parameters
        ----------
        state : SharedState
            Provides ``state.case_records`` (includes library records).
        speed_kn : float
            Current vessel speed in knots.
        design : DesignConfig | None
            Hull geometry.  Required for required hull parameters.

        Returns
        -------
        CampaignPrior | None
        """
        if design is None:
            return None

        try:
            current_hull = HullParams(
                displacement_kg = float(design.displacement_kg),
                beam_m          = float(design.beam_m),
                speed_kn        = float(speed_kn),
                lcg_m           = _safe_float(getattr(design, "lcg_m", None)),
                vcg_m           = _safe_float(getattr(design, "vcg_m", None)),
                loa_m           = _safe_float(getattr(design, "loa_m", None)),
            )
        except (AttributeError, TypeError, ValueError):
            return None

        return summarise_campaigns(state.case_records, current_hull)

    # ------------------------------------------------------------------
    # T2 dispatch — openplaning first, savitsky fallback
    # ------------------------------------------------------------------

    def _estimate_resistance(
        self,
        registry: "ToolRegistry",
        angle:    float,
        speed_kn: float,
        design,
    ) -> float | None:
        """
        Return a physics resistance estimate for *angle*, or None.

        Tries ``t2_openplaning`` first (more accurate, full Savitsky solver).
        Falls back to ``t2_savitsky`` when openplaning is not registered or
        returns an error.  Returns None when design is unavailable or both
        tools fail.

        Parameters
        ----------
        registry : ToolRegistry
            Used for tool dispatch.
        angle : float
            Deadrise angle to evaluate.
        speed_kn : float
            Vessel speed in knots.
        design : DesignConfig or None
            Hull geometry and fluid properties.  When None, no estimate is
            possible and None is returned immediately.
        """
        if design is None:
            return None

        # Shared args for both T2 tools
        base_args: dict = {
            "deadrise_deg":    float(angle),
            "speed_kn":        float(speed_kn),
            "displacement_kg": float(design.displacement_kg),
            "beam_m":          float(design.beam_m),
            "rho_kg_m3":       float(design.rho_kg_m3),
        }

        # Try openplaning only when all three required geometry fields are
        # present on the design.  estimate_openplaning() requires lcg_m,
        # vcg_m, and loa_m as mandatory keyword arguments; dispatching without
        # them raises TypeError which the registry swallows as a silent error.
        # The explicit guard here makes the fallback path intentional and
        # avoids a wasteful exception per candidate per step.
        _op_fields = ("lcg_m", "vcg_m", "loa_m")
        _op_vals   = {f: getattr(design, f, None) for f in _op_fields}
        if all(v is not None for v in _op_vals.values()):
            op_args = {**base_args, **{f: float(v) for f, v in _op_vals.items()}}
            op_result = registry.dispatch("t2_openplaning", op_args)
            if op_result.get("status") == "ok":
                r = op_result.get("resistance_N")
                if r is not None and math.isfinite(float(r)):
                    return float(r)

        # Fallback: savitsky (base_args only)
        sav_result = registry.dispatch("t2_savitsky", base_args)
        if sav_result.get("status") == "ok":
            r = sav_result.get("resistance_N")
            if r is not None and math.isfinite(float(r)):
                return float(r)

        return None

    # ------------------------------------------------------------------
    # Supporting helpers
    # ------------------------------------------------------------------

    def _reference_angle(self, state: SharedState) -> float:
        """
        Reference angle for the T1 nearest-case query (ORCA-only fallback path).

        Used only when no campaign prior is available.  The anchor is derived
        from the ORCA dataset trend:

        - ``"increasing"``    → resistance rises with deadrise → lower angles
                               favoured → low end of remaining candidates.
        - ``"decreasing"``    → resistance falls with deadrise → higher angles
                               favoured → high end of remaining candidates.
        - ``"non-monotonic"`` → no directional preference → midpoint.
        - unknown             → treated as ``"non-monotonic"``.

        The anchor is recomputed every call from the current unevaluated set.
        """
        unevaluated = state.unevaluated_angles()
        if not unevaluated:
            if state.observations:
                best = state.best_observation()
                if best is not None:
                    return best.deadrise_deg
            return 0.0

        trend = self._trend_from_state(state)
        if trend == "increasing":
            return unevaluated[0]        # resistance rises → go lower
        if trend == "decreasing":
            return unevaluated[-1]       # resistance falls → go higher
        # non-monotonic or unknown → midpoint (space-filling)
        return unevaluated[len(unevaluated) // 2]

    def _trend_from_state(self, state: SharedState) -> str:
        """
        Extract the global resistance trend from the ORCA case records.

        The trend is computed once at data-load time by ``_compute_trend`` in
        data_loader and stored in every ORCA record's metadata under the key
        ``"resistance_trend_with_deadrise"``.  Reading it here avoids an extra
        T1 dispatch and is safe because the trend is dataset-global (identical
        across all ORCA records in ``state.case_records``).

        Returns ``"non-monotonic"`` when no ORCA records are available.
        """
        for record in state.case_records:
            if record.source == "ORCA3D":
                trend = record.metadata.get("resistance_trend_with_deadrise", "")
                if trend:
                    return trend
        return "non-monotonic"

    def _literature_angle(self, state: SharedState) -> float | None:
        """
        Return the lowest-resistance deadrise from published literature records.

        Only records whose ``source`` is neither ``"ORCA3D"`` (current
        campaign oracle, stripped) nor ``"library"`` (long-term case library,
        handled separately by campaign prior) are considered true literature
        references.  Returns None when no such records exist.
        """
        lit_cases = [
            c for c in state.case_records
            if c.source.upper() not in ("ORCA3D", "LIBRARY")
            and c.resistance is not None
        ]
        if not lit_cases:
            return None
        best_case = min(lit_cases, key=lambda c: c.resistance)  # type: ignore[arg-type]
        return best_case.deadrise_deg

    def _memory_penalties(
        self,
        state:       SharedState,
        candidates:  list[float],
        angle_range: float,
    ) -> dict[float, float]:
        """
        Compute memory-based penalties for candidates near high-resistance
        observations.

        Requires at least 2 observations with non-None resistance to compute
        a meaningful penalty.  Each candidate accumulates penalty proportional
        to how close it is to previously-evaluated high-resistance angles,
        weighted by how bad those observations were relative to the best seen.

        Parameters
        ----------
        state : SharedState
            Current search state.
        candidates : list[float]
            Candidate angles to penalise.
        angle_range : float
            Design-space span; used to normalise angular proximity.

        Returns
        -------
        dict[float, float]
            Mapping of ``candidate_angle → penalty ∈ [0, 1]``.
            Empty when fewer than 2 observations are available.
        """
        observations = state.observations
        if len(observations) < 2:
            return {}

        resistances = [
            o.resistance for o in observations if o.resistance is not None
        ]
        if len(resistances) < 2:
            return {}

        best  = min(resistances)
        worst = max(resistances)
        span  = worst - best
        if span <= 0.0:
            return {}

        safe_range = max(angle_range, 1e-9)
        penalties: dict[float, float] = {}

        for c in candidates:
            pen = 0.0
            for obs in observations:
                if obs.resistance is None:
                    continue
                # How bad was this observation? 0 = best seen, 1 = worst seen
                badness   = (obs.resistance - best) / span
                # Proximity: 1.0 when co-located, 0.0 when ≥ angle_range away
                dist      = abs(c - obs.deadrise_deg)
                proximity = max(0.0, 1.0 - dist / safe_range)
                pen      += badness * proximity
            penalties[c] = min(1.0, pen)

        return penalties

    # ------------------------------------------------------------------
    # Reason string
    # ------------------------------------------------------------------

    def _build_reason(
        self,
        bo_angle:            float | None,
        t1_angle:            float | None,
        lit_angle:           float | None,
        best_angle:          float,
        best_score:          float,
        ranked:              list[tuple[float, float]],
        t1_trend_meta:       dict | None        = None,
        t1_weight_zeroed:    bool               = False,
        t1_match_resistance: float | None       = None,
        campaign_prior:      CampaignPrior | None = None,
    ) -> str:
        """Compose a human-readable audit trail for the decision."""
        parts: list[str] = []

        # T3 contribution
        if bo_angle is not None:
            parts.append(f"T3 BO suggested {bo_angle:.1f}°")
        else:
            parts.append("T3 BO: no suggestion available")

        # T1 contribution — qualitative (campaign prior) or quantitative (ORCA)
        if campaign_prior is not None:
            sim_str = f"sim={campaign_prior.similarity:.2f}"
            n_str   = f"n={campaign_prior.n_evaluations}"
            if campaign_prior.is_same_campaign:
                parts.append(
                    f"T1 prior (same hull, {sim_str}, {n_str}): "
                    f"historically favourable in {campaign_prior.qualitative_region}"
                )
            else:
                if (
                    campaign_prior.best_resistance is not None
                    and campaign_prior.best_deadrise is not None
                ):
                    parts.append(
                        f"T1 prior (cross-campaign, {sim_str}, {n_str}): "
                        f"historical optimum {campaign_prior.best_deadrise:.1f}° / "
                        f"{campaign_prior.best_resistance:.0f} N"
                    )
                else:
                    parts.append(
                        f"T1 prior (cross-campaign, {sim_str}, {n_str}): "
                        f"favourable in {campaign_prior.qualitative_region}"
                    )
        elif t1_angle is not None:
            if t1_match_resistance is not None:
                parts.append(
                    f"T1 library hit {t1_angle:.1f}° "
                    f"(resistance={t1_match_resistance:.0f} N from past campaign)"
                )
            else:
                parts.append(f"T1 nearest case {t1_angle:.1f}°")
            if t1_trend_meta:
                implication = (t1_trend_meta or {}).get("trend_implication", "")
                if implication:
                    parts.append(f"T1 trend: {implication}")
        else:
            parts.append("T1: no case found")

        # T1 weight zeroed is an audit note for the ORCA-fallback path; emit
        # regardless of whether t1_angle was found (applies when no prior exists
        # and the dataset trend is non-monotonic).
        if t1_weight_zeroed:
            parts.append(
                "T1 weight zeroed (non-monotonic trend; no directional signal)"
            )

        # Literature prior
        if not self._use_literature_prior:
            parts.append(
                "literature prior disabled to avoid unrelated-data bias"
            )
        elif lit_angle is not None:
            parts.append(f"literature/trend prior anchor {lit_angle:.1f}°")
        else:
            parts.append("literature prior: none")

        # Top-3 ranking for auditability
        top3 = ", ".join(
            f"{a:.1f}° ({s:.4f})" for a, s in ranked[:3]
        )
        parts.append(f"top-3 weighted: [{top3}]")

        # Final selection
        parts.append(
            f"weighted scoring selected {best_angle:.1f}° (score={best_score:.4f})"
        )

        return "; ".join(parts) + "."


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _safe_float(value) -> float | None:
    """Return float(value) when value is not None, else None."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
