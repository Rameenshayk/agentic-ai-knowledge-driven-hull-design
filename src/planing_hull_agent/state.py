"""
state.py — shared mutable state for the planing hull design agent.

All dataclasses use standard-library types only (dataclasses, typing).
"""

from __future__ import annotations

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Leaf records
# ---------------------------------------------------------------------------

@dataclass
class CaseRecord:
    """A single entry retrieved from the offline case database."""

    case_id: str
    source: str
    deadrise_deg: float
    speed_kn: float
    resistance: float | None = None
    trim_deg: float | None = None
    heave: float | None = None
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class Observation:
    """Result of one ORCA3D resistance evaluation at a given (deadrise, speed)."""

    iteration: int
    deadrise_deg: float
    speed_kn: float
    resistance: float | None = None
    trim_deg: float | None = None
    heave: float | None = None
    tool_name: str = ""
    status: str = "ok"


@dataclass
class ReflectionRecord:
    """Agent reflection produced after analysing observations."""

    iteration: int
    hypothesis: str
    trend: str
    action_taken: str
    evidence: list[str] = field(default_factory=list)


@dataclass
class DesignConfig:
    """
    Fixed hull geometry and fluid properties for one optimisation campaign.

    speed_kn is intentionally excluded — it is a runtime query variable,
    not a hull property. The same hull may be evaluated at multiple speeds.

    Extended geometry (lcg_m, vcg_m, loa_m) is optional.  When all three are
    provided, WeightedToolPolicy dispatches t2_openplaning (full Savitsky
    iterative solver).  When any is absent, it falls back to t2_savitsky
    (closed-form approximation).
    """

    displacement_kg: float
    beam_m:          float
    rho_kg_m3:       float       = 1025.0
    lcg_m:           float | None = None   # longitudinal centre of gravity from transom
    vcg_m:           float | None = None   # vertical centre of gravity above keel
    loa_m:           float | None = None   # length overall


# ---------------------------------------------------------------------------
# Shared state (passed through every agent loop iteration)
# ---------------------------------------------------------------------------

_DEFAULT_CANDIDATE_ANGLES: list[float] = [2, 4, 6, 8, 10, 12, 14, 16, 18]


@dataclass
class SharedState:
    """
    Central blackboard holding all search state for one optimisation run.

    The LLM agent reads and writes this object via tool calls; it is never
    accessed directly by Bayesian Optimisation — BO is a subordinate tool.
    """

    design_brief: str = ""
    candidate_angles: list[float] = field(
        default_factory=lambda: list(_DEFAULT_CANDIDATE_ANGLES)
    )
    current_iteration: int = 0
    evaluated_angles: list[float] = field(default_factory=list)
    observations: list[Observation] = field(default_factory=list)
    reflections: list[ReflectionRecord] = field(default_factory=list)
    case_records: list[CaseRecord] = field(default_factory=list)
    oracle_records: list[CaseRecord] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Mutation helpers
    # ------------------------------------------------------------------

    def add_case(self, record: CaseRecord) -> None:
        """Append a CaseRecord to the case memory (T1-accessible)."""
        self.case_records.append(record)

    def add_oracle_record(self, record: CaseRecord) -> None:
        """Append a CaseRecord to the oracle store (T4-only access).

        Oracle records carry full resistance values and are never exposed
        to T1.  They are populated at load time from the ORCA3D CSV and
        read exclusively by the T4 oracle tool.
        """
        self.oracle_records.append(record)

    def add_observation(self, obs: Observation) -> None:
        """
        Append an Observation and keep bookkeeping consistent.

        Side-effects
        ------------
        - Adds obs.deadrise_deg to evaluated_angles (no duplicates).
        - Updates current_iteration to the highest seen iteration.
        """
        self.observations.append(obs)
        if obs.deadrise_deg not in self.evaluated_angles:
            self.evaluated_angles.append(obs.deadrise_deg)
        self.current_iteration = max(self.current_iteration, obs.iteration)

    def add_reflection(self, record: ReflectionRecord) -> None:
        """Append a ReflectionRecord."""
        self.reflections.append(record)

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def unevaluated_angles(self) -> list[float]:
        """Return candidate angles that have not yet been evaluated."""
        evaluated_set = set(self.evaluated_angles)
        return [a for a in self.candidate_angles if a not in evaluated_set]

    def best_observation(self) -> Observation | None:
        """
        Return the observation with the lowest resistance.

        Observations where resistance is None are ignored.  Returns None
        if no resistance values have been recorded yet.
        """
        candidates = [o for o in self.observations if o.resistance is not None]
        if not candidates:
            return None
        return min(candidates, key=lambda o: o.resistance)  # type: ignore[arg-type]

    def hydrodynamic_recommendation(self) -> Observation | None:
        """
        Two-stage hydrodynamic design recommendation.

        Stage 1 — resistance optimum:
            β*_R = argmin_{β} R(β)

        Stage 2 — assess β*_R against population thresholds:
            trim_threshold  = mean(|τ|) + std(|τ|)
            heave_threshold = mean(h)   + std(h)

        A candidate is hydrodynamically unacceptable only when BOTH hold:
            |τ(β)| > trim_threshold
             h(β)  > heave_threshold

        If β*_R is acceptable, return it (resistance drives the recommendation).
        Otherwise return the lowest-resistance member of the acceptable set.
        Falls back to β*_R if no acceptable candidates exist.
        Missing trim_deg or heave passes that condition automatically.
        """
        candidates = [o for o in self.observations if o.resistance is not None]
        if not candidates:
            return None

        # Stage 1: resistance optimum
        best_r = min(candidates, key=lambda o: o.resistance)  # type: ignore[arg-type]

        # Population statistics for trim magnitude and heave
        trim_vals  = [abs(o.trim_deg) for o in candidates if o.trim_deg  is not None]
        heave_vals = [o.heave        for o in candidates if o.heave     is not None]

        def _mu_sigma(vals: list) -> tuple:
            if not vals:
                return None, None
            mu    = sum(vals) / len(vals)
            sigma = (sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5
            return mu, sigma

        mu_trim,  sigma_trim  = _mu_sigma(trim_vals)
        mu_heave, sigma_heave = _mu_sigma(heave_vals)
        trim_thr  = (mu_trim  + sigma_trim)  if mu_trim  is not None else None
        heave_thr = (mu_heave + sigma_heave) if mu_heave is not None else None

        def _acceptable(obs: Observation) -> bool:
            """Rejected only when BOTH trim AND heave exceed their thresholds."""
            trim_bad  = (
                trim_thr  is not None
                and obs.trim_deg is not None
                and abs(obs.trim_deg) > trim_thr
            )
            heave_bad = (
                heave_thr is not None
                and obs.heave    is not None
                and obs.heave    > heave_thr
            )
            return not (trim_bad and heave_bad)

        # Stage 2: accept resistance optimum if it already passes
        if _acceptable(best_r):
            return best_r

        # Build acceptable set and return its lowest-resistance member
        acceptable = [o for o in candidates if _acceptable(o)]
        if not acceptable:
            return best_r  # fallback to resistance optimum

        return min(acceptable, key=lambda o: o.resistance)  # type: ignore[arg-type]

    def hydrodynamic_assessment(self) -> dict:
        """
        Return a structured comparison of the resistance optimum and the
        hydrodynamic recommendation.

        Keys
        ----
        resistance_best_deadrise        Deadrise of the resistance-minimising candidate.
        resistance_best_resistance      Resistance at that candidate (N).
        resistance_best_trim            Trim angle at that candidate (deg), or None.
        resistance_best_heave           Heave/sinkage at that candidate (m), or None.
        recommended_deadrise            Deadrise of the hydrodynamic recommendation.
        recommended_resistance          Resistance at the recommendation (N).
        recommended_trim                Trim angle at the recommendation (deg), or None.
        recommended_heave               Heave at the recommendation (m), or None.
        recommendation_changed          True when recommended_deadrise != resistance_best_deadrise.
        trim_threshold                  mean(|τ|) + std(|τ|) across evaluated candidates.
        heave_threshold                 mean(h)   + std(h)   across evaluated candidates.
        resistance_best_unacceptable    True only when BOTH bad_trim AND bad_heave hold
                                        for the resistance optimum (AND condition).
        """
        candidates = [o for o in self.observations if o.resistance is not None]

        trim_vals  = [abs(o.trim_deg) for o in candidates if o.trim_deg is not None]
        heave_vals = [o.heave        for o in candidates if o.heave    is not None]

        def _mu_sigma(vals: list) -> tuple:
            if not vals:
                return None, None
            mu    = sum(vals) / len(vals)
            sigma = (sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5
            return mu, sigma

        mu_trim,  sigma_trim  = _mu_sigma(trim_vals)
        mu_heave, sigma_heave = _mu_sigma(heave_vals)
        trim_thr  = (mu_trim  + sigma_trim)  if mu_trim  is not None else None
        heave_thr = (mu_heave + sigma_heave) if mu_heave is not None else None

        best_r = self.best_observation()
        rec    = self.hydrodynamic_recommendation()

        br_trim_bad  = (
            trim_thr  is not None
            and best_r is not None
            and best_r.trim_deg is not None
            and abs(best_r.trim_deg) > trim_thr
        )
        br_heave_bad = (
            heave_thr is not None
            and best_r is not None
            and best_r.heave is not None
            and best_r.heave > heave_thr
        )
        br_unacceptable = br_trim_bad and br_heave_bad

        rec_deadrise = rec.deadrise_deg if rec else None
        res_deadrise = best_r.deadrise_deg if best_r else None
        recommendation_changed = (
            rec_deadrise is not None
            and res_deadrise is not None
            and abs(rec_deadrise - res_deadrise) > 0.01
        )

        return {
            "resistance_best_deadrise":   res_deadrise,
            "resistance_best_resistance": best_r.resistance if best_r else None,
            "resistance_best_trim":       best_r.trim_deg   if best_r else None,
            "resistance_best_heave":      best_r.heave      if best_r else None,
            "recommended_deadrise":       rec_deadrise,
            "recommended_resistance":     rec.resistance    if rec    else None,
            "recommended_trim":           rec.trim_deg      if rec    else None,
            "recommended_heave":          rec.heave         if rec    else None,
            "recommendation_changed":     recommendation_changed,
            "trim_threshold":             trim_thr,
            "heave_threshold":            heave_thr,
            "resistance_best_unacceptable": br_unacceptable,
        }

    def best_screened_observation(self) -> Observation | None:
        """Backward-compatible alias for hydrodynamic_recommendation()."""
        return self.hydrodynamic_recommendation()

    def summary(self) -> str:
        """
        Short human-readable snapshot of the current search state.

        Example
        -------
        "Iteration 3 | Evaluated: [4°, 10°, 6°] | Best: 4° at 7498 N"

        Used by the agent to quickly perceive the search state before
        deciding its next action.
        """
        evaluated_str = (
            "[" + ", ".join(f"{a}°" for a in self.evaluated_angles) + "]"
            if self.evaluated_angles
            else "[]"
        )
        best = self.best_observation()
        if best is not None:
            best_str = f"{best.deadrise_deg}° at {best.resistance:.0f} N"
        else:
            best_str = "none yet"

        return (
            f"Iteration {self.current_iteration}"
            f" | Evaluated: {evaluated_str}"
            f" | Best: {best_str}"
        )

    def to_dict(self) -> dict:
        """
        Return a fully serialisable dictionary representation.

        Suitable for JSON logging; all nested dataclasses are converted
        recursively to plain dicts.
        """

        def _obs_to_dict(o: Observation) -> dict:
            return {
                "iteration": o.iteration,
                "deadrise_deg": o.deadrise_deg,
                "speed_kn": o.speed_kn,
                "resistance": o.resistance,
                "trim_deg": o.trim_deg,
                "heave": o.heave,
                "tool_name": o.tool_name,
                "status": o.status,
            }

        def _reflection_to_dict(r: ReflectionRecord) -> dict:
            return {
                "iteration": r.iteration,
                "hypothesis": r.hypothesis,
                "trend": r.trend,
                "action_taken": r.action_taken,
                "evidence": list(r.evidence),
            }

        def _case_to_dict(c: CaseRecord) -> dict:
            return {
                "case_id": c.case_id,
                "source": c.source,
                "deadrise_deg": c.deadrise_deg,
                "speed_kn": c.speed_kn,
                "resistance": c.resistance,
                "trim_deg": c.trim_deg,
                "heave": c.heave,
                "metadata": dict(c.metadata),
            }

        return {
            "design_brief": self.design_brief,
            "candidate_angles": list(self.candidate_angles),
            "current_iteration": self.current_iteration,
            "evaluated_angles": list(self.evaluated_angles),
            "observations": [_obs_to_dict(o) for o in self.observations],
            "reflections": [_reflection_to_dict(r) for r in self.reflections],
            "case_records": [_case_to_dict(c) for c in self.case_records],
            "oracle_records": [_case_to_dict(c) for c in self.oracle_records],
        }
