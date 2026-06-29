"""
agent/llm_policy.py — LLM-style policy scaffold for the planing hull agent.

Mimics the reasoning loop a language-model supervisor would perform:
consult retrieved analogues (T1), cross-check with a physics model (T2),
ask the Bayesian optimiser for a recommendation (T3), then evaluate the
chosen angle with the ORCA3D oracle (T4) and reflect on the result (T5).

The reasoning layer is deterministic for now.  It will be replaced by a
real LLM client once the architecture is validated end-to-end.

No LLM calls; no ollama; no async.  Fully deterministic.
"""

from __future__ import annotations

from planing_hull_agent.state import SharedState
from planing_hull_agent.agent.policy import PolicyDecision

# ToolRegistry is used only for type hints — imported lazily to avoid
# circular imports in some test configurations.
from typing import TYPE_CHECKING
if TYPE_CHECKING:  # pragma: no cover
    from planing_hull_agent.agent.registry import ToolRegistry


class LLMStylePolicy:
    """
    LLM-style policy scaffold for planing hull deadrise optimisation.

    Every T4 decision is preceded by three internal consultations:

      1. T1 (case retrieval)  — find the analogue closest to the current
         best or the median unevaluated angle.
      2. T2 (Savitsky model)  — compute a physics-based resistance estimate
         for the T1 nearest angle (skipped when hull geometry is absent).
      3. T3 (BO assistant)    — request a UCB-optimal candidate angle.

    The final candidate angle is chosen by:
      - Prefer the T3 BO suggestion when available.
      - Fall back to the T1 nearest-case angle when T3 is unavailable.
      - Terminate (blank tool_name) when neither can provide an angle.

    The reason string always records what T1 found, what T2 estimated,
    what T3 recommended, and why the chosen path was taken.

    External PolicyDecision tool names are exclusively:
      "t4_orca3d_oracle"  — evaluate a candidate angle
      "t5_reflection"     — reflect after each evaluation
      ""                  — terminate

    T1, T2, and T3 are never surfaced as outer decisions.

    Early stopping is handled by DeterministicRuntime via
    RegistryConfig.early_stop_patience — this policy is oblivious to it
    and works identically regardless of whether early stopping is enabled.
    """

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
                tool_name = "",
                args      = {},
                reason    = "Search space exhausted.",
            )

        # Rule 2 — Reflection needed after evaluation ---------------------
        if state.observations:
            latest_iter    = state.observations[-1].iteration
            has_reflection = any(
                r.iteration == latest_iter for r in state.reflections
            )
            if not has_reflection:
                return PolicyDecision(
                    tool_name = "t5_reflection",
                    args      = {"action_taken": "Evaluated deadrise candidate."},
                    reason    = (
                        "Reflect on newly acquired observation before continuing."
                    ),
                )

        # Rule 3 — T1/T2/T3-informed T4 decision (cold start and steady state)
        return self._informed_t4_decision(registry, speed_kn, state)

    def is_complete(self, state: SharedState) -> bool:
        """Return True when all candidate angles have been evaluated."""
        return len(state.unevaluated_angles()) == 0

    # ------------------------------------------------------------------
    # Internal reasoning helpers
    # ------------------------------------------------------------------

    def _informed_t4_decision(
        self,
        registry: "ToolRegistry",
        speed_kn: float,
        state:    SharedState,
    ) -> PolicyDecision:
        """
        Call T1, T2, and T3 internally and synthesise a T4 decision.

        Each internal result contributes to the reason string so the
        decision remains fully auditable.
        """
        # ── T1: retrieve nearest analogous case ─────────────────────────────
        ref_angle = self._reference_angle(state)
        t1_result = registry.dispatch(
            "t1_case_retrieval",
            {"deadrise_deg": ref_angle, "speed_kn": speed_kn, "k": 1},
        )
        t1_angle:      float | None = None
        t1_resistance: float | None = None
        if t1_result.get("status") == "ok":
            matches = t1_result.get("matches") or []
            if matches:
                t1_angle      = matches[0].get("deadrise_deg")
                t1_resistance = matches[0].get("resistance_N")

        # ── T2: Savitsky physics estimate for the T1 nearest angle ───────────
        t2_resistance: float | None = None
        design = getattr(registry.config, "design", None)
        if design is not None and t1_angle is not None:
            t2_result = registry.dispatch("t2_savitsky", {
                "deadrise_deg":    t1_angle,
                "speed_kn":        speed_kn,
                "displacement_kg": design.displacement_kg,
                "beam_m":          design.beam_m,
                "rho_kg_m3":       design.rho_kg_m3,
            })
            if t2_result.get("status") == "ok":
                t2_resistance = t2_result.get("resistance_N")

        # ── T3: Bayesian Optimisation recommendation ─────────────────────────
        bo_args: dict = {"speed_kn": speed_kn}
        prior_fn = registry.make_prior_fn()
        if prior_fn is not None:
            bo_args["prior_mean_fn"] = prior_fn

        t3_result = registry.dispatch("t3_bo_assistant", bo_args)
        bo_angle: float | None = None
        if t3_result.get("status") == "ok":
            suggestion = t3_result.get("suggestion") or {}
            bo_angle = suggestion.get("deadrise_deg")

        # ── Decision rule ─────────────────────────────────────────────────────
        if bo_angle is not None:
            candidate   = bo_angle
            choice_note = (
                f"Following BO suggestion ({bo_angle:.1f}°); "
                "acquisition score favours this unexplored region."
            )
        elif t1_angle is not None:
            candidate   = t1_angle
            choice_note = (
                f"T3 BO unavailable; falling back to T1 nearest case ({t1_angle:.1f}°)."
            )
        else:
            return PolicyDecision(
                tool_name = "",
                args      = {},
                reason    = (
                    "Neither T3 BO nor T1 case retrieval returned a valid angle; "
                    "cannot continue."
                ),
            )

        # ── Reason string ──────────────────────────────────────────────────────
        reason_parts: list[str] = []

        # T1 contribution
        if t1_angle is not None:
            t1_note = f"T1 retrieval: nearest case at {t1_angle:.1f}°"
            if t1_resistance is not None:
                t1_note += f" (resistance={t1_resistance:.0f} N)"
        else:
            t1_note = "T1 retrieval: no cases found"
        reason_parts.append(t1_note)

        # T2 contribution
        if t2_resistance is not None:
            reason_parts.append(
                f"T2 Savitsky: estimated resistance at {t1_angle:.1f}° = {t2_resistance:.0f} N"
            )
        else:
            reason_parts.append(
                "T2 Savitsky: no estimate (design not configured or T1 retrieval failed)"
            )

        # T3 contribution
        if bo_angle is not None:
            reason_parts.append(f"T3 BO: suggested {bo_angle:.1f}°")
        else:
            reason_parts.append("T3 BO: no suggestion available")

        # Decision justification
        reason_parts.append(choice_note)

        reason = "; ".join(reason_parts) + "."

        return PolicyDecision(
            tool_name = "t4_orca3d_oracle",
            args      = {"deadrise_deg": candidate, "speed_kn": speed_kn},
            reason    = reason,
        )

    def _reference_angle(self, state: SharedState) -> float:
        """
        Choose a reference angle for the T1 nearest-case lookup.

        Returns the best observed deadrise when observations exist,
        or the median unevaluated candidate otherwise (cold start).
        """
        if state.observations:
            best = state.best_observation()
            if best is not None:
                return best.deadrise_deg
        unevaluated = state.unevaluated_angles()
        if unevaluated:
            return unevaluated[len(unevaluated) // 2]
        return 0.0
