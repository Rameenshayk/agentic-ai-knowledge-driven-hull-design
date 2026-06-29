"""
agent/policy.py — Deterministic baseline policy for planing hull optimisation.

Selects the next tool to call based on the current search state alone.
No LLM calls; no randomness; fully deterministic given a fixed SharedState.

Purpose
-------
1. Baseline for comparison against the future LLM policy.
2. Deterministic simulator for evaluation and debugging.
3. Produces optimisation results immediately, before the LLM runtime exists.

The policy does *not* execute tools directly — it only decides which tool
to call next and passes that decision to the runtime.  T3 (BO assistant)
is the one exception: it is always dispatched *inside* next_action so that
the external PolicyDecision tool name is always t4_orca3d_oracle (or
t5_reflection, or the empty string for termination).

This design eliminates the cold-start asymmetry that would arise if T3
were returned as an external decision: T3 only produces a suggestion and
does not mutate state, so the loop would stall with no observations
indefinitely.  By inlining the T3 call, the policy works identically for
empty state (cold start) and populated state (steady state).
"""

from __future__ import annotations

from dataclasses import dataclass

from planing_hull_agent.state import SharedState
from planing_hull_agent.agent.registry import ToolRegistry


# ---------------------------------------------------------------------------
# Decision record
# ---------------------------------------------------------------------------

@dataclass
class PolicyDecision:
    """A single decision produced by the policy."""

    tool_name: str   # empty string signals termination
    args: dict       # keyword arguments to pass to the tool
    reason: str      # human-readable explanation of why this tool was chosen
    episodic_memory_excerpt: str = ""  # summarize_recent(n=3) snapshot at decision time; empty for non-LLM policies


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------

class DeterministicPolicy:
    """
    Rule-based deterministic policy.

    Rules (evaluated in this order)
    --------------------------------
    Rule 1  Search complete           → signal termination (blank tool_name)
    Rule 2  Latest observation lacks a reflection → t5_reflection
    Rule 3  Otherwise (cold start OR steady state)
                                      → dispatch T3 internally,
                                        return t4_orca3d_oracle externally

    Key invariant: t3_bo_assistant is NEVER the tool_name of an external
    PolicyDecision.  T3 is always called inside next_action; the runtime
    only ever sees t4_orca3d_oracle, t5_reflection, or "" as outer decisions.

    Rule 3 handles the cold-start case (no observations yet) and the
    steady-state case (obs + reflection present) identically because T3
    (scikit-learn Gaussian Process) handles n_train == 0 correctly —
    it falls back to the prior mean function or uniform acquisition.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def next_action(self, registry: ToolRegistry) -> PolicyDecision:
        """
        Return the next PolicyDecision based on the current search state.

        Parameters
        ----------
        registry : ToolRegistry
            Provides shared state (``registry.state``), runtime config
            (``registry.config``), and tool dispatch (``registry.dispatch``).
        """
        state    = registry.state
        speed_kn = registry.config.speed_kn

        # Rule 1 — Search complete -----------------------------------------
        if not state.unevaluated_angles():
            return PolicyDecision(
                tool_name="",
                args={},
                reason="Search space exhausted.",
            )

        # Rule 2 — Reflection after evaluation -----------------------------
        # Only fires when at least one observation exists and the latest one
        # has no matching reflection.
        if state.observations:
            latest_iter    = state.observations[-1].iteration
            has_reflection = any(r.iteration == latest_iter for r in state.reflections)
            if not has_reflection:
                return PolicyDecision(
                    tool_name="t5_reflection",
                    args={"action_taken": "Evaluated deadrise candidate."},
                    reason="Summarise newly acquired information.",
                )

        # Rule 3 — BO recommends a candidate (cold start and steady state) --
        # T3 is dispatched *internally* here; the runtime never sees it as an
        # outer decision.  Inject the Savitsky prior when hull geometry is
        # available in the registry config.
        bo_args: dict = {"speed_kn": speed_kn}
        prior_fn = registry.make_prior_fn()
        if prior_fn is not None:
            bo_args["prior_mean_fn"] = prior_fn

        response = registry.dispatch("t3_bo_assistant", bo_args)
        if response.get("status") == "ok":
            candidate = response["suggestion"]["deadrise_deg"]
            return PolicyDecision(
                tool_name="t4_orca3d_oracle",
                args={
                    "deadrise_deg": candidate,
                    "speed_kn":     speed_kn,
                },
                reason="Evaluate BO-suggested candidate.",
            )

        # Fallback — T3 returned a non-ok status (e.g. all candidates tried).
        return PolicyDecision(
            tool_name="",
            args={},
            reason="T3 failed: " + response.get("message", "unknown error"),
        )

    def is_complete(self, state: SharedState) -> bool:
        """Return True when all candidate angles have been evaluated."""
        return len(state.unevaluated_angles()) == 0
