"""
agent/runtime.py — Deterministic execution runtime for the planing hull agent.

Orchestrates the optimisation loop:
    ask policy → dispatch tool → record step → repeat.

The runtime does NOT mutate state directly — tools do that internally via the
registry.  Exceptions from ``registry.dispatch`` are not caught; they propagate
to the caller unchanged.

No LLM calls; no ollama; no async.  Fully deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from planing_hull_agent.agent.policy import DeterministicPolicy, PolicyDecision
from planing_hull_agent.agent.registry import ToolRegistry
from planing_hull_agent.state import SharedState


# ---------------------------------------------------------------------------
# Step and result records
# ---------------------------------------------------------------------------

@dataclass
class RuntimeStep:
    """Record of a single tool execution within a run."""

    step_index:              int    # zero-based index of this step in the run
    tool_name:               str    # name of the tool that was called
    args:                    dict   # arguments that were passed to the tool
    result_status:           str    # value of result["status"], or "unknown" if absent
    reason:                  str    # policy's reason for choosing this tool
    episodic_memory_excerpt: str  = ""  # episodic summary injected into the LLM prompt for this step; empty for non-LLM steps
    result_payload:          dict = field(default_factory=dict)  # full tool return dict


@dataclass
class RuntimeResult:
    """Summary of a complete optimisation run."""

    status:             str               # "complete", "error", "max_steps", or "early_stop"
    steps:              list[RuntimeStep]
    total_steps:        int               # always equals len(steps)
    termination_reason: str


# ---------------------------------------------------------------------------
# Local-confidence stopping rule
# ---------------------------------------------------------------------------

_MIN_ORACLE_EVALS: int = 3        # guard 1: minimum T4 evaluations (best + both neighbours)
_PROMISING_HALF_WINDOW: int = 2   # utility: ±N candidate-list steps from best
_T3_MATCH_TOL_DEG: float = 0.5   # guard 4: BO suggestion within this tolerance counts as T3 support


def _neighbours_of_best(
    best_deg: float,
    sorted_candidates: list[float],
) -> tuple[float | None, float | None]:
    """Return (left, right) immediate neighbours of *best_deg* in the sorted list.

    Returns (None, None) if *best_deg* is not present in the list.
    """
    try:
        idx = sorted_candidates.index(best_deg)
    except ValueError:
        return None, None
    left  = sorted_candidates[idx - 1] if idx > 0                          else None
    right = sorted_candidates[idx + 1] if idx < len(sorted_candidates) - 1 else None
    return left, right


def _promising_region(
    best_deg: float,
    sorted_candidates: list[float],
    half_window: int = _PROMISING_HALF_WINDOW,
) -> set[float]:
    """Candidates within *half_window* steps of *best_deg* in the sorted list."""
    try:
        idx = sorted_candidates.index(best_deg)
    except ValueError:
        return set()
    lo = max(0, idx - half_window)
    hi = min(len(sorted_candidates) - 1, idx + half_window)
    return set(sorted_candidates[lo : hi + 1])


def _obs_at(angle: float, state: SharedState) -> "Observation | None":
    """Return the observation with the lowest resistance recorded at *angle*."""
    matches = [
        o for o in state.observations
        if o.deadrise_deg == angle and o.resistance is not None
    ]
    return min(matches, key=lambda o: o.resistance) if matches else None  # type: ignore[arg-type]


def _local_confidence_can_stop(
    *,
    oracle_eval_count: int,
    consecutive_non_improving: int,
    patience: int,
    state: SharedState,
    last_bo_suggestion: float | None,
) -> tuple[bool, str]:
    """
    Check the four-guard local-confidence stopping rule.

    Returns ``(can_stop, message)`` where *message* is the termination
    reason when *can_stop* is True, or a description of the blocking guard
    when *can_stop* is False.

    Guards (all four must pass before early stopping is allowed):

    1. At least ``_MIN_ORACLE_EVALS`` successful T4 evaluations completed.
    2. *Bracketing*: both immediate neighbours of the best observed deadrise
       angle have been evaluated AND both have strictly higher resistance than
       the best (confirming a local minimum).  At a boundary angle only the
       one existing neighbour is required.
    3. No improvement for ``patience`` consecutive T4 evaluations.
    4. The most-recent T3 (BO) suggestion does not point to any remaining
       unevaluated candidate.  T1 case proximity alone is not sufficient to
       extend the search — multi-tool consensus is required, and T3 is the
       decisive signal.
    """
    # Guard 1 — minimum evaluations
    if oracle_eval_count < _MIN_ORACLE_EVALS:
        return False, (
            f"fewer than {_MIN_ORACLE_EVALS} oracle evaluations "
            f"({oracle_eval_count} so far)"
        )

    # Guard 3 — patience exhausted (checked before state queries for efficiency)
    if consecutive_non_improving < patience:
        return False, (
            f"only {consecutive_non_improving} non-improving evaluations "
            f"(patience = {patience})"
        )

    best = state.best_observation()
    if best is None:
        return False, "no best observation available"

    sorted_candidates = sorted(state.candidate_angles)
    unevaluated: set[float] = set(state.unevaluated_angles())

    # Guard 2 — bracketing: neighbours evaluated and both strictly worse
    left, right = _neighbours_of_best(best.deadrise_deg, sorted_candidates)

    if left is not None:
        if left in unevaluated:
            return False, (
                f"left neighbour {left}° of best ({best.deadrise_deg}°) "
                f"not yet evaluated"
            )
        left_obs = _obs_at(left, state)
        if left_obs is None or left_obs.resistance <= best.resistance:
            return False, (
                f"left neighbour {left}° is not worse than best "
                f"{best.deadrise_deg}° — local minimum not bracketed"
            )

    if right is not None:
        if right in unevaluated:
            return False, (
                f"right neighbour {right}° of best ({best.deadrise_deg}°) "
                f"not yet evaluated"
            )
        right_obs = _obs_at(right, state)
        if right_obs is None or right_obs.resistance <= best.resistance:
            return False, (
                f"right neighbour {right}° is not worse than best "
                f"{best.deadrise_deg}° — local minimum not bracketed"
            )

    # Guard 4 — T3-driven extension only: stop unless BO suggests an unevaluated candidate.
    # T1 proximity alone is a weak, non-monotonic prior and is intentionally excluded.
    if last_bo_suggestion is not None:
        for c in unevaluated:
            if abs(last_bo_suggestion - c) <= _T3_MATCH_TOL_DEG:
                return False, (
                    f"T3 suggests unevaluated {c}° "
                    f"(BO at {last_bo_suggestion}°) — allowing one more exploration"
                )

    return True, (
        f"local-confidence stopping: best at {best.deadrise_deg}° is bracketed, "
        f"no improvement for {patience} consecutive evaluations, "
        f"no T3-supported unevaluated candidates remain"
    )


# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------

class DeterministicRuntime:
    """
    Deterministic execution runtime.

    Runs the policy–dispatch loop until one of four conditions:

    * The policy returns a blank ``tool_name``              → ``"complete"``
    * A dispatched tool returns status ``"error"``          → ``"error"``
    * ``max_steps`` iterations are exhausted                → ``"max_steps"``
    * The local-confidence stopping rule fires              → ``"early_stop"``

    The local-confidence stopping rule is active when
    ``registry.config.early_stop_patience`` is not ``None``.  It fires only
    when ALL of the following hold simultaneously:

    1. At least 3 successful T4 evaluations have been made (the minimum
       needed to bracket a local minimum: best + both neighbours).
    2. *Bracketing*: both immediate neighbours of the current best observed
       deadrise angle have been evaluated and both have strictly higher
       resistance (confirming a local minimum).  At a boundary angle only
       the one existing neighbour is required.
    3. No improvement has occurred for ``early_stop_patience`` consecutive
       successful T4 evaluations.
    4. The most-recent T3 (BO) suggestion does not point to any remaining
       unevaluated candidate.  T1 proximity alone is intentionally excluded —
       its weak non-monotonic prior should not extend the search.

    ``--early-stop-patience`` therefore acts as a necessary but not sufficient
    condition for termination: patience alone cannot stop the run before the
    local minimum is bracketed.

    Only successful T4 evaluations (``tool_name == "t4_orca3d_oracle"``
    and ``result_status == "ok"``) participate in oracle-count and patience
    tracking; reflections and other tool calls are ignored.  An evaluation
    *improves* when its resistance is strictly less than the current best.
    An improvement resets the patience counter to zero.
    """

    def __init__(
        self,
        *,
        registry:  ToolRegistry,
        policy:    DeterministicPolicy,
        max_steps: int = 100,
    ) -> None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self.registry  = registry
        self.policy    = policy
        self.max_steps = max_steps

    # ------------------------------------------------------------------
    # Main API
    # ------------------------------------------------------------------

    def run(self) -> RuntimeResult:
        """
        Execute the optimisation loop and return a ``RuntimeResult``.

        Exceptions raised inside ``registry.dispatch`` are **not** caught —
        they propagate directly to the caller.
        """
        history: list[RuntimeStep] = []

        # Local-confidence stopping state
        patience: int | None = self.registry.config.early_stop_patience
        best_resistance: float | None = None
        consecutive_non_improving: int = 0
        oracle_eval_count: int = 0
        last_bo_suggestion: float | None = None

        for step_idx in range(self.max_steps):

            decision: PolicyDecision = self.policy.next_action(self.registry)

            # Termination signal from policy
            if decision.tool_name == "":
                return RuntimeResult(
                    status             = "complete",
                    steps              = history,
                    total_steps        = len(history),
                    termination_reason = decision.reason,
                )

            # Execute the tool — exceptions propagate; not caught here.
            result = self.registry.dispatch(decision.tool_name, decision.args)

            history.append(RuntimeStep(
                step_index              = step_idx,
                tool_name               = decision.tool_name,
                args                    = decision.args,
                result_status           = result.get("status", "unknown"),
                reason                  = decision.reason,
                episodic_memory_excerpt = decision.episodic_memory_excerpt,
                result_payload          = dict(result),
            ))

            if result.get("status") == "error":
                return RuntimeResult(
                    status             = "error",
                    steps              = history,
                    total_steps        = len(history),
                    termination_reason = f"Tool returned error: {decision.tool_name}",
                )

            # Cache the most recent T3 BO suggestion for guard 4.
            if (
                decision.tool_name == "t3_bo_assistant"
                and result.get("status") == "ok"
            ):
                suggestion = result.get("suggestion")
                if isinstance(suggestion, dict):
                    bo_deg = suggestion.get("deadrise_deg")
                    if isinstance(bo_deg, (int, float)):
                        last_bo_suggestion = float(bo_deg)

            # Local-confidence stopping — only on successful T4 evaluations.
            if (
                patience is not None
                and decision.tool_name == "t4_orca3d_oracle"
                and result.get("status") == "ok"
            ):
                oracle_eval_count += 1
                observations = self.registry.state.observations
                if observations:
                    resistance = observations[-1].resistance
                    if best_resistance is None or resistance < best_resistance:
                        best_resistance = resistance
                        consecutive_non_improving = 0
                    else:
                        consecutive_non_improving += 1

                    can_stop, reason = _local_confidence_can_stop(
                        oracle_eval_count          = oracle_eval_count,
                        consecutive_non_improving  = consecutive_non_improving,
                        patience                   = patience,
                        state                      = self.registry.state,
                        last_bo_suggestion         = last_bo_suggestion,
                    )
                    if can_stop:
                        return RuntimeResult(
                            status             = "early_stop",
                            steps              = history,
                            total_steps        = len(history),
                            termination_reason = reason,
                        )

        # Loop exhausted without policy signalling completion
        return RuntimeResult(
            status             = "max_steps",
            steps              = history,
            total_steps        = len(history),
            termination_reason = "Maximum step count reached.",
        )
