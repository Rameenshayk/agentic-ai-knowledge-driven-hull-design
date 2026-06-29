"""
tools/t5_reflection.py — deterministic reflection tool for the planing hull agent.

After each ORCA3D resistance evaluation the agent calls this tool to produce a
structured, rule-based ReflectionRecord that summarises what was learned.  The
record is stored in SharedState and later read by the LLM as compact episodic
context.

This module is entirely deterministic.  It does not call any LLM or generate
free-form AI reasoning.

Output field naming convention
------------------------------
Internal dataclass field  →  tool output key
────────────────────────────────────────────
observation.resistance    →  resistance_N   (in "best" dict)
(all other fields kept as-is)
"""

from __future__ import annotations

from planing_hull_agent.state import Observation, ReflectionRecord, SharedState

_TOOL_NAME = "t5_reflection"


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _previous_valid_resistance(
    state: SharedState,
    latest_obs: Observation,
) -> float | None:
    """
    Return the resistance of the most recent observation before *latest_obs*
    whose resistance is not None.

    If *latest_obs* is the last element of ``state.observations`` it is
    excluded from the search (we look at everything before it).  If it is
    not present in ``state.observations`` at all (i.e. it was passed as an
    explicit argument that hasn't been added yet), we scan the full list.
    """
    obs_list = state.observations

    # Determine the slice of observations to search through.
    # If latest_obs is in the list, look only at elements before it.
    if obs_list and obs_list[-1] is latest_obs:
        candidates = obs_list[:-1]
    else:
        # Explicit observation not yet in state — compare against all stored.
        candidates = list(obs_list)

    # Walk backwards to find the most recent valid resistance.
    for obs in reversed(candidates):
        if obs.resistance is not None:
            return obs.resistance
    return None


def _build_trend(prev_resistance: float | None, current_resistance: float) -> str:
    """Return a deterministic trend string."""
    if prev_resistance is None:
        return "insufficient history to determine trend"
    if current_resistance < prev_resistance:
        return "resistance decreased compared with previous evaluation"
    if current_resistance > prev_resistance:
        return "resistance increased compared with previous evaluation"
    return "resistance unchanged compared with previous evaluation"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def reflect(
    state: SharedState,
    *,
    observation: Observation | None = None,
    action_taken: str = "",
) -> dict:
    """
    Produce a deterministic ReflectionRecord from the latest ORCA3D observation.

    Parameters
    ----------
    state : SharedState
        The agent's shared blackboard.  The new ReflectionRecord is written
        here via ``state.add_reflection()``.
    observation : Observation | None
        The observation to reflect on.  When None the most recent entry in
        ``state.observations`` is used.
    action_taken : str
        Short description of the action the agent took (e.g. the name of the
        next tool it plans to call).  Recorded in evidence when non-empty.

    Returns
    -------
    dict
        ``status: "ok"`` with the reflection and best-so-far summary,
        ``status: "empty"`` when no observation is available,
        ``status: "error"`` when the observation has no resistance value.
    """

    # ------------------------------------------------------------------
    # 1. Resolve observation
    # ------------------------------------------------------------------
    obs: Observation | None = observation
    if obs is None:
        obs = state.observations[-1] if state.observations else None

    if obs is None:
        return {
            "status": "empty",
            "tool_name": _TOOL_NAME,
            "message": "No observation available for reflection.",
        }

    # ------------------------------------------------------------------
    # 2. Validate — resistance must be present
    # ------------------------------------------------------------------
    if obs.resistance is None:
        return {
            "status": "error",
            "tool_name": _TOOL_NAME,
            "message": "Observation has no resistance value.",
        }

    # ------------------------------------------------------------------
    # 3. Best observation so far
    # ------------------------------------------------------------------
    best = state.best_observation()
    # best is at minimum the obs itself if it has been added to state;
    # if obs was passed explicitly and not yet in state it might be None.
    # In that case treat obs as the provisional best for hypothesis building.
    effective_best = best if best is not None else obs

    # ------------------------------------------------------------------
    # 4. Hypothesis
    # ------------------------------------------------------------------
    if obs.resistance <= effective_best.resistance:  # type: ignore[operator]
        hypothesis = "Current evaluation is the best resistance observed so far."
    else:
        hypothesis = (
            "Current evaluation does not improve upon the best observed resistance."
        )

    # ------------------------------------------------------------------
    # 5. Trend
    # ------------------------------------------------------------------
    prev_resistance = _previous_valid_resistance(state, obs)
    trend = _build_trend(prev_resistance, obs.resistance)

    # ------------------------------------------------------------------
    # 6. Evidence
    # ------------------------------------------------------------------
    evidence: list[str] = [
        f"latest: deadrise={obs.deadrise_deg} deg resistance={obs.resistance:.0f} N",
        f"best: deadrise={effective_best.deadrise_deg} deg "
        f"resistance={effective_best.resistance:.0f} N",  # type: ignore[str-format]
    ]
    if action_taken:
        evidence.append(f"action: {action_taken}")

    # ------------------------------------------------------------------
    # 7. Store ReflectionRecord
    # ------------------------------------------------------------------
    record = ReflectionRecord(
        iteration=obs.iteration,
        hypothesis=hypothesis,
        trend=trend,
        action_taken=action_taken,
        evidence=evidence,
    )
    state.add_reflection(record)

    # ------------------------------------------------------------------
    # 8. Return
    # ------------------------------------------------------------------
    return {
        "status": "ok",
        "tool_name": _TOOL_NAME,
        "reflection": {
            "iteration":    record.iteration,
            "hypothesis":   record.hypothesis,
            "trend":        record.trend,
            "action_taken": record.action_taken,
            "evidence":     list(record.evidence),
        },
        "best": {
            "deadrise_deg": effective_best.deadrise_deg,
            "speed_kn":     effective_best.speed_kn,
            "resistance_N": effective_best.resistance,
        },
    }
