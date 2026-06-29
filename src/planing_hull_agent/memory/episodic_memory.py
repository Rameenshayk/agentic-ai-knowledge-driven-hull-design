"""
memory/episodic_memory.py — episodic memory for the planing hull agent.

Stores a chronological log of Observations (ORCA3D resistance evaluations)
and ReflectionRecords (agent reasoning snapshots).  The LLM agent reads
summarize_recent() as compact context before deciding its next action.

Standard library only; no external dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from planing_hull_agent.state import Observation, ReflectionRecord


@dataclass
class EpisodicMemory:
    """
    Chronological log of observations and agent reflections.

    Entries are stored in insertion order.  All retrieval methods return
    items in that same order (oldest first) unless noted otherwise.
    """

    reflections: list[ReflectionRecord] = field(default_factory=list)
    observations: list[Observation] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Mutation helpers
    # ------------------------------------------------------------------

    def add_reflection(self, record: ReflectionRecord) -> None:
        """Append a ReflectionRecord to the episodic log."""
        self.reflections.append(record)

    def add_observation(self, obs: Observation) -> None:
        """Append an Observation to the episodic log."""
        self.observations.append(obs)

    # ------------------------------------------------------------------
    # Latest-entry queries
    # ------------------------------------------------------------------

    def latest_reflection(self) -> ReflectionRecord | None:
        """Return the most recently added ReflectionRecord, or None."""
        return self.reflections[-1] if self.reflections else None

    def latest_observation(self) -> Observation | None:
        """Return the most recently added Observation, or None."""
        return self.observations[-1] if self.observations else None

    # ------------------------------------------------------------------
    # Iteration-scoped queries
    # ------------------------------------------------------------------

    def reflections_for_iteration(self, iteration: int) -> list[ReflectionRecord]:
        """Return all reflections whose iteration field matches *iteration*."""
        return [r for r in self.reflections if r.iteration == iteration]

    def observations_for_iteration(self, iteration: int) -> list[Observation]:
        """Return all observations whose iteration field matches *iteration*."""
        return [o for o in self.observations if o.iteration == iteration]

    # ------------------------------------------------------------------
    # Summary for LLM context
    # ------------------------------------------------------------------

    def summarize_recent(self, n: int = 3) -> str:
        """
        Return a compact, human-readable summary of the last *n* observations
        and the last *n* reflections.

        Used by the LLM agent as a concise episodic context string before
        deciding its next action.  Returns a fixed sentinel when no memory
        has been recorded yet.

        Format example
        --------------
        Recent observations (last 2):
          [iter 2] β=6.0°, v=25.0 kn → R=7800 N (ok)
          [iter 3] β=10.0°, v=25.0 kn → R=None N (ok)
        Recent reflections (last 1):
          [iter 2] hypothesis: lower deadrise reduces wetted area | trend: decreasing
        """
        _SENTINEL = "No episodic memory recorded yet."

        if not self.observations and not self.reflections:
            return _SENTINEL

        lines: list[str] = []

        recent_obs = self.observations[-n:] if n > 0 else []
        if recent_obs:
            lines.append(f"Recent observations (last {len(recent_obs)}):")
            for obs in recent_obs:
                r_str = f"{obs.resistance:.0f}" if obs.resistance is not None else "None"
                lines.append(
                    f"  [iter {obs.iteration}] β={obs.deadrise_deg}°,"
                    f" v={obs.speed_kn} kn → R={r_str} N ({obs.status})"
                )

        recent_refs = self.reflections[-n:] if n > 0 else []
        if recent_refs:
            lines.append(f"Recent reflections (last {len(recent_refs)}):")
            for ref in recent_refs:
                lines.append(
                    f"  [iter {ref.iteration}] hypothesis: {ref.hypothesis}"
                    f" | trend: {ref.trend}"
                )

        # n=0 (or any value that yields nothing to show) → fall back to sentinel
        return "\n".join(lines) if lines else _SENTINEL

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Return a JSON-serialisable dictionary representation."""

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

        return {
            "observations": [_obs_to_dict(o) for o in self.observations],
            "reflections": [_reflection_to_dict(r) for r in self.reflections],
        }
