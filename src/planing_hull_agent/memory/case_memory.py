"""
memory/case_memory.py — case-based retrieval memory for the planing hull agent.

Stores CaseRecord entries and supports nearest-neighbour lookup by
(deadrise_deg, speed_kn) so the LLM agent can retrieve historically
similar ORCA3D resistance evaluations before deciding its next action.

Standard library only; no external dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from planing_hull_agent.state import CaseRecord


@dataclass
class CaseMemory:
    """
    In-memory store of CaseRecord entries with similarity-based retrieval.

    The agent uses find_similar() to ground its reasoning in prior
    ORCA3D resistance evaluations before issuing a new query.
    """

    records: list[CaseRecord] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Mutation helpers
    # ------------------------------------------------------------------

    def add(self, record: CaseRecord) -> None:
        """Append a single CaseRecord."""
        self.records.append(record)

    def extend(self, records: list[CaseRecord]) -> None:
        """Append multiple CaseRecords at once."""
        self.records.extend(records)

    # ------------------------------------------------------------------
    # Lookup helpers
    # ------------------------------------------------------------------

    def by_case_id(self, case_id: str) -> CaseRecord | None:
        """Return the first record matching *case_id*, or None."""
        for record in self.records:
            if record.case_id == case_id:
                return record
        return None

    def find_similar(
        self,
        deadrise_deg: float,
        speed_kn: float | None = None,
        k: int = 3,
        speed_weight: float = 0.25,
    ) -> list[tuple[CaseRecord, float]]:
        """
        Return the *k* nearest CaseRecords sorted by distance ascending.

        Distance metric
        ---------------
        speed_kn is None:
            distance = |record.deadrise_deg - deadrise_deg|

        speed_kn is provided:
            distance = sqrt(
                (record.deadrise_deg - deadrise_deg)^2
                + speed_weight * (record.speed_kn - speed_kn)^2
            )

        Parameters
        ----------
        deadrise_deg : float
            Query deadrise angle in degrees.
        speed_kn : float | None
            Query speed in knots.  When None, only deadrise distance is used.
        k : int
            Number of nearest neighbours to return.  Returns [] when k <= 0.
        speed_weight : float
            Scaling factor applied to the speed component of the distance.

        Returns
        -------
        list of (CaseRecord, distance) pairs, shortest distance first.
        """
        if k <= 0:
            return []

        scored: list[tuple[CaseRecord, float]] = []
        for record in self.records:
            if speed_kn is None:
                dist = abs(record.deadrise_deg - deadrise_deg)
            else:
                dist = math.sqrt(
                    (record.deadrise_deg - deadrise_deg) ** 2
                    + speed_weight * (record.speed_kn - speed_kn) ** 2
                )
            scored.append((record, dist))

        scored.sort(key=lambda pair: pair[1])
        return scored[:k]

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Return a JSON-serialisable dictionary representation."""
        return {
            "records": [
                {
                    "case_id": r.case_id,
                    "source": r.source,
                    "deadrise_deg": r.deadrise_deg,
                    "speed_kn": r.speed_kn,
                    "resistance": r.resistance,
                    "trim_deg": r.trim_deg,
                    "heave": r.heave,
                    "metadata": dict(r.metadata),
                }
                for r in self.records
            ]
        }
