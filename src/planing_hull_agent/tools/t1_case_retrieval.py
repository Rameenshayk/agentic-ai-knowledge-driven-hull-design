"""
tools/t1_case_retrieval.py — structured case retrieval tool.

Allows the LLM agent to retrieve similar prior hull designs from memory
before deciding which deadrise angle to evaluate next.  Similarity is
computed by CaseMemory.find_similar() using a configurable (deadrise, speed)
distance metric.

Standard library only; no external dependencies, no LLM calls.

Output field naming convention
------------------------------
CaseRecord internal field  →  tool output key
─────────────────────────────────────────────
resistance                 →  resistance_N
heave                      →  heave_m
(all other fields kept as-is)
"""

from __future__ import annotations

from planing_hull_agent.memory.case_memory import CaseMemory
from planing_hull_agent.state import SharedState

_TOOL_NAME = "t1_case_retrieval"


def retrieve_cases(
    state: SharedState,
    *,
    deadrise_deg: float,
    speed_kn: float | None = None,
    k: int = 3,
    speed_weight: float = 0.25,
) -> dict:
    """
    Retrieve the *k* most similar case records from SharedState.

    Similarity is measured as the (deadrise, speed) distance defined by
    CaseMemory.find_similar().  Results are returned nearest-first.

    Parameters
    ----------
    state : SharedState
        The agent's shared blackboard; ``state.case_records`` is searched.
    deadrise_deg : float
        Query deadrise angle in degrees.
    speed_kn : float | None
        Query speed in knots.  When None only deadrise distance is used.
    k : int
        Maximum number of records to return.  Must be positive.
    speed_weight : float
        Scaling factor for the speed component of the distance metric.

    Returns
    -------
    dict
        ``status: "ok"`` with a list of match dicts when records are found,
        ``status: "empty"`` with an explanatory message otherwise.
    """
    # --- Guard: k must be positive ----------------------------------------
    if k <= 0:
        return {
            "status": "empty",
            "tool_name": _TOOL_NAME,
            "message": "k must be positive to retrieve cases.",
            "matches": [],
        }

    # --- Guard: records must exist ----------------------------------------
    if not state.case_records:
        return {
            "status": "empty",
            "tool_name": _TOOL_NAME,
            "message": "No case records available for retrieval.",
            "matches": [],
        }

    # --- Retrieve via CaseMemory ------------------------------------------
    memory = CaseMemory(records=list(state.case_records))
    similar = memory.find_similar(
        deadrise_deg=deadrise_deg,
        speed_kn=speed_kn,
        k=k,
        speed_weight=speed_weight,
    )

    # --- Build match list (apply output naming convention) ----------------
    matches = [
        {
            "case_id":      record.case_id,
            "source":       record.source,
            "deadrise_deg": record.deadrise_deg,
            "speed_kn":     record.speed_kn,
            "distance":     distance,
            "resistance_N": record.resistance,   # CaseRecord.resistance → resistance_N
            "trim_deg":     record.trim_deg,
            "heave_m":      record.heave,         # CaseRecord.heave → heave_m
            "metadata":     dict(record.metadata),
        }
        for record, distance in similar
    ]

    return {
        "status":    "ok",
        "tool_name": _TOOL_NAME,
        "query": {
            "deadrise_deg": deadrise_deg,
            "speed_kn":     speed_kn,
            "k":            k,
            "speed_weight": speed_weight,
        },
        "matches": matches,
    }
