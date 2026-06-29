"""
tools/t4_orca3d_oracle.py — offline ORCA3D resistance evaluation oracle.

When the LLM agent proposes a deadrise angle and speed, this tool looks up
the nearest precomputed result from SharedState.case_records and returns it.
Every call represents one simulation evaluation consumed from the offline
ORCA3D resistance dataset; no new hydrodynamic computation is performed.

Do NOT refer to this tool as "CFD" — it is an offline simulation oracle
backed by precomputed ORCA3D resistance evaluations.

Standard library only (plus numpy/pandas if needed — neither is required here).
"""

from __future__ import annotations

from planing_hull_agent.state import CaseRecord, SharedState

_TOOL_NAME = "t4_orca3d_oracle"


def query_oracle(
    state: SharedState,
    *,
    deadrise_deg: float,
    speed_kn: float,
    tolerance_deg: float = 0.5,
    tolerance_kn: float = 0.5,
) -> dict:
    """
    Look up a precomputed ORCA3D resistance result for the requested design point.

    Candidate records must satisfy **all** of:
      - ``abs(record.deadrise_deg - deadrise_deg) <= tolerance_deg``
      - ``abs(record.speed_kn - speed_kn) <= tolerance_kn``
      - ``record.resistance is not None``

    When multiple candidates qualify the tie-breaking order is:

    1. Smallest absolute deadrise distance.
    2. Smallest absolute speed distance.
    3. Lexicographically smallest ``case_id``.

    Parameters
    ----------
    state : SharedState
        The agent's shared blackboard.  ``state.case_records`` is searched.
    deadrise_deg : float
        Requested deadrise angle in degrees.
    speed_kn : float
        Requested speed in knots.
    tolerance_deg : float
        Maximum allowable deadrise deviation (inclusive).  Default 0.5°.
    tolerance_kn : float
        Maximum allowable speed deviation (inclusive).  Default 0.5 kn.

    Returns
    -------
    dict
        On success  – ``status: "ok"`` with resistance and geometry fields.
        On no match – ``status: "not_found"`` with a diagnostic message.
    """
    candidates: list[CaseRecord] = [
        r for r in state.oracle_records
        if (
            abs(r.deadrise_deg - deadrise_deg) <= tolerance_deg
            and abs(r.speed_kn - speed_kn) <= tolerance_kn
            and r.resistance is not None
        )
    ]

    if not candidates:
        return {
            "status": "not_found",
            "deadrise_deg": deadrise_deg,
            "speed_kn": speed_kn,
            "message": (
                f"No ORCA3D resistance record found for deadrise={deadrise_deg}° "
                f"speed={speed_kn} kn within tolerance "
                f"(±{tolerance_deg}°, ±{tolerance_kn} kn)."
            ),
            "tool_name": _TOOL_NAME,
        }

    best = min(
        candidates,
        key=lambda r: (
            abs(r.deadrise_deg - deadrise_deg),
            abs(r.speed_kn - speed_kn),
            r.case_id,
        ),
    )

    return {
        "status": "ok",
        "case_id": best.case_id,
        "source": best.source,
        "deadrise_deg": best.deadrise_deg,
        "speed_kn": best.speed_kn,
        "resistance_N": best.resistance,
        "trim_deg": best.trim_deg,
        "heave_m": best.heave,
        "tool_name": _TOOL_NAME,
    }
