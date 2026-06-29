"""
data_loader.py — CSV ingestion for the planing hull agent.

Supports two schemas without modification to the source files:

  ORCA3D schema   : Case ID, Deadrise, Speed (kn), Resistance, Trim
                   Optional extra columns (Config, Sinkage) are handled
                   automatically — Config is ignored; Sinkage maps to heave_m.
  Literature schema: case_id, source, deadrise_deg, speed_kn,
                     resistance_N, trim_deg, heave_m

Column normalisation is applied internally so downstream code always
sees the canonical field names used by CaseRecord.

Information-barrier design
--------------------------
ORCA3D records are split into two separate stores at load time:

  state.oracle_records  — full resistance values; accessible only by T4.
  state.case_records    — resistance stripped (None); trend metadata added;
                          accessible by T1 and the policy layer.

This prevents T1 from leaking the optimisation objective before T4 has
been formally called.  Literature records (non-ORCA sources) are placed
only in state.case_records with their resistance values intact, because
literature data is not the oracle and does not constitute leakage.

Standard library only; no external dependencies.
"""

from __future__ import annotations

import csv
from pathlib import Path

from planing_hull_agent.state import CaseRecord, SharedState


# ---------------------------------------------------------------------------
# Schema detection & normalisation
# ---------------------------------------------------------------------------

# Maps ORCA3D column names → canonical names used by CaseRecord.
# Unknown columns (e.g. "Config") are silently dropped by _normalise_row.
_ORCA_COLUMN_MAP: dict[str, str] = {
    "Case ID":   "case_id",
    "Deadrise":  "deadrise_deg",
    "Speed (kn)":"speed_kn",
    "Resistance":"resistance_N",
    "Trim":      "trim_deg",
    "Sinkage":   "heave_m",     # extended schema: vertical sinkage ≡ heave
}

# Sentinel that identifies an ORCA3D-schema header
_ORCA_SENTINEL = "Case ID"


def _is_orca_schema(fieldnames: list[str]) -> bool:
    """Return True when the CSV uses the ORCA3D column naming convention."""
    return _ORCA_SENTINEL in fieldnames


def _normalise_row(row: dict[str, str], orca_schema: bool) -> dict[str, str]:
    """
    Return a new dict with canonical column names.

    ORCA3D rows are remapped via _ORCA_COLUMN_MAP.
    Literature rows are returned as-is (already canonical).
    """
    if not orca_schema:
        return dict(row)
    return {
        _ORCA_COLUMN_MAP[src]: row[src]
        for src in _ORCA_COLUMN_MAP
        if src in row
    }


# ---------------------------------------------------------------------------
# Field parsing helpers
# ---------------------------------------------------------------------------

def _parse_float(value: str | None) -> float | None:
    """Convert a string to float, returning None for blank/missing values."""
    if value is None or str(value).strip() == "":
        return None
    return float(value)


def _row_to_case_record(row: dict[str, str]) -> CaseRecord:
    """
    Build a CaseRecord from a normalised (canonical) row dict.

    Field rules
    -----------
    source      : defaults to "ORCA3D" if absent or blank.
    heave       : stored as None when heave_m column is missing or blank.
    metadata    : empty dict; config/status/notes keys are absent when not
                  present in the source CSV — no placeholder keys are written.
    """
    source = (row.get("source") or "").strip() or "ORCA3D"

    return CaseRecord(
        case_id=row["case_id"],
        source=source,
        deadrise_deg=float(row["deadrise_deg"]),
        speed_kn=float(row["speed_kn"]),
        resistance=_parse_float(row.get("resistance_N")),
        trim_deg=_parse_float(row.get("trim_deg")),
        heave=_parse_float(row.get("heave_m")),
        metadata={},
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_case_records(csv_path: str | Path) -> list[CaseRecord]:
    """
    Load all rows from *csv_path* and return them as CaseRecord objects.

    Accepts either the ORCA3D schema or the literature benchmark schema;
    schema detection is automatic based on the header row.

    Parameters
    ----------
    csv_path : str | Path
        Path to the CSV file.

    Returns
    -------
    list[CaseRecord]
        One CaseRecord per non-empty row.
    """
    path = Path(csv_path)
    records: list[CaseRecord] = []

    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames: list[str] = list(reader.fieldnames or [])
        orca = _is_orca_schema(fieldnames)

        for row in reader:
            normalised = _normalise_row(dict(row), orca_schema=orca)
            records.append(_row_to_case_record(normalised))

    return records


# ---------------------------------------------------------------------------
# Trend computation
# ---------------------------------------------------------------------------

def _compute_trend(records: list[CaseRecord]) -> dict[str, str]:
    """
    Derive qualitative resistance-vs-deadrise trend metadata from a sweep.

    Groups records by deadrise angle, computes the mean resistance per group,
    then estimates the Spearman rank correlation between deadrise and mean
    resistance.  Returns a dict with two keys:

    ``resistance_trend_with_deadrise``
        "increasing", "decreasing", or "non-monotonic".

    ``trend_implication``
        A soft, non-prescriptive sentence describing the implication.
        Does NOT name a specific optimal angle.

    Parameters
    ----------
    records : list[CaseRecord]
        Raw ORCA3D records with resistance values present.

    Returns
    -------
    dict[str, str]
        Trend metadata safe for inclusion in CaseRecord.metadata.
    """
    # Group by deadrise, accumulate resistance values
    groups: dict[float, list[float]] = {}
    for r in records:
        if r.resistance is not None:
            groups.setdefault(r.deadrise_deg, []).append(r.resistance)

    if len(groups) < 2:
        return {
            "resistance_trend_with_deadrise": "non-monotonic",
            "trend_implication": (
                "insufficient data to determine trend; explore the full range"
            ),
        }

    angles = sorted(groups)
    means  = [sum(groups[a]) / len(groups[a]) for a in angles]
    n      = len(angles)

    # Spearman ρ: angles are already rank-ordered 1..n (sorted ascending).
    # Rank the means independently.
    sorted_idx       = sorted(range(n), key=lambda i: means[i])
    resistance_ranks = [0] * n
    for rank, idx in enumerate(sorted_idx, 1):
        resistance_ranks[idx] = rank

    angle_ranks = list(range(1, n + 1))
    d_sq_sum    = sum(
        (a - b) ** 2 for a, b in zip(angle_ranks, resistance_ranks)
    )
    rho = 1.0 - 6.0 * d_sq_sum / (n * (n * n - 1))

    if rho > 0.5:
        return {
            "resistance_trend_with_deadrise": "increasing",
            "trend_implication": (
                "lower deadrise may be favourable according to historical trend"
            ),
        }
    if rho < -0.5:
        return {
            "resistance_trend_with_deadrise": "decreasing",
            "trend_implication": (
                "higher deadrise may be favourable according to historical trend"
            ),
        }
    return {
        "resistance_trend_with_deadrise": "non-monotonic",
        "trend_implication": (
            "no clear directional preference; explore the full range"
        ),
    }


def _strip_to_t1_record(record: CaseRecord, trend_meta: dict[str, str]) -> CaseRecord:
    """
    Return a new CaseRecord safe for T1 access.

    Resistance, trim, and heave are set to None (oracle values stripped).
    Trend metadata is attached so T1 can surface qualitative guidance.

    Parameters
    ----------
    record : CaseRecord
        Original ORCA3D record with full simulation values.
    trend_meta : dict[str, str]
        Pre-computed trend metadata from :func:`_compute_trend`.
    """
    return CaseRecord(
        case_id      = record.case_id,
        source       = record.source,
        deadrise_deg = record.deadrise_deg,
        speed_kn     = record.speed_kn,
        resistance   = None,          # stripped — prevents T1 resistance leakage
        trim_deg     = None,          # stripped — trim correlates with resistance
        heave        = None,          # stripped — heave correlates with performance
        metadata     = dict(trend_meta),
    )


def load_state_from_processed(
    deadrise_csv: str | Path,
    literature_csv: str | Path | None = None,
    design_brief: str = "",
    database_speeds: set[float] | None = None,
    test_speed_kn: float | None = None,
) -> SharedState:
    """
    Build a SharedState from one or two processed CSV files.

    Candidate angles
    ----------------
    When *database_speeds* and/or *test_speed_kn* are provided, the CSV
    rows are partitioned into three buckets:

      - database speeds   -> T1 case records (resistance stripped)
      - test speed        -> oracle records (full values, T4-only access)
      - neither           -> ignored (e.g. intermediate speed sweeps)

    When both are None (backward-compatible default), all rows become
    oracle records and candidate_angles spans the full deadrise set.

    Literature entries are added to case_records only; their deadrise
    angles are never added to candidate_angles.

    Parameters
    ----------
    deadrise_csv : str | Path
        Path to the ORCA3D resistance study CSV (ORCA3D schema).
    literature_csv : str | Path | None
        Optional path to the literature benchmark CSV (literature schema).
    design_brief : str
        Free-text description of the optimisation objective.
    database_speeds : set[float] | None
        Speeds (kn) that represent historical reference data.  Rows at
        these speeds become T1 case records (resistance stripped).
    test_speed_kn : float | None
        The evaluation speed (kn).  When provided, only rows at exactly
        this speed are placed in oracle_records.  When None and
        database_speeds is set, all rows NOT in database_speeds become
        oracle records (including intermediate speeds).

    Returns
    -------
    SharedState
        Populated with case_records and candidate_angles; no observations,
        reflections, or evaluated_angles are set (those are written by
        the agent at runtime).
    """
    # --- Load all rows from the CSV ---------------------------------------
    all_orca_records: list[CaseRecord] = load_case_records(deadrise_csv)

    if database_speeds is not None or test_speed_kn is not None:
        db_speeds = database_speeds or set()
        # Historical context rows
        db_records: list[CaseRecord] = [
            r for r in all_orca_records if r.speed_kn in db_speeds
        ]
        # Oracle rows: exactly the test speed when specified; otherwise
        # everything not in database_speeds
        if test_speed_kn is not None:
            oracle_records: list[CaseRecord] = [
                r for r in all_orca_records if r.speed_kn == test_speed_kn
            ]
        else:
            oracle_records = [
                r for r in all_orca_records if r.speed_kn not in db_speeds
            ]
    else:
        # Backward-compatible: all records are oracle
        db_records = list(all_orca_records)
        oracle_records = list(all_orca_records)

    # --- Candidate angles come from oracle (test-speed) rows only ---------
    candidate_angles: list[float] = sorted(
        {r.deadrise_deg for r in oracle_records}
    )

    # --- Compute qualitative trend from the historical database sweep ------
    trend_meta = _compute_trend(db_records)

    # --- Build T1-accessible case records (resistance stripped) ------------
    # Historical records lose their resistance/trim/heave so T1 cannot
    # leak oracle data.  Trend metadata is attached instead.
    t1_records: list[CaseRecord] = [
        _strip_to_t1_record(r, trend_meta) for r in db_records
    ]

    all_case_records: list[CaseRecord] = list(t1_records)

    # --- Optionally load literature records (kept intact) -----------------
    # Literature records are not oracle data; their resistance values are
    # legitimate prior knowledge and are NOT stripped.
    if literature_csv is not None:
        all_case_records.extend(load_case_records(literature_csv))

    # --- Assemble SharedState ---------------------------------------------
    # oracle_records: test-speed ORCA3D data, T4-only access.
    # case_records:   historical (database_speeds) stripped + literature, T1-accessible.
    state = SharedState(
        design_brief     = design_brief,
        candidate_angles = candidate_angles,
        case_records     = all_case_records,
        oracle_records   = list(oracle_records),
    )

    return state
