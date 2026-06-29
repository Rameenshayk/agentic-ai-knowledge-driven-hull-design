"""
memory/case_library.py — Persistent long-term case library.

Accumulates T4 oracle observations across optimisation campaigns.  Records
are loaded at run startup and fed into the campaign-prior pipeline so T1
can retrieve qualitative guidance from historically similar campaigns.

CSV schema (full)
-----------------
case_id, source, campaign_id,
deadrise_deg, speed_kn, resistance_N, trim_deg, heave_m,
displacement_kg, beam_m, lcg_m, vcg_m, loa_m

campaign_id
    SHA-1 prefix (12 chars) of the canonical JSON representation of the
    hull parameters.  Records that share a campaign_id came from the same
    hull-speed combination and are treated as same-campaign matches in
    :func:`summarise_campaigns`.

Hull parameter columns (displacement_kg, beam_m, lcg_m, vcg_m, loa_m)
are stored to enable campaign-similarity retrieval.  They are loaded into
``CaseRecord.metadata`` so the campaign-prior layer can access them
without changing the CaseRecord dataclass.

Backward compatibility
----------------------
When appending to a file written by an older version of this module (which
may lack campaign_id or geometry columns), ``DictWriter`` is given the
existing file's fieldnames via ``extrasaction="ignore"`` — new fields are
silently skipped.  Loading always uses ``row.get(...)`` with safe defaults,
so missing columns do not raise exceptions.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
from pathlib import Path

from planing_hull_agent.state import CaseRecord, Observation


SOURCE: str = "library"

_COLUMNS: list[str] = [
    "case_id",
    "source",
    "campaign_id",
    "deadrise_deg",
    "speed_kn",
    "resistance_N",
    "trim_deg",
    "heave_m",
    "displacement_kg",
    "beam_m",
    "lcg_m",
    "vcg_m",
    "loa_m",
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parse_float(value: str | None) -> float | None:
    """Return float or None for blank / missing values."""
    if value is None or str(value).strip() == "":
        return None
    return float(value)


def _fmt(value: float | None, decimals: int = 4) -> str:
    """Format a float for CSV storage, or empty string when None."""
    return f"{value:.{decimals}f}" if value is not None else ""


def compute_campaign_id(
    displacement_kg: float,
    beam_m:          float,
    speed_kn:        float,
    lcg_m:           float | None = None,
    vcg_m:           float | None = None,
    loa_m:           float | None = None,
) -> str:
    """
    Return a stable 12-character hex ID for a hull–speed combination.

    Values are rounded before hashing so that floating-point noise does
    not create spurious distinct campaign IDs for effectively the same run.

    Parameters
    ----------
    displacement_kg, beam_m, speed_kn
        Required hull and speed parameters.
    lcg_m, vcg_m, loa_m
        Optional extended geometry; included in the hash when not None.

    Returns
    -------
    str
        First 12 characters of the SHA-1 hex digest.
    """
    data: dict = {
        "displacement_kg": round(displacement_kg, 1),
        "beam_m":          round(beam_m, 2),
        "speed_kn":        round(speed_kn, 1),
        "lcg_m":           round(lcg_m, 2) if lcg_m is not None else None,
        "vcg_m":           round(vcg_m, 2) if vcg_m is not None else None,
        "loa_m":           round(loa_m, 2) if loa_m is not None else None,
    }
    blob = json.dumps(data, sort_keys=True).encode()
    return hashlib.sha1(blob).hexdigest()[:12]


# ---------------------------------------------------------------------------
# CaseLibrary
# ---------------------------------------------------------------------------

class CaseLibrary:
    """
    Static-method helper for reading and writing the long-term case library.

    The library is a plain CSV file that grows across optimisation campaigns.
    Each row is one T4 oracle evaluation from a past run, tagged with the
    hull parameters that identify its campaign.

    On load, hull parameters are placed in ``CaseRecord.metadata`` so the
    campaign-prior layer can compute similarity without extending the
    CaseRecord dataclass.

    Class attributes
    ----------------
    SOURCE : str
        Value written to the ``source`` column for every library row.
    """

    SOURCE: str = SOURCE

    @staticmethod
    def load(path: str | Path) -> list[CaseRecord]:
        """
        Load all records from the library CSV.

        Records are returned with ``source="library"`` and their resistance
        values intact.  Hull parameters (displacement_kg, beam_m, lcg_m,
        vcg_m, loa_m) and campaign_id are stored in ``CaseRecord.metadata``
        for use by :func:`summarise_campaigns`.

        Returns an empty list when the file does not exist.

        Parameters
        ----------
        path : str | Path
            Path to the library CSV file.

        Returns
        -------
        list[CaseRecord]
        """
        p = Path(path)
        if not p.exists():
            return []

        records: list[CaseRecord] = []
        with p.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                metadata = {
                    "campaign_id":    row.get("campaign_id", ""),
                    "displacement_kg": _parse_float(row.get("displacement_kg")),
                    "beam_m":          _parse_float(row.get("beam_m")),
                    "lcg_m":           _parse_float(row.get("lcg_m")),
                    "vcg_m":           _parse_float(row.get("vcg_m")),
                    "loa_m":           _parse_float(row.get("loa_m")),
                }
                records.append(CaseRecord(
                    case_id      = row["case_id"],
                    source       = row.get("source", SOURCE),
                    deadrise_deg = float(row["deadrise_deg"]),
                    speed_kn     = float(row["speed_kn"]),
                    resistance   = _parse_float(row.get("resistance_N")),
                    trim_deg     = _parse_float(row.get("trim_deg")),
                    heave        = _parse_float(row.get("heave_m")),
                    metadata     = metadata,
                ))
        return records

    @staticmethod
    def append(
        path:            str | Path,
        observations:    list[Observation],
        displacement_kg: float,
        beam_m:          float,
        speed_kn:        float,
        lcg_m:           float | None = None,
        vcg_m:           float | None = None,
        loa_m:           float | None = None,
    ) -> int:
        """
        Append new oracle observations to the library CSV.

        Creates the file with headers when it does not yet exist.  Only
        observations with a non-None resistance value are written.  The
        ``campaign_id`` is computed from the hull parameters so that all
        rows from the same campaign share the same identifier.

        When appending to an existing file whose column schema predates the
        current version (e.g. lacks ``campaign_id``), the writer uses the
        existing file's fieldnames to avoid misaligned headers.

        Parameters
        ----------
        path : str | Path
            Destination CSV (created if absent).
        observations : list[Observation]
            Evaluated deadrise angles from the completed run.
        displacement_kg, beam_m, speed_kn
            Required hull and speed parameters.
        lcg_m, vcg_m, loa_m
            Optional extended geometry stored for future similarity queries.

        Returns
        -------
        int
            Number of records written.
        """
        p = Path(path)

        # Detect existing column layout for backward compatibility.
        existing_fieldnames: list[str] | None = None
        if p.exists() and p.stat().st_size > 0:
            with p.open(newline="", encoding="utf-8") as fh:
                existing_fieldnames = list(csv.DictReader(fh).fieldnames or [])

        fieldnames   = existing_fieldnames if existing_fieldnames else _COLUMNS
        write_header = not p.exists() or p.stat().st_size == 0
        campaign_id  = compute_campaign_id(
            displacement_kg, beam_m, speed_kn, lcg_m, vcg_m, loa_m
        )
        timestamp = datetime.datetime.now(
            datetime.timezone.utc
        ).strftime("%Y%m%dT%H%M%S")

        written = 0
        with p.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=fieldnames, extrasaction="ignore"
            )
            if write_header:
                writer.writeheader()

            for i, obs in enumerate(observations):
                if obs.resistance is None:
                    continue
                writer.writerow({
                    "case_id":         f"lib-{timestamp}-{i:04d}",
                    "source":          SOURCE,
                    "campaign_id":     campaign_id,
                    "deadrise_deg":    _fmt(obs.deadrise_deg),
                    "speed_kn":        _fmt(obs.speed_kn),
                    "resistance_N":    _fmt(obs.resistance),
                    "trim_deg":        _fmt(obs.trim_deg),
                    "heave_m":         _fmt(obs.heave, decimals=6),
                    "displacement_kg": _fmt(displacement_kg),
                    "beam_m":          _fmt(beam_m),
                    "lcg_m":           _fmt(lcg_m),
                    "vcg_m":           _fmt(vcg_m),
                    "loa_m":           _fmt(loa_m),
                })
                written += 1

        return written
