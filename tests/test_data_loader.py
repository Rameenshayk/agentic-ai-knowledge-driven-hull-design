"""
tests/test_data_loader.py — unit tests for data_loader.py.

All CSV fixtures are written to pytest's tmp_path; no real data files are
read.  No external dependencies; no LLM calls.
"""

import csv
from pathlib import Path

import pytest

from planing_hull_agent.data_loader import load_case_records, load_state_from_processed
from planing_hull_agent.state import CaseRecord, SharedState


# ---------------------------------------------------------------------------
# CSV fixture helpers
# ---------------------------------------------------------------------------

# ORCA3D schema header
ORCA_FIELDS = ["Case ID", "Deadrise", "Speed (kn)", "Resistance", "Trim"]

# Literature schema header
LIT_FIELDS = ["case_id", "source", "deadrise_deg", "speed_kn",
              "resistance_N", "trim_deg", "heave_m"]


def write_orca_csv(path: Path, rows: list[dict]) -> Path:
    """Write an ORCA3D-schema CSV to *path* and return it."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=ORCA_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_lit_csv(path: Path, rows: list[dict]) -> Path:
    """Write a literature-schema CSV to *path* and return it."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LIT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


# ---------------------------------------------------------------------------
# Minimal fixture data
# ---------------------------------------------------------------------------

# Two rows at deadrise=4 to verify uniqueness in candidate_angles.
ORCA_ROWS = [
    {"Case ID": "ORCA-001", "Deadrise": "4",  "Speed (kn)": "26", "Resistance": "7506",  "Trim": "-3.013"},
    {"Case ID": "ORCA-002", "Deadrise": "4",  "Speed (kn)": "28", "Resistance": "8200",  "Trim": "-3.200"},
    {"Case ID": "ORCA-003", "Deadrise": "8",  "Speed (kn)": "26", "Resistance": "8900",  "Trim": "-3.500"},
    {"Case ID": "ORCA-004", "Deadrise": "12", "Speed (kn)": "26", "Resistance": "9400",  "Trim": "-3.700"},
    {"Case ID": "ORCA-005", "Deadrise": "16", "Speed (kn)": "26", "Resistance": "10200", "Trim": "-4.000"},
]

LIT_ROWS = [
    {"case_id": "JANGAM_22KN", "source": "Jangam2024",
     "deadrise_deg": "20.0", "speed_kn": "22.0",
     "resistance_N": "64800.0", "trim_deg": "6.26", "heave_m": ""},
    {"case_id": "JANGAM_25KN", "source": "Jangam2024",
     "deadrise_deg": "20.0", "speed_kn": "25.0",
     "resistance_N": "68400.0", "trim_deg": "6.65", "heave_m": ""},
]


# ---------------------------------------------------------------------------
# load_case_records — ORCA schema
# ---------------------------------------------------------------------------

class TestLoadCaseRecordsOrca:
    def test_returns_list_of_case_records(self, tmp_path):
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        records = load_case_records(p)
        assert isinstance(records, list)
        assert all(isinstance(r, CaseRecord) for r in records)

    def test_correct_record_count(self, tmp_path):
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        assert len(load_case_records(p)) == len(ORCA_ROWS)

    def test_case_id_normalised(self, tmp_path):
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        records = load_case_records(p)
        assert records[0].case_id == "ORCA-001"

    def test_deadrise_normalised(self, tmp_path):
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        records = load_case_records(p)
        assert records[0].deadrise_deg == pytest.approx(4.0)

    def test_speed_normalised(self, tmp_path):
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        records = load_case_records(p)
        assert records[0].speed_kn == pytest.approx(26.0)

    def test_resistance_normalised(self, tmp_path):
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        records = load_case_records(p)
        assert records[0].resistance == pytest.approx(7506.0)

    def test_trim_normalised(self, tmp_path):
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        records = load_case_records(p)
        assert records[0].trim_deg == pytest.approx(-3.013)

    def test_source_defaults_to_orca3d(self, tmp_path):
        """ORCA CSV has no source column — must default to 'ORCA3D'."""
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        records = load_case_records(p)
        assert all(r.source == "ORCA3D" for r in records)

    def test_heave_is_none_when_absent(self, tmp_path):
        """ORCA CSV has no heave column — must be None."""
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        records = load_case_records(p)
        assert all(r.heave is None for r in records)

    def test_metadata_is_empty_dict(self, tmp_path):
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        records = load_case_records(p)
        assert all(r.metadata == {} for r in records)

    def test_accepts_string_path(self, tmp_path):
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        records = load_case_records(str(p))
        assert len(records) == len(ORCA_ROWS)


# ---------------------------------------------------------------------------
# load_case_records — literature schema
# ---------------------------------------------------------------------------

class TestLoadCaseRecordsLiterature:
    def test_returns_list_of_case_records(self, tmp_path):
        p = write_lit_csv(tmp_path / "lit.csv", LIT_ROWS)
        records = load_case_records(p)
        assert all(isinstance(r, CaseRecord) for r in records)

    def test_correct_record_count(self, tmp_path):
        p = write_lit_csv(tmp_path / "lit.csv", LIT_ROWS)
        assert len(load_case_records(p)) == len(LIT_ROWS)

    def test_case_id_preserved(self, tmp_path):
        p = write_lit_csv(tmp_path / "lit.csv", LIT_ROWS)
        records = load_case_records(p)
        assert records[0].case_id == "JANGAM_22KN"

    def test_source_preserved(self, tmp_path):
        p = write_lit_csv(tmp_path / "lit.csv", LIT_ROWS)
        records = load_case_records(p)
        assert all(r.source == "Jangam2024" for r in records)

    def test_deadrise_parsed(self, tmp_path):
        p = write_lit_csv(tmp_path / "lit.csv", LIT_ROWS)
        records = load_case_records(p)
        assert records[0].deadrise_deg == pytest.approx(20.0)

    def test_resistance_parsed(self, tmp_path):
        p = write_lit_csv(tmp_path / "lit.csv", LIT_ROWS)
        records = load_case_records(p)
        assert records[0].resistance == pytest.approx(64800.0)

    def test_heave_is_none_when_blank(self, tmp_path):
        """Literature CSV has blank heave_m values — must be None."""
        p = write_lit_csv(tmp_path / "lit.csv", LIT_ROWS)
        records = load_case_records(p)
        assert all(r.heave is None for r in records)

    def test_heave_parsed_when_present(self, tmp_path):
        """heave_m populated → should parse to float."""
        rows = [
            {"case_id": "H1", "source": "TestSrc",
             "deadrise_deg": "10.0", "speed_kn": "25.0",
             "resistance_N": "5000.0", "trim_deg": "2.0", "heave_m": "-0.03"},
        ]
        p = write_lit_csv(tmp_path / "lit.csv", rows)
        records = load_case_records(p)
        assert records[0].heave == pytest.approx(-0.03)

    def test_source_defaults_to_orca3d_when_blank(self, tmp_path):
        """Blank source field in literature CSV → falls back to 'ORCA3D'."""
        rows = [
            {"case_id": "X1", "source": "",
             "deadrise_deg": "10.0", "speed_kn": "25.0",
             "resistance_N": "5000.0", "trim_deg": "2.0", "heave_m": ""},
        ]
        p = write_lit_csv(tmp_path / "lit.csv", rows)
        records = load_case_records(p)
        assert records[0].source == "ORCA3D"


# ---------------------------------------------------------------------------
# load_state_from_processed — candidate angles
# ---------------------------------------------------------------------------

class TestLoadStateFromProcessed:
    def test_returns_shared_state(self, tmp_path):
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        state = load_state_from_processed(p)
        assert isinstance(state, SharedState)

    def test_candidate_angles_sorted_ascending(self, tmp_path):
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        state = load_state_from_processed(p)
        assert state.candidate_angles == sorted(state.candidate_angles)

    def test_candidate_angles_unique(self, tmp_path):
        """ORCA_ROWS has two rows at deadrise=4 — should appear once."""
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        state = load_state_from_processed(p)
        assert len(state.candidate_angles) == len(set(state.candidate_angles))

    def test_candidate_angles_correct_values(self, tmp_path):
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        state = load_state_from_processed(p)
        # ORCA_ROWS has deadrise 4, 8, 12, 16 (two rows at 4 collapse to one)
        assert state.candidate_angles == [4.0, 8.0, 12.0, 16.0]

    def test_literature_deadrise_not_in_candidate_angles(self, tmp_path):
        """20° from literature CSV must not appear in candidate_angles."""
        orca_p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        lit_p  = write_lit_csv(tmp_path / "lit.csv",  LIT_ROWS)
        state  = load_state_from_processed(orca_p, literature_csv=lit_p)
        assert 20.0 not in state.candidate_angles

    def test_candidate_angles_unchanged_when_literature_added(self, tmp_path):
        """Adding literature CSV must not alter candidate_angles."""
        orca_p   = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        lit_p    = write_lit_csv(tmp_path / "lit.csv",  LIT_ROWS)
        no_lit   = load_state_from_processed(orca_p)
        with_lit = load_state_from_processed(orca_p, literature_csv=lit_p)
        assert no_lit.candidate_angles == with_lit.candidate_angles


# ---------------------------------------------------------------------------
# load_state_from_processed — case records (T1-accessible; resistance stripped)
# ---------------------------------------------------------------------------

class TestLoadStateRecords:
    def test_case_records_populated_from_orca(self, tmp_path):
        """ORCA records appear in case_records (resistance stripped for T1)."""
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        state = load_state_from_processed(p)
        assert len(state.case_records) == len(ORCA_ROWS)

    def test_orca_case_records_have_no_resistance(self, tmp_path):
        """All ORCA entries in case_records must have resistance=None (T1 barrier)."""
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        state = load_state_from_processed(p)
        orca_records = [r for r in state.case_records if r.source == "ORCA3D"]
        assert all(r.resistance is None for r in orca_records)

    def test_orca_case_records_have_trend_metadata(self, tmp_path):
        """ORCA entries in case_records must carry resistance_trend_with_deadrise."""
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        state = load_state_from_processed(p)
        orca_records = [r for r in state.case_records if r.source == "ORCA3D"]
        assert all(
            "resistance_trend_with_deadrise" in r.metadata for r in orca_records
        )

    def test_oracle_records_populated_from_orca(self, tmp_path):
        """oracle_records must contain all ORCA rows with full resistance."""
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        state = load_state_from_processed(p)
        assert len(state.oracle_records) == len(ORCA_ROWS)

    def test_oracle_records_have_resistance(self, tmp_path):
        """Every oracle_record must have a non-None resistance value."""
        p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        state = load_state_from_processed(p)
        assert all(r.resistance is not None for r in state.oracle_records)

    def test_literature_not_in_oracle_records(self, tmp_path):
        """Literature records must NOT appear in oracle_records."""
        orca_p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        lit_p  = write_lit_csv(tmp_path / "lit.csv",  LIT_ROWS)
        state  = load_state_from_processed(orca_p, literature_csv=lit_p)
        lit_in_oracle = [r for r in state.oracle_records if r.source == "Jangam2024"]
        assert len(lit_in_oracle) == 0

    def test_case_records_include_literature_when_provided(self, tmp_path):
        orca_p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        lit_p  = write_lit_csv(tmp_path / "lit.csv",  LIT_ROWS)
        state  = load_state_from_processed(orca_p, literature_csv=lit_p)
        assert len(state.case_records) == len(ORCA_ROWS) + len(LIT_ROWS)

    def test_literature_records_have_correct_source(self, tmp_path):
        orca_p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        lit_p  = write_lit_csv(tmp_path / "lit.csv",  LIT_ROWS)
        state  = load_state_from_processed(orca_p, literature_csv=lit_p)
        lit_records = [r for r in state.case_records if r.source == "Jangam2024"]
        assert len(lit_records) == len(LIT_ROWS)

    def test_literature_records_retain_resistance(self, tmp_path):
        """Literature resistance values must NOT be stripped."""
        orca_p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        lit_p  = write_lit_csv(tmp_path / "lit.csv",  LIT_ROWS)
        state  = load_state_from_processed(orca_p, literature_csv=lit_p)
        lit_records = [r for r in state.case_records if r.source == "Jangam2024"]
        assert all(r.resistance is not None for r in lit_records)


# ---------------------------------------------------------------------------
# load_state_from_processed — design brief & runtime fields
# ---------------------------------------------------------------------------

class TestLoadStateFields:
    def test_design_brief_set(self, tmp_path):
        p     = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        brief = "Minimise resistance at 26 kn."
        state = load_state_from_processed(p, design_brief=brief)
        assert state.design_brief == brief

    def test_design_brief_defaults_empty(self, tmp_path):
        p     = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        state = load_state_from_processed(p)
        assert state.design_brief == ""

    def test_runtime_fields_start_empty(self, tmp_path):
        """observations, reflections, evaluated_angles must be empty on load."""
        p     = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        state = load_state_from_processed(p)
        assert state.observations      == []
        assert state.reflections       == []
        assert state.evaluated_angles  == []
        assert state.current_iteration == 0

    def test_literature_csv_none_by_default(self, tmp_path):
        """Omitting literature_csv should not raise and should load cleanly."""
        p     = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        state = load_state_from_processed(p)
        orca_sources = {r.source for r in state.case_records}
        assert orca_sources == {"ORCA3D"}

    def test_accepts_string_paths(self, tmp_path):
        orca_p = write_orca_csv(tmp_path / "orca.csv", ORCA_ROWS)
        lit_p  = write_lit_csv(tmp_path / "lit.csv",  LIT_ROWS)
        state  = load_state_from_processed(str(orca_p), literature_csv=str(lit_p))
        assert len(state.case_records) == len(ORCA_ROWS) + len(LIT_ROWS)
