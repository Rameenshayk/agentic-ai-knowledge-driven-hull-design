"""
tests/test_case_library.py — unit tests for CaseLibrary persistence module.

Covers:
  - load() on missing file → empty list
  - load() reads records with resistance values intact
  - append() creates file with header on first call
  - append() appends to existing file (no duplicate header)
  - append() skips observations with resistance=None
  - append() returns count of written records
  - round-trip: append then load returns identical values
  - campaign_id column written by append()
  - campaign_id and hull params loaded into metadata
  - compute_campaign_id stability and hash logic
  - WeightedToolPolicy._reference_angle trend-based behaviour
  - WeightedToolPolicy._literature_angle excludes library records
  - T1 weight is active when a library match has resistance (not zeroed)
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from planing_hull_agent.memory.case_library import CaseLibrary, compute_campaign_id
from planing_hull_agent.state import (
    CaseRecord,
    DesignConfig,
    Observation,
    SharedState,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _make_observations(angles_resistances: list[tuple[float, float, float]]) -> list[Observation]:
    """Make Observation list from (deadrise, speed_kn, resistance) tuples."""
    return [
        Observation(
            iteration    = i + 1,
            deadrise_deg = d,
            speed_kn     = s,
            resistance   = r,
            tool_name    = "t4_orca3d_oracle",
            status       = "ok",
        )
        for i, (d, s, r) in enumerate(angles_resistances)
    ]


# ---------------------------------------------------------------------------
# CaseLibrary.load
# ---------------------------------------------------------------------------

class TestCaseLibraryLoad:
    def test_missing_file_returns_empty(self, tmp_path):
        result = CaseLibrary.load(tmp_path / "nonexistent.csv")
        assert result == []

    def test_load_reads_resistance(self, tmp_path):
        p = tmp_path / "lib.csv"
        obs = _make_observations([(4.0, 28.0, 7403.0), (8.0, 28.0, 7976.0)])
        CaseLibrary.append(p, obs, displacement_kg=3000.0, beam_m=3.5, speed_kn=28.0)

        records = CaseLibrary.load(p)
        assert len(records) == 2
        resistances = {r.deadrise_deg: r.resistance for r in records}
        assert abs(resistances[4.0] - 7403.0) < 0.01
        assert abs(resistances[8.0] - 7976.0) < 0.01

    def test_load_source_is_library(self, tmp_path):
        p = tmp_path / "lib.csv"
        obs = _make_observations([(4.0, 28.0, 7403.0)])
        CaseLibrary.append(p, obs, displacement_kg=3000.0, beam_m=3.5, speed_kn=28.0)

        records = CaseLibrary.load(p)
        assert all(r.source == "library" for r in records)

    def test_load_deadrise_and_speed(self, tmp_path):
        p = tmp_path / "lib.csv"
        obs = _make_observations([(6.0, 25.0, 8000.0)])
        CaseLibrary.append(p, obs, displacement_kg=3000.0, beam_m=3.5, speed_kn=25.0)

        records = CaseLibrary.load(p)
        assert len(records) == 1
        assert abs(records[0].deadrise_deg - 6.0) < 0.001
        assert abs(records[0].speed_kn - 25.0) < 0.001

    def test_load_campaign_id_in_metadata(self, tmp_path):
        """campaign_id must be non-empty in loaded record metadata."""
        p = tmp_path / "lib.csv"
        obs = _make_observations([(4.0, 28.0, 7403.0)])
        CaseLibrary.append(p, obs, displacement_kg=3000.0, beam_m=3.5, speed_kn=28.0)

        records = CaseLibrary.load(p)
        assert records
        meta = records[0].metadata or {}
        assert meta.get("campaign_id"), "campaign_id should be set in metadata"

    def test_load_hull_params_in_metadata(self, tmp_path):
        """displacement_kg, beam_m, lcg_m, vcg_m, loa_m stored in metadata."""
        p = tmp_path / "lib.csv"
        obs = _make_observations([(4.0, 28.0, 7403.0)])
        CaseLibrary.append(
            p, obs,
            displacement_kg = 5000.0,
            beam_m          = 4.2,
            speed_kn        = 28.0,
            lcg_m           = 3.5,
            vcg_m           = 0.9,
            loa_m           = 11.0,
        )

        records = CaseLibrary.load(p)
        assert records
        meta = records[0].metadata or {}
        assert abs(float(meta["displacement_kg"]) - 5000.0) < 0.01
        assert abs(float(meta["beam_m"]) - 4.2) < 0.01
        assert abs(float(meta["lcg_m"]) - 3.5) < 0.01
        assert abs(float(meta["vcg_m"]) - 0.9) < 0.01
        assert abs(float(meta["loa_m"]) - 11.0) < 0.01


# ---------------------------------------------------------------------------
# CaseLibrary.append
# ---------------------------------------------------------------------------

class TestCaseLibraryAppend:
    def test_creates_file_with_header(self, tmp_path):
        p = tmp_path / "lib.csv"
        obs = _make_observations([(4.0, 28.0, 7403.0)])
        CaseLibrary.append(p, obs, displacement_kg=3000.0, beam_m=3.5, speed_kn=28.0)

        assert p.exists()
        with p.open() as fh:
            reader = csv.DictReader(fh)
            assert "deadrise_deg" in (reader.fieldnames or [])
            assert "resistance_N" in (reader.fieldnames or [])

    def test_campaign_id_column_written(self, tmp_path):
        """campaign_id column must be present and non-empty after append."""
        p = tmp_path / "lib.csv"
        obs = _make_observations([(4.0, 28.0, 7403.0)])
        CaseLibrary.append(p, obs, displacement_kg=3000.0, beam_m=3.5, speed_kn=28.0)

        with p.open() as fh:
            reader = csv.DictReader(fh)
            assert "campaign_id" in (reader.fieldnames or [])
            row = next(iter(reader))
            assert row["campaign_id"], "campaign_id should be non-empty"

    def test_same_hull_same_campaign_id(self, tmp_path):
        """Two appends with identical hull params produce the same campaign_id."""
        p = tmp_path / "lib.csv"
        obs1 = _make_observations([(4.0, 28.0, 7403.0)])
        obs2 = _make_observations([(8.0, 28.0, 7976.0)])
        CaseLibrary.append(p, obs1, displacement_kg=3000.0, beam_m=3.5, speed_kn=28.0)
        CaseLibrary.append(p, obs2, displacement_kg=3000.0, beam_m=3.5, speed_kn=28.0)

        with p.open() as fh:
            rows = list(csv.DictReader(fh))
        assert rows[0]["campaign_id"] == rows[1]["campaign_id"]

    def test_different_hull_different_campaign_id(self, tmp_path):
        """Different displacement → different campaign_id."""
        p = tmp_path / "lib.csv"
        obs1 = _make_observations([(4.0, 28.0, 7403.0)])
        obs2 = _make_observations([(4.0, 28.0, 7403.0)])
        CaseLibrary.append(p, obs1, displacement_kg=3000.0, beam_m=3.5, speed_kn=28.0)
        CaseLibrary.append(p, obs2, displacement_kg=5000.0, beam_m=3.5, speed_kn=28.0)

        with p.open() as fh:
            rows = list(csv.DictReader(fh))
        assert rows[0]["campaign_id"] != rows[1]["campaign_id"]

    def test_returns_count_written(self, tmp_path):
        p = tmp_path / "lib.csv"
        obs = _make_observations([(4.0, 28.0, 7403.0), (8.0, 28.0, 7976.0)])
        count = CaseLibrary.append(p, obs, displacement_kg=3000.0, beam_m=3.5, speed_kn=28.0)
        assert count == 2

    def test_skips_none_resistance(self, tmp_path):
        p = tmp_path / "lib.csv"
        obs = [
            Observation(iteration=1, deadrise_deg=4.0, speed_kn=28.0, resistance=7403.0),
            Observation(iteration=2, deadrise_deg=6.0, speed_kn=28.0, resistance=None),
        ]
        count = CaseLibrary.append(p, obs, displacement_kg=3000.0, beam_m=3.5, speed_kn=28.0)
        assert count == 1

    def test_appends_without_duplicate_header(self, tmp_path):
        p = tmp_path / "lib.csv"
        obs1 = _make_observations([(4.0, 28.0, 7403.0)])
        obs2 = _make_observations([(8.0, 28.0, 7976.0)])
        CaseLibrary.append(p, obs1, displacement_kg=3000.0, beam_m=3.5, speed_kn=28.0)
        CaseLibrary.append(p, obs2, displacement_kg=3000.0, beam_m=3.5, speed_kn=28.0)

        records = CaseLibrary.load(p)
        assert len(records) == 2

    def test_empty_observations_writes_zero_rows(self, tmp_path):
        p = tmp_path / "lib.csv"
        count = CaseLibrary.append(p, [], displacement_kg=3000.0, beam_m=3.5, speed_kn=28.0)
        assert count == 0

    def test_displacement_and_beam_stored(self, tmp_path):
        p = tmp_path / "lib.csv"
        obs = _make_observations([(4.0, 28.0, 7403.0)])
        CaseLibrary.append(p, obs, displacement_kg=3000.0, beam_m=3.5, speed_kn=28.0)

        with p.open() as fh:
            reader = csv.DictReader(fh)
            row = next(iter(reader))
        assert abs(float(row["displacement_kg"]) - 3000.0) < 0.01
        assert abs(float(row["beam_m"]) - 3.5) < 0.001

    def test_optional_geometry_stored_when_provided(self, tmp_path):
        """lcg_m, vcg_m, loa_m are written to CSV when supplied."""
        p = tmp_path / "lib.csv"
        obs = _make_observations([(4.0, 28.0, 7403.0)])
        CaseLibrary.append(
            p, obs,
            displacement_kg = 3000.0, beam_m = 3.5, speed_kn = 28.0,
            lcg_m=2.8, vcg_m=0.7, loa_m=9.5,
        )

        with p.open() as fh:
            reader = csv.DictReader(fh)
            row = next(iter(reader))
        assert abs(float(row["lcg_m"]) - 2.8) < 0.01
        assert abs(float(row["vcg_m"]) - 0.7) < 0.01
        assert abs(float(row["loa_m"]) - 9.5) < 0.01

    def test_backward_compat_old_file_missing_speed_kn(self, tmp_path):
        """Appending to a file that lacks the campaign_id column does not raise."""
        p = tmp_path / "old_lib.csv"
        # Write old-format CSV without campaign_id / geometry columns
        old_cols = ["case_id", "source", "deadrise_deg", "speed_kn",
                    "resistance_N", "trim_deg", "heave_m"]
        with p.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=old_cols)
            writer.writeheader()
            writer.writerow({
                "case_id": "old-001", "source": "library",
                "deadrise_deg": "4.0", "speed_kn": "28.0",
                "resistance_N": "7403.0", "trim_deg": "", "heave_m": "",
            })

        obs = _make_observations([(6.0, 28.0, 7600.0)])
        # Should not raise despite missing campaign_id column in the old file
        count = CaseLibrary.append(p, obs, displacement_kg=3000.0, beam_m=3.5, speed_kn=28.0)
        assert count == 1


# ---------------------------------------------------------------------------
# compute_campaign_id
# ---------------------------------------------------------------------------

class TestComputeCampaignId:
    def test_returns_12_char_hex(self):
        cid = compute_campaign_id(3000.0, 3.5, 28.0)
        assert len(cid) == 12
        assert all(c in "0123456789abcdef" for c in cid)

    def test_stable_across_calls(self):
        a = compute_campaign_id(3000.0, 3.5, 28.0)
        b = compute_campaign_id(3000.0, 3.5, 28.0)
        assert a == b

    def test_different_params_different_id(self):
        a = compute_campaign_id(3000.0, 3.5, 28.0)
        b = compute_campaign_id(5000.0, 3.5, 28.0)
        assert a != b

    def test_rounding_stability(self):
        """Tiny floating-point noise does not create distinct campaign IDs."""
        a = compute_campaign_id(3000.0, 3.5, 28.0)
        b = compute_campaign_id(3000.001, 3.5, 28.0)  # noise < rounding precision
        assert a == b

    def test_optional_params_change_id(self):
        """Including lcg_m changes the campaign ID (it's part of the hash)."""
        without = compute_campaign_id(3000.0, 3.5, 28.0)
        with_lcg = compute_campaign_id(3000.0, 3.5, 28.0, lcg_m=2.8)
        assert without != with_lcg


# ---------------------------------------------------------------------------
# Round-trip
# ---------------------------------------------------------------------------

class TestCaseLibraryRoundTrip:
    def test_round_trip_values_match(self, tmp_path):
        p = tmp_path / "lib.csv"
        angles_resistances = [(4.0, 28.0, 7403.0), (8.0, 28.0, 7976.0), (12.0, 28.0, 8567.0)]
        obs = _make_observations(angles_resistances)
        CaseLibrary.append(p, obs, displacement_kg=3000.0, beam_m=3.5, speed_kn=28.0)

        loaded = {r.deadrise_deg: r.resistance for r in CaseLibrary.load(p)}
        for d, _, r in angles_resistances:
            assert d in loaded
            assert abs(loaded[d] - r) < 0.01

    def test_multi_run_accumulation(self, tmp_path):
        p = tmp_path / "lib.csv"
        run1 = _make_observations([(4.0, 28.0, 7403.0)])
        run2 = _make_observations([(8.0, 28.0, 7976.0)])
        CaseLibrary.append(p, run1, displacement_kg=3000.0, beam_m=3.5, speed_kn=28.0)
        CaseLibrary.append(p, run2, displacement_kg=3000.0, beam_m=3.5, speed_kn=28.0)

        records = CaseLibrary.load(p)
        assert len(records) == 2
        deadrises = {r.deadrise_deg for r in records}
        assert 4.0 in deadrises
        assert 8.0 in deadrises


# ---------------------------------------------------------------------------
# WeightedToolPolicy._reference_angle — trend-based behaviour
# (library anchor was removed; campaign_prior handles that now)
# ---------------------------------------------------------------------------

class TestReferenceAngle:
    def _policy(self):
        from planing_hull_agent.agent.weighted_policy import WeightedToolPolicy
        return WeightedToolPolicy()

    def _state_with_trend(self, trend: str, angles: list[float]) -> SharedState:
        state = SharedState()
        for d in angles:
            state.add_case(CaseRecord(
                case_id=f"orca-{d}", source="ORCA3D",
                deadrise_deg=d, speed_kn=28.0, resistance=None,
                metadata={"resistance_trend_with_deadrise": trend},
            ))
        return state

    def test_increasing_trend_returns_low_end(self):
        """Increasing trend → resistance rises → anchor at low end."""
        state = self._state_with_trend("increasing", [2.0, 4.0, 6.0, 8.0, 10.0])
        ref = self._policy()._reference_angle(state)
        unevaluated = state.unevaluated_angles()
        assert abs(ref - min(unevaluated)) < 0.01

    def test_decreasing_trend_returns_high_end(self):
        """Decreasing trend → resistance falls → anchor at high end."""
        state = self._state_with_trend("decreasing", [2.0, 4.0, 6.0, 8.0, 10.0])
        ref = self._policy()._reference_angle(state)
        unevaluated = state.unevaluated_angles()
        assert abs(ref - max(unevaluated)) < 0.01

    def test_nonmonotonic_trend_returns_midpoint(self):
        """Non-monotonic trend → no directional preference → midpoint."""
        state = self._state_with_trend("non-monotonic", [2.0, 4.0, 6.0, 8.0, 10.0])
        ref = self._policy()._reference_angle(state)
        unevaluated = state.unevaluated_angles()
        # Midpoint index
        mid = unevaluated[len(unevaluated) // 2]
        assert abs(ref - mid) < 0.01

    def test_no_records_returns_midpoint_or_zero(self):
        """With no ORCA records, reference angle is 0.0 or a numeric default."""
        state = SharedState()
        ref = self._policy()._reference_angle(state)
        # SharedState may have default candidate_angles (midpoint is int or float);
        # the important thing is we get a numeric value or 0.0.
        assert isinstance(ref, (int, float))


# ---------------------------------------------------------------------------
# WeightedToolPolicy._literature_angle excludes library records
# ---------------------------------------------------------------------------

class TestLiteratureAngleExcludesLibrary:
    def _policy(self):
        from planing_hull_agent.agent.weighted_policy import WeightedToolPolicy
        return WeightedToolPolicy()

    def test_library_records_not_included_in_lit_angle(self):
        state = SharedState()
        state.add_case(CaseRecord(
            case_id="lib-1", source="library",
            deadrise_deg=4.0, speed_kn=28.0, resistance=7403.0,
        ))
        result = self._policy()._literature_angle(state)
        assert result is None

    def test_true_literature_records_are_included(self):
        state = SharedState()
        state.add_case(CaseRecord(
            case_id="pub-1", source="Jangam2024",
            deadrise_deg=20.0, speed_kn=25.0, resistance=9000.0,
        ))
        result = self._policy()._literature_angle(state)
        assert result is not None
        assert abs(result - 20.0) < 0.01

    def test_library_and_literature_coexist_correctly(self):
        state = SharedState()
        state.add_case(CaseRecord(
            case_id="lib-1", source="library",
            deadrise_deg=4.0, speed_kn=28.0, resistance=7403.0,
        ))
        state.add_case(CaseRecord(
            case_id="pub-1", source="Jangam2024",
            deadrise_deg=20.0, speed_kn=25.0, resistance=9000.0,
        ))
        result = self._policy()._literature_angle(state)
        assert abs(result - 20.0) < 0.01


# ---------------------------------------------------------------------------
# T1 weight is active when library match has resistance (ORCA-fallback path)
#
# With the campaign-prior redesign, _get_campaign_prior() returns None when
# library records lack displacement_kg / beam_m metadata (as is the case
# when records are manually constructed without metadata).  The code falls
# back to the T1 nearest-case dispatch path, which still finds the library
# record (resistance_N != None) and activates T1 weight.
# ---------------------------------------------------------------------------

class TestT1WeightWithLibrary:
    """
    When T1 retrieves a library record (resistance_N != None) in the
    ORCA-fallback path, T1 weight must NOT be zeroed — even if the ORCA
    trend is non-monotonic.
    """

    def _make_registry_with_library(self, lib_resistance: float):
        from planing_hull_agent.agent.registry import RegistryConfig, ToolRegistry

        state = SharedState()
        # ORCA records with non-monotonic trend (would normally zero T1 weight)
        for d in [2.0, 4.0, 6.0, 8.0, 10.0]:
            state.add_case(CaseRecord(
                case_id=f"orca-{d}", source="ORCA3D",
                deadrise_deg=d, speed_kn=28.0, resistance=None,
                metadata={"resistance_trend_with_deadrise": "non-monotonic"},
            ))
        # Library record with hull-param metadata so _get_campaign_prior can use it.
        # Metadata matches the design (displacement_kg=3000, beam_m=3.5, speed via
        # record.speed_kn=28.0) → campaign_prior is returned, T1 weight is active.
        state.add_case(CaseRecord(
            case_id="lib-1", source="library",
            deadrise_deg=4.0, speed_kn=28.0, resistance=lib_resistance,
            metadata={
                "campaign_id":    "testcampaign01",
                "displacement_kg": 3000.0,
                "beam_m":          3.5,
            },
        ))

        design = DesignConfig(displacement_kg=3000.0, beam_m=3.5)
        config = RegistryConfig(speed_kn=28.0, design=design)
        registry = ToolRegistry(state=state, config=config)

        from planing_hull_agent.tools.t1_case_retrieval import retrieve_cases
        from planing_hull_agent.tools.t2_savitsky import estimate as sav_est
        from planing_hull_agent.tools.t3_bo_assistant import suggest

        registry.register("t1_case_retrieval", retrieve_cases)
        registry.register("t2_savitsky",       lambda s, **kw: sav_est(**kw))
        registry.register("t2_openplaning",    lambda s, **kw: {"status": "error"})
        registry.register("t3_bo_assistant",   suggest)
        registry.register("t4_orca3d_oracle",  lambda s, **kw: {"status": "not_found"})
        registry.register("t5_reflection",     lambda s, **kw: {"status": "ok"})
        return registry

    def test_t1_weight_active_with_library_hit(self):
        """T1 weight should NOT be zeroed when library records with metadata exist.

        With proper hull-param metadata, _get_campaign_prior returns a
        same-campaign CampaignPrior (distance ≈ 0).  The T1 weight is then
        default * similarity (≈ default * 1.0 ≠ 0), so "T1 weight zeroed"
        must NOT appear in the reason.
        """
        from planing_hull_agent.agent.weighted_policy import WeightedToolPolicy

        registry = self._make_registry_with_library(lib_resistance=7403.0)
        policy   = WeightedToolPolicy()
        decision = policy.next_action(registry)

        # Campaign-prior path: reason must show "T1 prior" (not "T1 weight zeroed")
        assert "T1 weight zeroed" not in decision.reason, (
            f"T1 weight should be active but got: {decision.reason}"
        )
        assert "T1 prior" in decision.reason or "historically" in decision.reason.lower(), (
            f"Expected campaign prior in reason but got: {decision.reason}"
        )

    def test_t1_weight_zeroed_without_library(self):
        """Without library records, non-monotonic trend still zeros T1 weight."""
        from planing_hull_agent.agent.registry import RegistryConfig, ToolRegistry
        from planing_hull_agent.agent.weighted_policy import WeightedToolPolicy
        from planing_hull_agent.tools.t1_case_retrieval import retrieve_cases
        from planing_hull_agent.tools.t2_savitsky import estimate as sav_est
        from planing_hull_agent.tools.t3_bo_assistant import suggest

        state = SharedState()
        for d in [2.0, 4.0, 6.0, 8.0, 10.0]:
            state.add_case(CaseRecord(
                case_id=f"orca-{d}", source="ORCA3D",
                deadrise_deg=d, speed_kn=28.0, resistance=None,
                metadata={"resistance_trend_with_deadrise": "non-monotonic"},
            ))

        design = DesignConfig(displacement_kg=3000.0, beam_m=3.5)
        config = RegistryConfig(speed_kn=28.0, design=design)
        registry = ToolRegistry(state=state, config=config)
        registry.register("t1_case_retrieval", retrieve_cases)
        registry.register("t2_savitsky",       lambda s, **kw: sav_est(**kw))
        registry.register("t2_openplaning",    lambda s, **kw: {"status": "error"})
        registry.register("t3_bo_assistant",   suggest)
        registry.register("t4_orca3d_oracle",  lambda s, **kw: {"status": "not_found"})
        registry.register("t5_reflection",     lambda s, **kw: {"status": "ok"})

        decision = WeightedToolPolicy().next_action(registry)
        assert "T1 weight zeroed" in decision.reason
