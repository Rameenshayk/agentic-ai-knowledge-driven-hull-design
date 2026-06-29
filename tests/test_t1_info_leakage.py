"""
tests/test_t1_info_leakage.py — information-barrier verification for T1.

Verifies that the data-loading and retrieval architecture enforces a clean
separation between:

  state.oracle_records  — full ORCA3D data (T4-only)
  state.case_records    — resistance-stripped ORCA + literature (T1-accessible)

Required guarantees (one test class per requirement):

  1. ORCA CaseRecord.resistance is None in T1-accessible records.
  2. T1 output contains qualitative trend metadata.
  3. T1 output does not contain exact resistance values for ORCA records.
  4. T1 output does not contain best/optimal angle fields.
  5. T4 still has access to full ORCA resistance values.
  6. WeightedToolPolicy still runs and uses trend as soft guidance only.

All CSV fixtures are written to pytest's tmp_path; no real data files are
read.  No LLM calls; no ollama; no OpenPlaning.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from planing_hull_agent.data_loader import load_state_from_processed
from planing_hull_agent.state import CaseRecord, SharedState
from planing_hull_agent.tools.t1_case_retrieval import retrieve_cases
from planing_hull_agent.tools.t4_orca3d_oracle import query_oracle


# ---------------------------------------------------------------------------
# CSV fixture helpers
# ---------------------------------------------------------------------------

_ORCA_FIELDS = ["Case ID", "Deadrise", "Speed (kn)", "Resistance", "Trim"]

# Monotonically increasing resistance sweep: trend must come out "increasing".
_ORCA_ROWS = [
    {"Case ID": "O-01", "Deadrise": "4",  "Speed (kn)": "30", "Resistance": "8300",  "Trim": "-3.0"},
    {"Case ID": "O-02", "Deadrise": "8",  "Speed (kn)": "30", "Resistance": "8900",  "Trim": "-3.2"},
    {"Case ID": "O-03", "Deadrise": "12", "Speed (kn)": "30", "Resistance": "9500",  "Trim": "-3.5"},
    {"Case ID": "O-04", "Deadrise": "16", "Speed (kn)": "30", "Resistance": "10100", "Trim": "-3.8"},
    {"Case ID": "O-05", "Deadrise": "20", "Speed (kn)": "30", "Resistance": "10700", "Trim": "-4.1"},
]


def _write_orca_csv(path: Path) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_ORCA_FIELDS)
        writer.writeheader()
        writer.writerows(_ORCA_ROWS)
    return path


# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def orca_csv(tmp_path_factory) -> Path:
    """Write the ORCA CSV once for the whole module."""
    p = tmp_path_factory.mktemp("data") / "orca.csv"
    return _write_orca_csv(p)


@pytest.fixture(scope="module")
def loaded_state(orca_csv) -> SharedState:
    """SharedState produced by load_state_from_processed."""
    return load_state_from_processed(orca_csv)


# ---------------------------------------------------------------------------
# Requirement 1 — ORCA resistance is None in T1-accessible records
# ---------------------------------------------------------------------------

class TestOrcaResistanceStrippedInCaseRecords:
    """
    All ORCA3D entries in state.case_records must have resistance=None.
    T1 reads case_records; it must never see a resistance value.
    """

    def test_all_orca_case_records_have_resistance_none(self, loaded_state):
        orca = [r for r in loaded_state.case_records if r.source == "ORCA3D"]
        assert len(orca) > 0, "Expected ORCA records in case_records"
        assert all(r.resistance is None for r in orca), (
            "Some ORCA case_records still carry resistance values — T1 leakage risk"
        )

    def test_all_orca_case_records_have_trim_none(self, loaded_state):
        """trim_deg is also stripped to prevent indirect leakage via trim signal."""
        orca = [r for r in loaded_state.case_records if r.source == "ORCA3D"]
        assert all(r.trim_deg is None for r in orca)

    def test_all_orca_case_records_have_heave_none(self, loaded_state):
        """heave is also stripped."""
        orca = [r for r in loaded_state.case_records if r.source == "ORCA3D"]
        assert all(r.heave is None for r in orca)

    def test_orca_count_matches_csv_rows(self, loaded_state):
        """Every ORCA CSV row must produce a case_record entry."""
        orca = [r for r in loaded_state.case_records if r.source == "ORCA3D"]
        assert len(orca) == len(_ORCA_ROWS)


# ---------------------------------------------------------------------------
# Requirement 2 — T1 output contains qualitative trend metadata
# ---------------------------------------------------------------------------

class TestT1OutputContainsTrendMetadata:
    """
    T1 match dicts must expose the qualitative trend from CaseRecord.metadata.
    The trend key must be present and non-empty for ORCA records.
    """

    def test_t1_match_contains_metadata_key(self, loaded_state):
        result = retrieve_cases(loaded_state, deadrise_deg=12.0, speed_kn=30.0, k=1)
        assert result["status"] == "ok"
        assert "metadata" in result["matches"][0]

    def test_t1_match_metadata_has_trend_key(self, loaded_state):
        result = retrieve_cases(loaded_state, deadrise_deg=12.0, speed_kn=30.0, k=1)
        meta = result["matches"][0]["metadata"]
        assert "resistance_trend_with_deadrise" in meta, (
            "T1 match metadata is missing resistance_trend_with_deadrise"
        )

    def test_t1_trend_value_is_valid_string(self, loaded_state):
        result = retrieve_cases(loaded_state, deadrise_deg=12.0, speed_kn=30.0, k=1)
        trend = result["matches"][0]["metadata"]["resistance_trend_with_deadrise"]
        assert trend in ("increasing", "decreasing", "non-monotonic")

    def test_t1_trend_is_increasing_for_this_sweep(self, loaded_state):
        """The monotonically-increasing fixture must produce trend='increasing'."""
        result = retrieve_cases(loaded_state, deadrise_deg=12.0, speed_kn=30.0, k=1)
        trend = result["matches"][0]["metadata"]["resistance_trend_with_deadrise"]
        assert trend == "increasing"

    def test_t1_match_contains_trend_implication(self, loaded_state):
        result = retrieve_cases(loaded_state, deadrise_deg=12.0, speed_kn=30.0, k=1)
        meta = result["matches"][0]["metadata"]
        assert "trend_implication" in meta
        assert isinstance(meta["trend_implication"], str)
        assert len(meta["trend_implication"]) > 0

    def test_trend_implication_does_not_name_specific_angle(self, loaded_state):
        """The implication must be directional, not a specific angle recommendation."""
        result = retrieve_cases(loaded_state, deadrise_deg=12.0, speed_kn=30.0, k=1)
        implication = result["matches"][0]["metadata"]["trend_implication"]
        # Must not contain any of the exact deadrise values from the sweep
        for row in _ORCA_ROWS:
            angle_str = row["Deadrise"] + "°"
            assert angle_str not in implication, (
                f"trend_implication mentions a specific angle ({angle_str}): "
                f"{implication!r}"
            )


# ---------------------------------------------------------------------------
# Requirement 3 — T1 output does not contain exact resistance values
# ---------------------------------------------------------------------------

class TestT1OutputNoResistanceValues:
    """
    T1 match dicts must not carry non-None resistance_N for ORCA records.
    Literature records may still carry resistance_N (that is not leakage).
    """

    def test_t1_match_resistance_n_is_none_for_orca(self, loaded_state):
        result = retrieve_cases(loaded_state, deadrise_deg=12.0, speed_kn=30.0, k=1)
        assert result["status"] == "ok"
        match = result["matches"][0]
        assert match.get("resistance_N") is None, (
            f"T1 returned resistance_N={match.get('resistance_N')!r} for an ORCA record"
        )

    def test_t1_match_trim_deg_is_none_for_orca(self, loaded_state):
        result = retrieve_cases(loaded_state, deadrise_deg=12.0, speed_kn=30.0, k=1)
        match = result["matches"][0]
        assert match.get("trim_deg") is None

    def test_t1_match_heave_m_is_none_for_orca(self, loaded_state):
        result = retrieve_cases(loaded_state, deadrise_deg=12.0, speed_kn=30.0, k=1)
        match = result["matches"][0]
        assert match.get("heave_m") is None

    def test_t1_does_not_expose_any_orca_resistance_values(self, loaded_state):
        """Full k=5 retrieval — no match must carry a resistance value."""
        result = retrieve_cases(loaded_state, deadrise_deg=10.0, speed_kn=30.0, k=5)
        assert result["status"] == "ok"
        for match in result["matches"]:
            assert match.get("resistance_N") is None, (
                f"Match for {match.get('case_id')} leaks resistance_N="
                f"{match.get('resistance_N')}"
            )


# ---------------------------------------------------------------------------
# Requirement 4 — T1 output does not contain best/optimal angle
# ---------------------------------------------------------------------------

class TestT1OutputNoBestAngle:
    """
    T1 must not expose keys that reveal the optimal angle or best case.
    Prohibited keys: optimal_angle, best_angle, optimal_direction, best_deadrise.
    """

    _PROHIBITED_KEYS = {
        "optimal_angle",
        "best_angle",
        "optimal_direction",
        "best_deadrise",
        "optimal_deadrise",
    }

    def test_t1_result_has_no_prohibited_top_level_keys(self, loaded_state):
        result = retrieve_cases(loaded_state, deadrise_deg=12.0, speed_kn=30.0, k=1)
        found = self._PROHIBITED_KEYS & set(result.keys())
        assert not found, f"T1 result contains prohibited keys: {found}"

    def test_t1_match_has_no_prohibited_keys(self, loaded_state):
        result = retrieve_cases(loaded_state, deadrise_deg=12.0, speed_kn=30.0, k=1)
        for match in result["matches"]:
            found = self._PROHIBITED_KEYS & set(match.keys())
            assert not found, f"T1 match contains prohibited keys: {found}"

    def test_t1_metadata_has_no_prohibited_keys(self, loaded_state):
        result = retrieve_cases(loaded_state, deadrise_deg=12.0, speed_kn=30.0, k=1)
        meta = result["matches"][0].get("metadata", {})
        found = self._PROHIBITED_KEYS & set(meta.keys())
        assert not found, f"T1 metadata contains prohibited keys: {found}"

    def test_trend_implication_does_not_mention_optimal(self, loaded_state):
        """The implication string must not contain the word 'optimal'."""
        result = retrieve_cases(loaded_state, deadrise_deg=12.0, speed_kn=30.0, k=1)
        implication = result["matches"][0]["metadata"].get("trend_implication", "")
        assert "optimal" not in implication.lower(), (
            f"trend_implication contains 'optimal': {implication!r}"
        )


# ---------------------------------------------------------------------------
# Requirement 5 — T4 still has access to full ORCA resistance values
# ---------------------------------------------------------------------------

class TestT4AccessToOracleResistance:
    """
    T4 must be able to retrieve full resistance values from oracle_records
    even though case_records are stripped.
    """

    def test_t4_returns_ok_for_known_angle(self, loaded_state):
        result = query_oracle(loaded_state, deadrise_deg=12.0, speed_kn=30.0)
        assert result["status"] == "ok"

    def test_t4_returns_non_none_resistance(self, loaded_state):
        result = query_oracle(loaded_state, deadrise_deg=12.0, speed_kn=30.0)
        assert result["resistance_N"] is not None
        assert result["resistance_N"] > 0.0

    def test_t4_resistance_matches_csv_value(self, loaded_state):
        """T4 must return the exact resistance from the ORCA CSV for 12°."""
        result = query_oracle(loaded_state, deadrise_deg=12.0, speed_kn=30.0)
        assert result["resistance_N"] == pytest.approx(9500.0)

    def test_t4_sweep_all_angles_ok(self, loaded_state):
        """Every angle in the fixture must be retrievable by T4."""
        for row in _ORCA_ROWS:
            deadrise = float(row["Deadrise"])
            result   = query_oracle(loaded_state, deadrise_deg=deadrise, speed_kn=30.0)
            assert result["status"] == "ok", (
                f"T4 returned {result['status']} for β={deadrise}°"
            )

    def test_oracle_records_have_full_resistance(self, loaded_state):
        """oracle_records must hold the raw resistance values from the CSV."""
        assert all(r.resistance is not None for r in loaded_state.oracle_records)
        resistances = {r.deadrise_deg: r.resistance for r in loaded_state.oracle_records}
        assert resistances[12.0] == pytest.approx(9500.0)


# ---------------------------------------------------------------------------
# Requirement 6 — WeightedToolPolicy runs and uses trend as soft guidance only
# ---------------------------------------------------------------------------

@dataclass
class _MockDesign:
    displacement_kg: float = 7_000.0
    beam_m:          float = 3.4
    rho_kg_m3:       float = 997.56


@dataclass
class _MockConfig:
    speed_kn: float  = 30.0
    design:   Any    = None


class _MockRegistry:
    """Minimal registry backed by a real loaded SharedState."""

    def __init__(self, state: SharedState, t3_result: dict) -> None:
        self._state     = state
        self._t3_result = t3_result
        self._config    = _MockConfig(speed_kn=30.0, design=_MockDesign())

    @property
    def state(self) -> SharedState:
        return self._state

    @property
    def config(self) -> _MockConfig:
        return self._config

    def make_prior_fn(self):
        return None

    def dispatch(self, tool_name: str, args: dict) -> dict:
        if tool_name == "t1_case_retrieval":
            # Use the real T1 tool backed by the loaded state
            return retrieve_cases(self._state, **args)
        if tool_name == "t3_bo_assistant":
            return self._t3_result
        if tool_name == "t2_openplaning":
            return {"status": "error", "message": "not registered in test"}
        if tool_name == "t2_savitsky":
            # Simple increasing mock
            d = float(args.get("deadrise_deg", 10.0))
            return {"status": "ok", "tool_name": tool_name,
                    "resistance_N": 8_000.0 + 150.0 * d}
        return {"status": "error", "message": f"Unknown: {tool_name}"}


class TestWeightedPolicyWithTrendGuidance:
    """
    WeightedToolPolicy must run successfully with a trend-loaded state and
    use the T1 trend as soft (non-overriding) guidance only.
    """

    @pytest.fixture(autouse=True)
    def setup(self, loaded_state):
        from planing_hull_agent.agent.weighted_policy import WeightedToolPolicy
        self.state  = loaded_state
        self.policy = WeightedToolPolicy()
        self.registry = _MockRegistry(
            state     = loaded_state,
            t3_result = {
                "status":     "ok",
                "suggestion": {"deadrise_deg": 20.0, "reason": "BO exploration"},
            },
        )

    def test_policy_returns_t4_decision(self):
        """WeightedToolPolicy must produce a t4_orca3d_oracle decision."""
        from planing_hull_agent.agent.policy import PolicyDecision
        decision = self.policy.next_action(self.registry)
        assert decision.tool_name == "t4_orca3d_oracle"

    def test_decision_reason_mentions_trend(self):
        """Reason string must surface the T1 trend implication."""
        decision = self.policy.next_action(self.registry)
        assert "trend" in decision.reason.lower(), (
            f"Expected 'trend' in reason string, got: {decision.reason!r}"
        )

    def test_policy_does_not_blindly_follow_t3(self):
        """
        T3 suggests 20° (maximum deadrise) but T2 shows increasing resistance.
        The weighted scorer must not select 20° — the trend is soft guidance,
        not a hard override that forces 20° to win.
        """
        decision = self.policy.next_action(self.registry)
        # T3 says 20°; T2 increasing means 20° has the highest resistance.
        # Weighted scoring should prefer a lower angle.
        assert decision.args["deadrise_deg"] != pytest.approx(20.0), (
            "Policy blindly followed T3=20° despite T2 showing increasing resistance"
        )

    def test_decision_is_json_serialisable(self):
        decision = self.policy.next_action(self.registry)
        as_dict = {
            "tool_name": decision.tool_name,
            "args":      decision.args,
            "reason":    decision.reason,
        }
        serialised = json.dumps(as_dict)
        assert isinstance(serialised, str)
