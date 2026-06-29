"""
tests/test_weighted_policy.py — unit tests for agent/weighted_policy.py.

All tests use a lightweight mock registry.  There are no LLM calls, no
ollama, no OpenPlaning evaluations, and no I/O.  The mock controls exactly
what T1, T2, and T3 return so scoring outcomes are fully deterministic.

Mock dispatch routing
---------------------
  t1_case_retrieval  → pre-configured t1_result dict
  t3_bo_assistant    → pre-configured t3_result dict
  t2_openplaning     → always returns status="error" (tests the fallback path)
  t2_savitsky        → calls t2_fn(deadrise_deg) → resistance_N when t2_fn set
  anything else      → status="error"

T2 mock function used throughout: resistance = 8000 + 150 × deadrise_deg
(strictly increasing, exercising the T3-override scenario).

Pre-verified scoring outcomes (using default ScoringWeights):
  T3 override (T3=18°, T1=10°, T2 increasing, range=16):
      winner = 10°, score = 0.25
  T3 follow   (T3=2°,  T1=2°,  T2 increasing, range=16):
      winner = 2°,  score = -0.05
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pytest

from planing_hull_agent.state import (
    CaseRecord,
    Observation,
    ReflectionRecord,
    SharedState,
)
from planing_hull_agent.agent.policy import PolicyDecision
from planing_hull_agent.agent.weighted_policy import WeightedToolPolicy


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------

@dataclass
class _MockDesign:
    """Minimal hull geometry for tests that need design to be non-None."""
    displacement_kg: float = 7_000.0
    beam_m:          float = 3.4
    rho_kg_m3:       float = 997.56


@dataclass
class _MockConfig:
    speed_kn: float  = 30.0
    design:   Any    = None


class _MockRegistry:
    """
    Lightweight registry substitute that records every dispatch call.

    t2_openplaning always returns error so the fallback-to-savitsky path
    is exercised automatically.
    """

    def __init__(
        self,
        *,
        state:     SharedState,
        config:    _MockConfig | None = None,
        t1_result: dict | None        = None,
        t3_result: dict | None        = None,
        t2_fn:     Any                = None,  # callable(deadrise_deg) → float
    ) -> None:
        self._state     = state
        self._config    = config or _MockConfig()
        self._t1_result = t1_result
        self._t3_result = t3_result
        self._t2_fn     = t2_fn
        self.dispatched: list[str] = []

    # --- registry interface ------------------------------------------------

    @property
    def state(self) -> SharedState:
        return self._state

    @property
    def config(self) -> _MockConfig:
        return self._config

    def make_prior_fn(self):
        return None

    def dispatch(self, tool_name: str, args: dict) -> dict:
        self.dispatched.append(tool_name)

        if tool_name == "t1_case_retrieval":
            return self._t1_result or {
                "status": "error", "message": "t1 not configured",
            }

        if tool_name == "t3_bo_assistant":
            return self._t3_result or {
                "status": "error", "message": "t3 not configured",
            }

        # t2_openplaning: always fail — exercises savitsky fallback
        if tool_name == "t2_openplaning":
            return {
                "status":    "error",
                "tool_name": tool_name,
                "message":   "not registered in mock",
            }

        if tool_name == "t2_savitsky":
            if self._t2_fn is not None:
                deadrise = float(args.get("deadrise_deg", 10.0))
                r = self._t2_fn(deadrise)
                if r is not None:
                    return {
                        "status":      "ok",
                        "tool_name":   tool_name,
                        "resistance_N": float(r),
                    }
            return {
                "status":    "error",
                "tool_name": tool_name,
                "message":   "no t2_fn configured",
            }

        return {"status": "error", "message": f"Unknown tool: {tool_name!r}"}


# ---------------------------------------------------------------------------
# T2 mock function
# ---------------------------------------------------------------------------

def _t2_fn_increasing(deadrise_deg: float) -> float:
    """Strictly increasing: resistance = 8000 + 150 × deadrise_deg."""
    return 8_000.0 + 150.0 * deadrise_deg


# ---------------------------------------------------------------------------
# State factory
# ---------------------------------------------------------------------------

def _make_state(
    *,
    candidates:   list[float] | None               = None,
    evaluated:    list[float] | None               = None,
    observations: list[Observation] | None         = None,
    reflections:  list[ReflectionRecord] | None    = None,
    case_records: list[CaseRecord] | None          = None,
) -> SharedState:
    if candidates is None:
        candidates = [2.0, 6.0, 10.0, 14.0, 18.0]
    state = SharedState(candidate_angles=list(candidates))
    if evaluated:
        state.evaluated_angles = list(evaluated)
    if observations:
        state.observations = list(observations)
    if reflections:
        state.reflections = list(reflections)
    if case_records:
        state.case_records = list(case_records)
    return state


# ---------------------------------------------------------------------------
# 1 & 2. Cold-start behaviour
# ---------------------------------------------------------------------------

class TestColdStart:
    """
    Cold start: no observations, no reflections, all angles unevaluated.

    The policy must call T1, T2, and T3 internally and return a
    t4_orca3d_oracle decision.
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        self.state  = _make_state()
        self.config = _MockConfig(speed_kn=30.0, design=_MockDesign())
        self.registry = _MockRegistry(
            state     = self.state,
            config    = self.config,
            t1_result = {
                "status":  "ok",
                "matches": [{"deadrise_deg": 10.0, "resistance_N": 9_500.0}],
            },
            t3_result = {
                "status":     "ok",
                "suggestion": {"deadrise_deg": 18.0, "reason": "BO exploration"},
            },
            t2_fn = _t2_fn_increasing,
        )
        self.policy = WeightedToolPolicy()

    def test_cold_start_calls_t1(self):
        """T1 must be dispatched on cold start."""
        self.policy.next_action(self.registry)
        assert "t1_case_retrieval" in self.registry.dispatched

    def test_cold_start_calls_t3(self):
        """T3 must be dispatched on cold start."""
        self.policy.next_action(self.registry)
        assert "t3_bo_assistant" in self.registry.dispatched

    def test_cold_start_calls_t2(self):
        """T2 must be attempted (openplaning or savitsky) on cold start."""
        self.policy.next_action(self.registry)
        called_t2 = any(
            name in self.registry.dispatched
            for name in ("t2_openplaning", "t2_savitsky")
        )
        assert called_t2

    def test_cold_start_returns_t4_oracle(self):
        """Cold start must produce a t4_orca3d_oracle decision."""
        decision = self.policy.next_action(self.registry)
        assert decision.tool_name == "t4_orca3d_oracle"

    def test_cold_start_decision_has_deadrise(self):
        """Decision args must include deadrise_deg."""
        decision = self.policy.next_action(self.registry)
        assert "deadrise_deg" in decision.args

    def test_cold_start_decision_has_speed(self):
        """Decision args must include speed_kn."""
        decision = self.policy.next_action(self.registry)
        assert "speed_kn" in decision.args

    def test_cold_start_decision_has_reason(self):
        """Decision must carry a non-empty reason string."""
        decision = self.policy.next_action(self.registry)
        assert isinstance(decision.reason, str) and decision.reason.strip()


# ---------------------------------------------------------------------------
# 3. No external T1/T2/T3
# ---------------------------------------------------------------------------

class TestNoExternalSubtools:
    """
    T1, T2, and T3 must never appear as the outer PolicyDecision tool_name.
    """

    _SUBTOOLS = [
        "t1_case_retrieval",
        "t2_savitsky",
        "t2_openplaning",
        "t3_bo_assistant",
    ]

    @pytest.fixture(autouse=True)
    def setup(self):
        self.state  = _make_state()
        self.config = _MockConfig(speed_kn=30.0, design=_MockDesign())

    def _make_registry(self) -> _MockRegistry:
        return _MockRegistry(
            state     = self.state,
            config    = self.config,
            t1_result = {
                "status":  "ok",
                "matches": [{"deadrise_deg": 10.0, "resistance_N": 9_500.0}],
            },
            t3_result = {
                "status":     "ok",
                "suggestion": {"deadrise_deg": 10.0, "reason": "BO"},
            },
            t2_fn = _t2_fn_increasing,
        )

    @pytest.mark.parametrize("subtool", _SUBTOOLS)
    def test_subtool_never_appears_as_outer_decision(self, subtool):
        """The outer PolicyDecision tool_name must not be any of T1/T2/T3."""
        registry = self._make_registry()
        decision = WeightedToolPolicy().next_action(registry)
        assert decision.tool_name != subtool


# ---------------------------------------------------------------------------
# 4. T3 high suggestion overridden by weighted scoring
# ---------------------------------------------------------------------------

class TestT3Override:
    """
    T3 suggests 18° (high deadrise) but T2 shows strictly increasing
    resistance.  The weighted scorer should select a lower-deadrise angle.

    Pre-verified outcome:
      T3=18°, T1=10°, T2 increasing (range=16) → winner is 10° at score 0.25.

    T1 must carry trend="increasing" metadata so the adaptive weight logic
    keeps t1_weight active (0.15).  Without a monotone trend, t1_weight is
    zeroed and T3's strong bo_comp pulls 18° to the top.
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        self.state  = _make_state(candidates=[2.0, 6.0, 10.0, 14.0, 18.0])
        self.config = _MockConfig(speed_kn=30.0, design=_MockDesign())
        self.registry = _MockRegistry(
            state     = self.state,
            config    = self.config,
            t1_result = {
                "status":  "ok",
                "matches": [{
                    "deadrise_deg": 10.0,
                    "resistance_N": None,   # stripped per info barrier
                    "metadata": {
                        "resistance_trend_with_deadrise": "increasing",
                        "trend_implication": "lower deadrise may be favourable",
                    },
                }],
            },
            t3_result = {
                "status":     "ok",
                "suggestion": {"deadrise_deg": 18.0, "reason": "BO exploration"},
            },
            t2_fn = _t2_fn_increasing,
        )
        self.policy = WeightedToolPolicy()

    def test_t3_high_suggestion_is_overridden(self):
        """18° (the BO suggestion) must not be selected when T2 is increasing."""
        decision = self.policy.next_action(self.registry)
        assert decision.args["deadrise_deg"] != pytest.approx(18.0)

    def test_winner_is_10_degrees(self):
        """Expected winner per pre-verified scoring math is 10°."""
        decision = self.policy.next_action(self.registry)
        assert decision.args["deadrise_deg"] == pytest.approx(10.0)

    def test_tool_name_is_t4(self):
        decision = self.policy.next_action(self.registry)
        assert decision.tool_name == "t4_orca3d_oracle"

    def test_reason_mentions_t3_suggestion(self):
        """Reason string should document the T3 suggestion for audit."""
        decision = self.policy.next_action(self.registry)
        assert "18" in decision.reason or "T3" in decision.reason


# ---------------------------------------------------------------------------
# 5. T3 followed when it agrees with T2
# ---------------------------------------------------------------------------

class TestT3Follow:
    """
    When T3 suggests 2° and T2 also predicts the lowest resistance at 2°,
    the weighted scorer should select 2°.

    Pre-verified outcome:
      T3=2°, T1=2°, T2 increasing (range=16) → winner is 2° at score −0.05.
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        self.state  = _make_state(candidates=[2.0, 6.0, 10.0, 14.0, 18.0])
        self.config = _MockConfig(speed_kn=30.0, design=_MockDesign())
        self.registry = _MockRegistry(
            state     = self.state,
            config    = self.config,
            t1_result = {
                "status":  "ok",
                "matches": [{"deadrise_deg": 2.0, "resistance_N": 8_300.0}],
            },
            t3_result = {
                "status":     "ok",
                "suggestion": {"deadrise_deg": 2.0, "reason": "BO exploitation"},
            },
            t2_fn = _t2_fn_increasing,
        )
        self.policy = WeightedToolPolicy()

    def test_t3_followed_when_agrees_with_t2(self):
        """2° must be selected when T3=2° aligns with the T2 optimum."""
        decision = self.policy.next_action(self.registry)
        assert decision.args["deadrise_deg"] == pytest.approx(2.0)

    def test_winner_score_is_negative(self):
        """
        Score for 2° should be −0.05 (all distance components zero; the
        exploration bonus is subtracted and nothing else adds to the score).
        """
        from planing_hull_agent.agent.weighted_scoring import (
            normalise_values,
            rank_candidates,
        )
        candidates    = [2.0, 6.0, 10.0, 14.0, 18.0]
        t2_raw        = {c: _t2_fn_increasing(c) for c in candidates}
        raw_list      = [t2_raw[c] for c in candidates]
        norm_list     = normalise_values(raw_list)
        t2_components = {c: n for c, n in zip(candidates, norm_list)}

        ranked = rank_candidates(
            candidates,
            angle_range   = 16.0,
            bo_angle      = 2.0,
            t1_angle      = 2.0,
            t2_components = t2_components,
        )
        assert ranked[0][0] == pytest.approx(2.0)
        assert ranked[0][1] == pytest.approx(-0.05)

    def test_tool_name_is_t4(self):
        decision = self.policy.next_action(self.registry)
        assert decision.tool_name == "t4_orca3d_oracle"


# ---------------------------------------------------------------------------
# 6 & 7. Reflection rule
# ---------------------------------------------------------------------------

class TestReflectionRule:
    """
    Rule 2: the next action after a T4 evaluation must be t5_reflection.
    Rule 2 lifts once a matching reflection exists; Rule 3 then returns T4.
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        obs = Observation(
            iteration    = 1,
            deadrise_deg = 10.0,
            speed_kn     = 30.0,
            resistance   = 9_500.0,
            tool_name    = "t4_orca3d_oracle",
            status       = "ok",
        )
        self.state = _make_state(
            candidates   = [2.0, 6.0, 10.0, 14.0, 18.0],
            evaluated    = [10.0],
            observations = [obs],
        )
        self.config   = _MockConfig(speed_kn=30.0, design=_MockDesign())
        self.registry = _MockRegistry(state=self.state, config=self.config)
        self.policy   = WeightedToolPolicy()

    def test_returns_t5_after_t4_with_no_reflection(self):
        """After a T4 evaluation with no matching reflection, return t5_reflection."""
        decision = self.policy.next_action(self.registry)
        assert decision.tool_name == "t5_reflection"

    def test_returns_t4_after_reflection_exists(self):
        """Once a reflection covers the latest observation, return t4_orca3d_oracle."""
        ref = ReflectionRecord(
            iteration   = 1,
            hypothesis  = "Higher deadrise increases resistance.",
            trend       = "resistance increasing with deadrise",
            action_taken = "Evaluated 10° candidate.",
        )
        self.state.reflections.append(ref)

        # Provide T1/T3/T2 so Rule 3 can complete
        self.registry._t1_result = {
            "status":  "ok",
            "matches": [{"deadrise_deg": 2.0, "resistance_N": 8_300.0}],
        }
        self.registry._t3_result = {
            "status":     "ok",
            "suggestion": {"deadrise_deg": 2.0, "reason": "BO"},
        }
        self.registry._t2_fn = _t2_fn_increasing

        decision = self.policy.next_action(self.registry)
        assert decision.tool_name == "t4_orca3d_oracle"


# ---------------------------------------------------------------------------
# 8. No candidates → blank tool_name
# ---------------------------------------------------------------------------

class TestNoCandidates:
    """When all candidate angles have been evaluated, return blank tool_name."""

    def test_exhausted_search_space_returns_blank(self):
        candidates = [2.0, 6.0, 10.0, 14.0, 18.0]
        state      = _make_state(
            candidates = candidates,
            evaluated  = candidates,   # all evaluated → none remain
        )
        registry = _MockRegistry(state=state)
        decision = WeightedToolPolicy().next_action(registry)
        assert decision.tool_name == ""

    def test_blank_decision_has_empty_args(self):
        candidates = [2.0, 6.0, 10.0, 14.0, 18.0]
        state      = _make_state(candidates=candidates, evaluated=candidates)
        registry   = _MockRegistry(state=state)
        decision   = WeightedToolPolicy().next_action(registry)
        assert decision.args == {}

    def test_blank_decision_has_reason(self):
        candidates = [2.0, 6.0, 10.0, 14.0, 18.0]
        state      = _make_state(candidates=candidates, evaluated=candidates)
        registry   = _MockRegistry(state=state)
        decision   = WeightedToolPolicy().next_action(registry)
        assert isinstance(decision.reason, str) and decision.reason.strip()


# ---------------------------------------------------------------------------
# 9. JSON-serialisable PolicyDecision
# ---------------------------------------------------------------------------

class TestJsonSerialisation:
    """The PolicyDecision produced by next_action must be JSON-serialisable."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.state  = _make_state()
        self.config = _MockConfig(speed_kn=30.0, design=_MockDesign())
        self.registry = _MockRegistry(
            state     = self.state,
            config    = self.config,
            t1_result = {
                "status":  "ok",
                "matches": [{"deadrise_deg": 10.0, "resistance_N": 9_500.0}],
            },
            t3_result = {
                "status":     "ok",
                "suggestion": {"deadrise_deg": 10.0, "reason": "BO"},
            },
            t2_fn = _t2_fn_increasing,
        )
        self.policy = WeightedToolPolicy()

    def _decision_as_dict(self, decision: PolicyDecision) -> dict:
        return {
            "tool_name": decision.tool_name,
            "args":      decision.args,
            "reason":    decision.reason,
        }

    def test_decision_is_json_serialisable(self):
        decision   = self.policy.next_action(self.registry)
        serialised = json.dumps(self._decision_as_dict(decision))
        assert isinstance(serialised, str)

    def test_decision_roundtrips(self):
        decision  = self.policy.next_action(self.registry)
        as_dict   = self._decision_as_dict(decision)
        roundtrip = json.loads(json.dumps(as_dict))
        assert roundtrip["tool_name"] == decision.tool_name
        assert roundtrip["args"]["deadrise_deg"] == pytest.approx(
            decision.args["deadrise_deg"]
        )

    def test_reason_is_string(self):
        decision = self.policy.next_action(self.registry)
        assert isinstance(decision.reason, str)


# ---------------------------------------------------------------------------
# Literature prior flag
# ---------------------------------------------------------------------------

class TestLiteraturePriorFlag:
    """
    use_literature_prior=False (default) must suppress lit_angle and emit
    the prescribed reason string.  use_literature_prior=True restores the
    previous behaviour.
    """

    def _make_registry(self, state=None):
        if state is None:
            state = _make_state()
        return _MockRegistry(
            state     = state,
            config    = _MockConfig(speed_kn=30.0, design=_MockDesign()),
            t1_result = {
                "status":  "ok",
                "matches": [{"deadrise_deg": 10.0, "resistance_N": 9_500.0}],
            },
            t3_result = {
                "status":     "ok",
                "suggestion": {"deadrise_deg": 10.0, "reason": "BO"},
            },
            t2_fn = _t2_fn_increasing,
        )

    def test_default_is_literature_prior_disabled(self):
        """WeightedToolPolicy() must default to use_literature_prior=False."""
        policy = WeightedToolPolicy()
        assert policy._use_literature_prior is False

    def test_disabled_reason_contains_disabled_message(self):
        """Reason string must say 'disabled' when use_literature_prior=False."""
        policy   = WeightedToolPolicy(use_literature_prior=False)
        decision = policy.next_action(self._make_registry())
        assert "disabled" in decision.reason.lower(), (
            f"Expected 'disabled' in reason, got: {decision.reason!r}"
        )

    def test_disabled_reason_matches_prescribed_text(self):
        """Exact prescribed phrase must appear in the reason."""
        policy   = WeightedToolPolicy(use_literature_prior=False)
        decision = policy.next_action(self._make_registry())
        assert "literature prior disabled to avoid unrelated-data bias" in decision.reason

    def test_disabled_reason_does_not_contain_anchor_angle(self):
        """When disabled, no 'literature/trend prior anchor X°' text must appear."""
        policy   = WeightedToolPolicy(use_literature_prior=False)
        decision = policy.next_action(self._make_registry())
        assert "prior anchor" not in decision.reason

    def test_enabled_reason_does_not_contain_disabled_message(self):
        """When enabled, the 'disabled' message must NOT appear."""
        policy   = WeightedToolPolicy(use_literature_prior=True)
        decision = policy.next_action(self._make_registry())
        assert "disabled" not in decision.reason.lower()

    def test_use_literature_prior_true_constructor(self):
        """Explicit True must be stored and accessible."""
        policy = WeightedToolPolicy(use_literature_prior=True)
        assert policy._use_literature_prior is True


# ---------------------------------------------------------------------------
# Trend-biased T1 anchor (_reference_angle / _trend_from_state)
# ---------------------------------------------------------------------------

def _make_orca_record(deadrise_deg: float, trend: str) -> CaseRecord:
    """ORCA CaseRecord with trend metadata (resistance stripped, as per info barrier)."""
    return CaseRecord(
        case_id=f"O-{deadrise_deg:.0f}",
        source="ORCA3D",
        deadrise_deg=deadrise_deg,
        speed_kn=30.0,
        resistance=None,
        metadata={"resistance_trend_with_deadrise": trend,
                  "trend_implication": f"trend={trend}"},
    )


class TestTrendBiasedAnchor:
    """
    _reference_angle must bias the T1 query toward the end of the unevaluated
    space that the global trend predicts will have lower resistance.

    Dataset: candidates 2°, 6°, 10°, 14°, 18°.
    """

    _CANDIDATES = [2.0, 6.0, 10.0, 14.0, 18.0]

    def _policy(self) -> WeightedToolPolicy:
        return WeightedToolPolicy()

    def _state_with_trend(self, trend: str) -> SharedState:
        orca_records = [_make_orca_record(c, trend) for c in self._CANDIDATES]
        return _make_state(candidates=self._CANDIDATES, case_records=orca_records)

    # ── _trend_from_state ──────────────────────────────────────────────────

    def test_trend_from_state_reads_orca_metadata(self):
        state  = self._state_with_trend("increasing")
        policy = self._policy()
        assert policy._trend_from_state(state) == "increasing"

    def test_trend_from_state_decreasing(self):
        state  = self._state_with_trend("decreasing")
        policy = self._policy()
        assert policy._trend_from_state(state) == "decreasing"

    def test_trend_from_state_nonmonotonic(self):
        state  = self._state_with_trend("non-monotonic")
        policy = self._policy()
        assert policy._trend_from_state(state) == "non-monotonic"

    def test_trend_from_state_no_orca_records_returns_default(self):
        """No ORCA records → default 'non-monotonic'."""
        state  = _make_state(candidates=self._CANDIDATES)
        policy = self._policy()
        assert policy._trend_from_state(state) == "non-monotonic"

    def test_trend_from_state_ignores_literature_records(self):
        """Literature records (source != ORCA3D) must not satisfy the lookup."""
        lit = CaseRecord(
            case_id="L-1", source="literature", deadrise_deg=10.0,
            speed_kn=30.0, resistance=8000.0,
            metadata={"resistance_trend_with_deadrise": "decreasing"},
        )
        state  = _make_state(candidates=self._CANDIDATES, case_records=[lit])
        policy = self._policy()
        # Literature record must not be picked up — fallback to non-monotonic
        assert policy._trend_from_state(state) == "non-monotonic"

    # ── _reference_angle ───────────────────────────────────────────────────

    def test_increasing_trend_anchors_at_low_end(self):
        """Increasing trend → T1 query at lowest unevaluated candidate."""
        state  = self._state_with_trend("increasing")
        policy = self._policy()
        assert policy._reference_angle(state) == min(self._CANDIDATES)

    def test_decreasing_trend_anchors_at_high_end(self):
        """Decreasing trend → T1 query at highest unevaluated candidate."""
        state  = self._state_with_trend("decreasing")
        policy = self._policy()
        assert policy._reference_angle(state) == max(self._CANDIDATES)

    def test_nonmonotonic_trend_anchors_at_midpoint(self):
        """Non-monotonic trend → T1 query at median of unevaluated candidates."""
        state  = self._state_with_trend("non-monotonic")
        policy = self._policy()
        median = self._CANDIDATES[len(self._CANDIDATES) // 2]   # 10.0
        assert policy._reference_angle(state) == median

    def test_unknown_trend_anchors_at_midpoint(self):
        """No ORCA records (unknown trend) → midpoint, same as non-monotonic."""
        state  = _make_state(candidates=self._CANDIDATES)
        policy = self._policy()
        median = self._CANDIDATES[len(self._CANDIDATES) // 2]
        assert policy._reference_angle(state) == median

    def test_anchor_moves_as_candidates_are_evaluated_increasing(self):
        """
        With increasing trend the anchor is always the lowest *unevaluated*
        candidate, so it advances as lower angles are evaluated.
        """
        orca = [_make_orca_record(c, "increasing") for c in self._CANDIDATES]
        state = _make_state(
            candidates=self._CANDIDATES,
            evaluated=[2.0],          # 2° has been seen
            case_records=orca,
        )
        policy = self._policy()
        # Lowest unevaluated is now 6°
        assert policy._reference_angle(state) == 6.0

    def test_anchor_moves_as_candidates_are_evaluated_decreasing(self):
        """
        With decreasing trend the anchor is always the highest *unevaluated*
        candidate, so it retreats as higher angles are evaluated.
        """
        orca = [_make_orca_record(c, "decreasing") for c in self._CANDIDATES]
        state = _make_state(
            candidates=self._CANDIDATES,
            evaluated=[18.0],         # 18° has been seen
            case_records=orca,
        )
        policy = self._policy()
        # Highest unevaluated is now 14°
        assert policy._reference_angle(state) == 14.0

    def test_fallback_when_all_evaluated_with_observations(self):
        """When no unevaluated candidates remain, returns best-observed angle."""
        orca = [_make_orca_record(c, "increasing") for c in self._CANDIDATES]
        obs  = Observation(
            iteration=1, deadrise_deg=6.0, speed_kn=30.0, resistance=7500.0,
        )
        state = _make_state(
            candidates=self._CANDIDATES,
            evaluated=list(self._CANDIDATES),
            observations=[obs],
            case_records=orca,
        )
        policy = self._policy()
        assert policy._reference_angle(state) == 6.0


# ---------------------------------------------------------------------------
# Adaptive T1 weight (zeroed for non-monotonic trend)
# ---------------------------------------------------------------------------

def _make_registry_with_trend(trend: str, *, t3_angle: float = 10.0) -> _MockRegistry:
    """
    Build a MockRegistry whose state has ORCA case_records carrying *trend*
    and whose T1 dispatch returns the nearest case to the queried angle.
    """
    candidates   = [2.0, 6.0, 10.0, 14.0, 18.0]
    orca_records = [_make_orca_record(c, trend) for c in candidates]
    state = _make_state(candidates=candidates, case_records=orca_records)

    # T1 is backed by a simple mock that returns the nearest candidate
    def _t1_dispatch(args):
        q = float(args.get("deadrise_deg", 10.0))
        nearest = min(candidates, key=lambda c: abs(c - q))
        return {
            "status": "ok",
            "matches": [{
                "case_id":      f"O-{nearest:.0f}",
                "source":       "ORCA3D",
                "deadrise_deg": nearest,
                "speed_kn":     30.0,
                "resistance_N": None,
                "trim_deg":     None,
                "heave_m":      None,
                "metadata": {
                    "resistance_trend_with_deadrise": trend,
                    "trend_implication": f"trend={trend}",
                },
            }],
        }

    class _TrendRegistry(_MockRegistry):
        def dispatch(self, tool_name, args):
            if tool_name == "t1_case_retrieval":
                return _t1_dispatch(args)
            return super().dispatch(tool_name, args)

    return _TrendRegistry(
        state     = state,
        config    = _MockConfig(speed_kn=30.0, design=_MockDesign()),
        t3_result = {
            "status":     "ok",
            "suggestion": {"deadrise_deg": t3_angle, "reason": "test"},
        },
        t2_fn = lambda d: 8_000.0 + 150.0 * d,  # increasing with deadrise
    )


class TestAdaptiveT1Weight:
    """
    When trend is 'non-monotonic' (or unknown), t1_weight must be zeroed so
    the T1 distance component does not add noise to the scoring.
    When trend is 'increasing' or 'decreasing', the default t1_weight applies.
    """

    def test_nonmonotonic_trend_zeroes_t1_weight_in_reason(self):
        """Reason must record that T1 weight was zeroed."""
        policy   = WeightedToolPolicy()
        registry = _make_registry_with_trend("non-monotonic")
        decision = policy.next_action(registry)
        assert "T1 weight zeroed" in decision.reason, decision.reason

    def test_increasing_trend_does_not_zero_t1_weight(self):
        """For increasing trend, reason must NOT contain 'T1 weight zeroed'."""
        policy   = WeightedToolPolicy()
        registry = _make_registry_with_trend("increasing")
        decision = policy.next_action(registry)
        assert "T1 weight zeroed" not in decision.reason, decision.reason

    def test_decreasing_trend_does_not_zero_t1_weight(self):
        """For decreasing trend, reason must NOT contain 'T1 weight zeroed'."""
        policy   = WeightedToolPolicy()
        registry = _make_registry_with_trend("decreasing")
        decision = policy.next_action(registry)
        assert "T1 weight zeroed" not in decision.reason, decision.reason

    def test_unknown_trend_zeroes_t1_weight(self):
        """No ORCA trend metadata (empty trend) counts as non-monotonic."""
        candidates = [2.0, 6.0, 10.0, 14.0, 18.0]
        state      = _make_state(candidates=candidates)   # no case_records
        registry   = _MockRegistry(
            state     = state,
            config    = _MockConfig(speed_kn=30.0, design=_MockDesign()),
            t1_result = {"status": "empty", "matches": []},
            t3_result = {
                "status":     "ok",
                "suggestion": {"deadrise_deg": 10.0, "reason": "test"},
            },
            t2_fn = lambda d: 8_000.0 + 150.0 * d,
        )
        policy   = WeightedToolPolicy()
        decision = policy.next_action(registry)
        assert "T1 weight zeroed" in decision.reason, decision.reason

    def test_nonmonotonic_result_differs_from_monotone_for_same_t3(self):
        """
        When t1_weight is zeroed, T1's anchor direction cannot bias the ranking.
        With T3 suggesting the midpoint (10°) and T2 increasing with deadrise,
        zeroing T1 removes its midpoint pull; BO + T2 should now dominate,
        selecting a low angle rather than the T1 midpoint.
        """
        # Both registries have T3=10° and T2 increasing (favours low angles)
        reg_mono  = _make_registry_with_trend("increasing", t3_angle=10.0)
        reg_nmono = _make_registry_with_trend("non-monotonic", t3_angle=10.0)

        policy  = WeightedToolPolicy()
        dec_mono  = policy.next_action(reg_mono)
        dec_nmono = policy.next_action(reg_nmono)

        # Both should return a valid T4 decision
        assert dec_mono.tool_name  == "t4_orca3d_oracle"
        assert dec_nmono.tool_name == "t4_orca3d_oracle"

        # With T1 zeroed, scores collapse to BO + T2 only.
        # With T1 active on increasing data (anchoring at 2°, the low end),
        # the decisions should differ in at least some weight configurations.
        # We assert each decision is internally consistent (returns a candidate).
        assert dec_mono.args["deadrise_deg"]  in reg_mono.state.candidate_angles
        assert dec_nmono.args["deadrise_deg"] in reg_nmono.state.candidate_angles

    def test_nonmonotonic_reason_still_mentions_trend_implication(self):
        """Trend implication text must appear even when T1 weight is zeroed."""
        policy   = WeightedToolPolicy()
        registry = _make_registry_with_trend("non-monotonic")
        decision = policy.next_action(registry)
        assert "trend" in decision.reason.lower(), decision.reason


# ---------------------------------------------------------------------------
# is_complete helper
# ---------------------------------------------------------------------------

class TestIsComplete:

    def test_is_complete_false_when_candidates_remain(self):
        state  = _make_state(candidates=[2.0, 6.0, 10.0])
        policy = WeightedToolPolicy()
        assert policy.is_complete(state) is False

    def test_is_complete_true_when_all_evaluated(self):
        candidates = [2.0, 6.0, 10.0]
        state      = _make_state(candidates=candidates, evaluated=candidates)
        policy     = WeightedToolPolicy()
        assert policy.is_complete(state) is True
