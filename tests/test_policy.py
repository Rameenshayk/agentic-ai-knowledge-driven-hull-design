"""
tests/test_policy.py — unit tests for agent/policy.py.

Lightweight mock registry doubles are built inline.
No CSV files; no LLM; no ollama.

Rule numbering (new):
    Rule 1  Search complete           → blank tool_name
    Rule 2  Latest obs lacks reflection → t5_reflection
    Rule 3  Otherwise (cold start or steady state)
                                      → T3 dispatched internally,
                                        t4_orca3d_oracle returned externally

Key invariant tested: t3_bo_assistant must NEVER be an external
PolicyDecision tool_name regardless of state.
"""

import dataclasses
import json

import pytest

from planing_hull_agent.state import DesignConfig, Observation, ReflectionRecord, SharedState
from planing_hull_agent.agent.policy import DeterministicPolicy, PolicyDecision


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------

class _MockConfig:
    """Minimal stand-in for RegistryConfig."""
    def __init__(self, speed_kn: float = 25.0, design: DesignConfig | None = None) -> None:
        self.speed_kn = speed_kn
        self.design   = design


class _MockRegistry:
    """
    Minimal registry double that does not import ToolRegistry.

    Supports configuring the BO dispatch response so individual rules
    can be exercised in isolation.  Captures dispatch call arguments so
    tests can assert on what was passed to the tool.
    """

    def __init__(
        self,
        state: SharedState,
        *,
        speed_kn: float = 25.0,
        design: DesignConfig | None = None,
        bo_response: dict | None = None,
    ) -> None:
        self.state  = state
        self.config = _MockConfig(speed_kn=speed_kn, design=design)
        self._design = design
        self._bo_response = bo_response or {
            "status":     "ok",
            "suggestion": {"deadrise_deg": 6.0, "reason": "lowest acquisition score"},
        }
        # Capture the (tool_name, args) of the most recent dispatch call.
        self.last_dispatch_call: tuple[str, dict] | None = None

    def dispatch(self, tool_name: str, args: dict) -> dict:
        self.last_dispatch_call = (tool_name, dict(args))
        return self._bo_response

    def make_prior_fn(self):
        """Return a deterministic dummy prior if design is set, else None."""
        if self._design is None:
            return None
        # Lightweight stand-in — not T2, just a stable callable for testing.
        return lambda *, deadrise_deg, speed_kn: 5000.0 + deadrise_deg * 100.0


def _obs(iteration: int, deadrise_deg: float, resistance: float = 7800.0) -> Observation:
    return Observation(
        iteration=iteration,
        deadrise_deg=deadrise_deg,
        speed_kn=25.0,
        resistance=resistance,
    )


def _reflection(iteration: int) -> ReflectionRecord:
    return ReflectionRecord(
        iteration=iteration,
        hypothesis="test",
        trend="test",
        action_taken="test",
    )


def _state_with_obs_and_reflection(
    deadrise_deg: float = 6.0,
    iteration: int = 1,
) -> SharedState:
    """SharedState with one observation *and* the matching reflection."""
    state = SharedState()
    state.add_observation(_obs(iteration=iteration, deadrise_deg=deadrise_deg))
    state.add_reflection(_reflection(iteration=iteration))
    return state


# ---------------------------------------------------------------------------
# PolicyDecision dataclass
# ---------------------------------------------------------------------------

class TestPolicyDecision:
    def test_stores_tool_name(self):
        d = PolicyDecision(tool_name="t4_orca3d_oracle", args={}, reason="test")
        assert d.tool_name == "t4_orca3d_oracle"

    def test_stores_args(self):
        d = PolicyDecision(
            tool_name="t4_orca3d_oracle",
            args={"deadrise_deg": 10.0},
            reason="test",
        )
        assert d.args["deadrise_deg"] == 10.0

    def test_stores_reason(self):
        d = PolicyDecision(tool_name="", args={}, reason="Done.")
        assert d.reason == "Done."

    def test_json_serialisable(self):
        d = PolicyDecision(
            tool_name="t4_orca3d_oracle",
            args={"deadrise_deg": 10.0, "speed_kn": 25.0},
            reason="Evaluate BO-suggested candidate.",
        )
        serialised = json.dumps(dataclasses.asdict(d))
        assert isinstance(serialised, str)


# ---------------------------------------------------------------------------
# Cold start — Rule 3 fires for empty state
# ---------------------------------------------------------------------------

class TestColdStart:
    """
    Verify Rule 3 works correctly when no observations exist.

    The old Rule 1 (return t3_bo_assistant externally) has been removed.
    Rule 3 now handles both cold start and steady state identically.
    """

    def test_cold_start_reaches_t4_orca3d_oracle(self):
        """Empty state must reach t4_orca3d_oracle via Rule 3."""
        state = SharedState()
        reg   = _MockRegistry(state)
        d     = DeterministicPolicy().next_action(reg)
        assert d.tool_name == "t4_orca3d_oracle"

    def test_cold_start_internally_dispatches_t3_bo_assistant(self):
        """Rule 3 must dispatch t3_bo_assistant internally during cold start."""
        state = SharedState()
        reg   = _MockRegistry(state)
        DeterministicPolicy().next_action(reg)
        assert reg.last_dispatch_call is not None
        assert reg.last_dispatch_call[0] == "t3_bo_assistant"

    def test_cold_start_args_contain_deadrise_deg(self):
        """External t4_orca3d_oracle decision must carry the BO-suggested angle."""
        state = SharedState()
        reg   = _MockRegistry(state, bo_response={
            "status":     "ok",
            "suggestion": {"deadrise_deg": 6.0, "reason": "test"},
        })
        d = DeterministicPolicy().next_action(reg)
        assert "deadrise_deg" in d.args
        assert d.args["deadrise_deg"] == 6.0

    def test_cold_start_args_contain_speed_kn(self):
        """External decision must carry the configured speed."""
        state = SharedState()
        reg   = _MockRegistry(state, speed_kn=28.0)
        d     = DeterministicPolicy().next_action(reg)
        assert d.args["speed_kn"] == 28.0

    def test_cold_start_reason_is_nonempty(self):
        state = SharedState()
        reg   = _MockRegistry(state)
        d     = DeterministicPolicy().next_action(reg)
        assert len(d.reason) > 0


# ---------------------------------------------------------------------------
# Rule 2 — Reflection after evaluation
# ---------------------------------------------------------------------------

class TestRule2Reflection:
    def test_reflection_selected_after_evaluation(self):
        """Observation exists but no reflection for its iteration → reflect."""
        state = SharedState()
        state.add_observation(_obs(iteration=1, deadrise_deg=6.0))
        reg = _MockRegistry(state)
        d   = DeterministicPolicy().next_action(reg)
        assert d.tool_name == "t5_reflection"

    def test_reflection_args_have_action_taken(self):
        state = SharedState()
        state.add_observation(_obs(iteration=1, deadrise_deg=6.0))
        reg = _MockRegistry(state)
        d   = DeterministicPolicy().next_action(reg)
        assert "action_taken" in d.args
        assert len(d.args["action_taken"]) > 0

    def test_reflection_reason_is_nonempty(self):
        state = SharedState()
        state.add_observation(_obs(iteration=1, deadrise_deg=6.0))
        reg = _MockRegistry(state)
        d   = DeterministicPolicy().next_action(reg)
        assert len(d.reason) > 0

    def test_reflection_skipped_when_already_reflected(self):
        """If a reflection exists for the latest iteration, Rule 2 must not fire."""
        state = _state_with_obs_and_reflection()
        reg   = _MockRegistry(state)
        d     = DeterministicPolicy().next_action(reg)
        assert d.tool_name != "t5_reflection"


# ---------------------------------------------------------------------------
# Rule 3 — BO recommendation → t4_orca3d_oracle (steady state)
# ---------------------------------------------------------------------------

class TestRule3BOToOracle:
    def test_bo_suggestion_leads_to_oracle(self):
        """After obs + reflection, policy should recommend ORCA evaluation."""
        state = _state_with_obs_and_reflection()
        reg   = _MockRegistry(state)
        d     = DeterministicPolicy().next_action(reg)
        assert d.tool_name == "t4_orca3d_oracle"

    def test_oracle_args_contain_deadrise_deg_from_bo(self):
        state = _state_with_obs_and_reflection()
        reg   = _MockRegistry(state, bo_response={
            "status":     "ok",
            "suggestion": {"deadrise_deg": 14.0, "reason": "test"},
        })
        d = DeterministicPolicy().next_action(reg)
        assert d.args["deadrise_deg"] == 14.0

    def test_oracle_args_contain_speed_kn(self):
        state = _state_with_obs_and_reflection()
        reg   = _MockRegistry(state, speed_kn=30.0)
        d     = DeterministicPolicy().next_action(reg)
        assert d.args["speed_kn"] == 30.0

    def test_oracle_reason_is_nonempty(self):
        state = _state_with_obs_and_reflection()
        reg   = _MockRegistry(state)
        d     = DeterministicPolicy().next_action(reg)
        assert len(d.reason) > 0

    def test_non_ok_bo_response_returns_blank_tool(self):
        """If BO returns non-ok status the policy signals termination."""
        state = _state_with_obs_and_reflection()
        reg   = _MockRegistry(state, bo_response={"status": "complete"})
        d     = DeterministicPolicy().next_action(reg)
        assert d.tool_name == ""

    def test_t3_failure_message_appears_in_reason(self):
        """Non-ok T3 response: reason must explain what failed."""
        state = _state_with_obs_and_reflection()
        reg   = _MockRegistry(state, bo_response={
            "status":  "error",
            "message": "GP fitting failed",
        })
        d = DeterministicPolicy().next_action(reg)
        assert d.tool_name == ""
        assert "T3 failed" in d.reason
        assert "GP fitting failed" in d.reason


# ---------------------------------------------------------------------------
# Rule 1 — Search complete
# ---------------------------------------------------------------------------

class TestRule1Complete:
    def _exhausted_state(self) -> SharedState:
        state = SharedState()
        for angle in list(state.candidate_angles):
            state.add_observation(_obs(iteration=1, deadrise_deg=angle))
        return state

    def test_completion_returns_blank_tool_name(self):
        state = self._exhausted_state()
        reg   = _MockRegistry(state)
        d     = DeterministicPolicy().next_action(reg)
        assert d.tool_name == ""

    def test_completion_args_are_empty(self):
        state = self._exhausted_state()
        reg   = _MockRegistry(state)
        d     = DeterministicPolicy().next_action(reg)
        assert d.args == {}

    def test_completion_reason_is_nonempty(self):
        state = self._exhausted_state()
        reg   = _MockRegistry(state)
        d     = DeterministicPolicy().next_action(reg)
        assert len(d.reason) > 0

    def test_completion_fires_before_other_rules(self):
        """Even with no reflections, exhausted state should return blank tool.
        Rule 2 (reflection check) would fire if Rule 1 (complete) did not."""
        state = self._exhausted_state()
        # Deliberately add NO reflections so Rule 2 would fire if Rule 1 didn't.
        reg   = _MockRegistry(state)
        d     = DeterministicPolicy().next_action(reg)
        assert d.tool_name == ""


# ---------------------------------------------------------------------------
# is_complete
# ---------------------------------------------------------------------------

class TestIsComplete:
    def test_returns_false_with_unevaluated_angles(self):
        state  = SharedState()
        policy = DeterministicPolicy()
        assert policy.is_complete(state) is False

    def test_returns_true_when_all_angles_evaluated(self):
        state = SharedState()
        for angle in list(state.candidate_angles):
            state.add_observation(_obs(iteration=1, deadrise_deg=angle))
        policy = DeterministicPolicy()
        assert policy.is_complete(state) is True

    def test_partial_evaluation_returns_false(self):
        state = SharedState()
        state.add_observation(_obs(iteration=1, deadrise_deg=state.candidate_angles[0]))
        policy = DeterministicPolicy()
        assert policy.is_complete(state) is False


# ---------------------------------------------------------------------------
# Prior injection (Rule 3 dispatch path)
# ---------------------------------------------------------------------------

_BASE_DESIGN = DesignConfig(displacement_kg=3000.0, beam_m=3.5)


class TestPriorInjection:
    """
    Verify that T3 dispatch in Rule 3 receives prior_mean_fn iff design is set.

    Both cold start (empty state) and steady state are covered.
    PolicyDecision.args must always be JSON-serialisable (no callable objects).
    """

    def test_prior_fn_passed_to_bo_dispatch_when_design_set(self):
        """Rule 3 (steady state): design available → prior_mean_fn in dispatch args."""
        state = _state_with_obs_and_reflection()
        reg   = _MockRegistry(state, design=_BASE_DESIGN)
        DeterministicPolicy().next_action(reg)
        assert reg.last_dispatch_call is not None
        _, args = reg.last_dispatch_call
        assert "prior_mean_fn" in args
        assert callable(args["prior_mean_fn"])

    def test_prior_fn_not_passed_when_design_none(self):
        """Rule 3 (steady state): no design → prior_mean_fn absent from dispatch args."""
        state = _state_with_obs_and_reflection()
        reg   = _MockRegistry(state, design=None)
        DeterministicPolicy().next_action(reg)
        assert reg.last_dispatch_call is not None
        _, args = reg.last_dispatch_call
        assert "prior_mean_fn" not in args

    def test_speed_kn_always_in_bo_dispatch_args(self):
        """speed_kn must be present in Rule 3 dispatch args in both branches."""
        for design in (None, _BASE_DESIGN):
            state = _state_with_obs_and_reflection()
            reg   = _MockRegistry(state, speed_kn=28.0, design=design)
            DeterministicPolicy().next_action(reg)
            _, args = reg.last_dispatch_call
            assert args["speed_kn"] == 28.0

    def test_cold_start_decision_args_json_serialisable_with_design(self):
        """Cold start PolicyDecision must not include callables even when design is set.
        The prior_mean_fn is passed to T3 dispatch but must not leak into PolicyDecision.args."""
        state = SharedState()
        reg   = _MockRegistry(state, design=_BASE_DESIGN)
        d     = DeterministicPolicy().next_action(reg)
        assert d.tool_name == "t4_orca3d_oracle"
        serialised = json.dumps(dataclasses.asdict(d))
        assert isinstance(serialised, str)

    def test_cold_start_decision_args_json_serialisable_without_design(self):
        """Cold start PolicyDecision args remain JSON-serialisable without design too."""
        state = SharedState()
        reg   = _MockRegistry(state, design=None)
        d     = DeterministicPolicy().next_action(reg)
        assert d.tool_name == "t4_orca3d_oracle"
        serialised = json.dumps(dataclasses.asdict(d))
        assert isinstance(serialised, str)


# ---------------------------------------------------------------------------
# Invariant — t3_bo_assistant is never an external decision
# ---------------------------------------------------------------------------

class TestNoExternalT3:
    """
    The key invariant of the new policy design: t3_bo_assistant must never
    be the tool_name of a PolicyDecision returned to the runtime.
    """

    def test_no_external_t3_in_empty_state(self):
        """Cold start must NOT return t3_bo_assistant as the outer decision."""
        state = SharedState()
        reg   = _MockRegistry(state)
        d     = DeterministicPolicy().next_action(reg)
        assert d.tool_name != "t3_bo_assistant"

    def test_no_external_t3_in_populated_state(self):
        """Steady state must NOT return t3_bo_assistant as the outer decision."""
        state = _state_with_obs_and_reflection()
        reg   = _MockRegistry(state)
        d     = DeterministicPolicy().next_action(reg)
        assert d.tool_name != "t3_bo_assistant"
