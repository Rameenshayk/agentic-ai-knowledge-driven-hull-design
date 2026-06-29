"""
tests/test_llm_policy.py — unit tests for agent/llm_policy.py.

Uses lightweight mock registry objects built inline.
No CSV files; no LLM; no ollama.

Structure
---------
TestColdStart           — T1/T2/T3 are called; outer decision is T4
TestReasonString        — reason strings contain required information
TestStateTransitions    — T5 → T4 sequencing; completion
TestFallback            — T3-fail → T1; both-fail → terminate
TestInvariants          — no external T1/T2/T3; JSON; no LLM imports
TestConsistency         — agrees with DeterministicPolicy on T4 angle
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from planing_hull_agent.state import Observation, ReflectionRecord, SharedState
from planing_hull_agent.agent.policy import PolicyDecision
from planing_hull_agent.agent.llm_policy import LLMStylePolicy


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------

class _MockDesign:
    """Minimal DesignConfig stand-in."""
    displacement_kg = 3000.0
    beam_m          = 3.5
    rho_kg_m3       = 1025.0


_BASE_DESIGN = _MockDesign()


class _MockConfig:
    """Minimal RegistryConfig stand-in."""
    def __init__(
        self,
        speed_kn: float = 25.0,
        design: _MockDesign | None = None,
    ) -> None:
        self.speed_kn            = speed_kn
        self.design              = design
        self.kappa               = 2.0
        self.early_stop_patience = None


class _MockRegistry:
    """
    Lightweight registry double for LLMStylePolicy tests.

    Pre-configures responses for T1, T2, and T3.  Records every dispatch
    call so tests can assert on which tools were called internally.
    All other tools return status="ok".
    """

    _DEFAULT_T1 = {
        "status":  "ok",
        "matches": [{"deadrise_deg": 8.0, "resistance_N": 8200.0, "speed_kn": 25.0}],
    }
    _DEFAULT_T2 = {"status": "ok", "resistance_N": 7800.0}
    _DEFAULT_T3 = {
        "status":     "ok",
        "suggestion": {"deadrise_deg": 6.0, "reason": "lowest UCB acquisition score"},
    }

    def __init__(
        self,
        state: SharedState | None = None,
        *,
        speed_kn:    float                = 25.0,
        design:      _MockDesign | None   = None,
        t1_response: dict | None          = None,
        t2_response: dict | None          = None,
        t3_response: dict | None          = None,
    ) -> None:
        self.state  = state or SharedState()
        self.config = _MockConfig(speed_kn=speed_kn, design=design)
        self._t1    = t1_response if t1_response is not None else self._DEFAULT_T1
        self._t2    = t2_response if t2_response is not None else self._DEFAULT_T2
        self._t3    = t3_response if t3_response is not None else self._DEFAULT_T3
        self.dispatch_calls: list[tuple[str, dict]] = []

    def dispatch(self, tool_name: str, args: dict) -> dict:
        self.dispatch_calls.append((tool_name, dict(args)))
        if tool_name == "t1_case_retrieval":
            return self._t1
        if tool_name == "t2_savitsky":
            return self._t2
        if tool_name == "t3_bo_assistant":
            return self._t3
        return {"status": "ok"}

    def make_prior_fn(self):
        """Return a trivial prior when design is set; else None."""
        if self.config.design is None:
            return None
        return lambda *, deadrise_deg, speed_kn: {
            "resistance_N": 5000.0 + deadrise_deg * 100.0
        }

    def dispatched(self, tool_name: str) -> bool:
        """Return True if *tool_name* was dispatched at least once."""
        return any(name == tool_name for name, _ in self.dispatch_calls)


# ---------------------------------------------------------------------------
# Fixture factories
# ---------------------------------------------------------------------------

def _obs(iteration: int, deadrise_deg: float, resistance: float = 7800.0) -> Observation:
    return Observation(
        iteration    = iteration,
        deadrise_deg = deadrise_deg,
        speed_kn     = 25.0,
        resistance   = resistance,
    )


def _reflection(iteration: int) -> ReflectionRecord:
    return ReflectionRecord(
        iteration    = iteration,
        hypothesis   = "test",
        trend        = "test",
        action_taken = "test",
    )


def _state_with_obs_and_reflection(
    deadrise_deg: float = 6.0,
    iteration:    int   = 1,
) -> SharedState:
    state = SharedState()
    state.add_observation(_obs(iteration=iteration, deadrise_deg=deadrise_deg))
    state.add_reflection(_reflection(iteration=iteration))
    return state


# ---------------------------------------------------------------------------
# Cold start — T1, T2, T3 called internally; outer decision is T4
# ---------------------------------------------------------------------------

class TestColdStart:
    def test_calls_t1_internally(self):
        """Cold start must dispatch t1_case_retrieval internally."""
        reg = _MockRegistry()
        LLMStylePolicy().next_action(reg)
        assert reg.dispatched("t1_case_retrieval")

    def test_calls_t3_internally(self):
        """Cold start must dispatch t3_bo_assistant internally."""
        reg = _MockRegistry()
        LLMStylePolicy().next_action(reg)
        assert reg.dispatched("t3_bo_assistant")

    def test_calls_t2_internally_when_design_set(self):
        """T2 must be dispatched when registry.config.design is not None."""
        reg = _MockRegistry(design=_BASE_DESIGN)
        LLMStylePolicy().next_action(reg)
        assert reg.dispatched("t2_savitsky")

    def test_t2_not_called_when_design_none(self):
        """T2 must be skipped when registry.config.design is None."""
        reg = _MockRegistry(design=None)
        LLMStylePolicy().next_action(reg)
        assert not reg.dispatched("t2_savitsky")

    def test_cold_start_returns_t4_orca3d_oracle(self):
        """Cold start outer decision must be t4_orca3d_oracle."""
        reg = _MockRegistry()
        d   = LLMStylePolicy().next_action(reg)
        assert d.tool_name == "t4_orca3d_oracle"

    def test_cold_start_args_contain_deadrise_deg(self):
        """Outer t4 decision must carry the chosen candidate angle."""
        reg = _MockRegistry()
        d   = LLMStylePolicy().next_action(reg)
        assert "deadrise_deg" in d.args

    def test_cold_start_args_contain_speed_kn(self):
        reg = _MockRegistry(speed_kn=28.0)
        d   = LLMStylePolicy().next_action(reg)
        assert d.args["speed_kn"] == 28.0

    def test_cold_start_prefers_bo_suggestion(self):
        """When T3 succeeds, the BO-suggested angle is chosen as candidate."""
        reg = _MockRegistry(t3_response={
            "status":     "ok",
            "suggestion": {"deadrise_deg": 14.0, "reason": "test"},
        })
        d = LLMStylePolicy().next_action(reg)
        assert d.args["deadrise_deg"] == 14.0


# ---------------------------------------------------------------------------
# Reason string — T1/T2/T3 contributions + decision justification
# ---------------------------------------------------------------------------

class TestReasonString:
    def _reason(self, **kwargs) -> str:
        reg = _MockRegistry(**kwargs)
        return LLMStylePolicy().next_action(reg).reason

    def test_reason_mentions_t1_retrieval(self):
        assert "T1" in self._reason()

    def test_reason_contains_t1_deadrise_angle(self):
        """Reason must include the exact deadrise angle from the T1 nearest match."""
        reg = _MockRegistry(t1_response={
            "status":  "ok",
            "matches": [{"deadrise_deg": 10.0, "resistance_N": 8300.0}],
        })
        d = LLMStylePolicy().next_action(reg)
        assert "10.0" in d.reason

    def test_reason_contains_t2_resistance_when_design_set(self):
        """When T2 succeeds, its resistance estimate must appear in the reason."""
        reg = _MockRegistry(
            design      = _BASE_DESIGN,
            t2_response = {"status": "ok", "resistance_N": 7650.0},
        )
        d = LLMStylePolicy().next_action(reg)
        assert "7650" in d.reason

    def test_reason_contains_t3_bo_angle(self):
        """Reason must include the BO-suggested angle."""
        reg = _MockRegistry(t3_response={
            "status":     "ok",
            "suggestion": {"deadrise_deg": 12.0, "reason": "test"},
        })
        d = LLMStylePolicy().next_action(reg)
        assert "12.0" in d.reason

    def test_reason_mentions_t3_bo(self):
        assert "T3" in self._reason()

    def test_reason_explains_why_bo_was_followed(self):
        """Reason must state that the BO suggestion was followed."""
        reason = self._reason()
        assert "Following BO" in reason or "BO suggestion" in reason

    def test_reason_mentions_savitsky_when_design_set(self):
        reason = self._reason(design=_BASE_DESIGN)
        assert "Savitsky" in reason or "T2" in reason

    def test_reason_notes_t2_unavailable_when_design_none(self):
        """When design is None, reason must explain T2 was skipped."""
        reason = self._reason(design=None)
        assert "design not configured" in reason or "T2 Savitsky: no estimate" in reason


# ---------------------------------------------------------------------------
# State transitions — T5 after T4; T4 after reflection; completion
# ---------------------------------------------------------------------------

class TestStateTransitions:
    def test_after_evaluation_returns_t5_reflection(self):
        """An observation with no matching reflection must trigger T5."""
        state = SharedState()
        state.add_observation(_obs(iteration=1, deadrise_deg=6.0))
        reg = _MockRegistry(state=state)
        d   = LLMStylePolicy().next_action(reg)
        assert d.tool_name == "t5_reflection"

    def test_after_reflection_returns_t4_again(self):
        """After a reflection is recorded, the policy must return T4."""
        state = _state_with_obs_and_reflection()
        reg   = _MockRegistry(state=state)
        d     = LLMStylePolicy().next_action(reg)
        assert d.tool_name == "t4_orca3d_oracle"

    def test_steady_state_still_calls_t1_and_t3_internally(self):
        """After obs + reflection, T1 and T3 must still be dispatched internally."""
        state = _state_with_obs_and_reflection()
        reg   = _MockRegistry(state=state)
        LLMStylePolicy().next_action(reg)
        assert reg.dispatched("t1_case_retrieval")
        assert reg.dispatched("t3_bo_assistant")

    def test_completion_returns_blank_tool_name(self):
        """Exhausted search space must return PolicyDecision with tool_name=''."""
        state = SharedState()
        for angle in list(state.candidate_angles):
            state.add_observation(_obs(iteration=1, deadrise_deg=angle))
        reg = _MockRegistry(state=state)
        d   = LLMStylePolicy().next_action(reg)
        assert d.tool_name == ""

    def test_completion_args_are_empty(self):
        state = SharedState()
        for angle in list(state.candidate_angles):
            state.add_observation(_obs(iteration=1, deadrise_deg=angle))
        reg = _MockRegistry(state=state)
        d   = LLMStylePolicy().next_action(reg)
        assert d.args == {}

    def test_completion_fires_before_reflection_rule(self):
        """Even with pending reflection, exhausted state must return blank tool."""
        state = SharedState()
        for angle in list(state.candidate_angles):
            state.add_observation(_obs(iteration=1, deadrise_deg=angle))
        # No reflections added — Rule 2 would fire if Rule 1 did not.
        reg = _MockRegistry(state=state)
        d   = LLMStylePolicy().next_action(reg)
        assert d.tool_name == ""


# ---------------------------------------------------------------------------
# Fallback logic — T3 failure and combined T3+T1 failure
# ---------------------------------------------------------------------------

class TestFallback:
    def test_t3_fail_falls_back_to_t1_angle(self):
        """When T3 returns non-ok, the T1 nearest-case angle must be used."""
        reg = _MockRegistry(
            t1_response = {
                "status":  "ok",
                "matches": [{"deadrise_deg": 10.0, "resistance_N": 8300.0}],
            },
            t3_response = {"status": "error", "message": "GP fitting failed"},
        )
        d = LLMStylePolicy().next_action(reg)
        assert d.tool_name == "t4_orca3d_oracle"
        assert d.args["deadrise_deg"] == 10.0

    def test_t3_no_suggestion_falls_back_to_t1_angle(self):
        """T3 returning ok but empty suggestion must also fall back to T1."""
        reg = _MockRegistry(
            t1_response = {
                "status":  "ok",
                "matches": [{"deadrise_deg": 12.0, "resistance_N": 8500.0}],
            },
            t3_response = {"status": "ok", "suggestion": {}},
        )
        d = LLMStylePolicy().next_action(reg)
        assert d.tool_name == "t4_orca3d_oracle"
        assert d.args["deadrise_deg"] == 12.0

    def test_t3_and_t1_both_fail_terminates(self):
        """When neither T3 nor T1 can suggest an angle, return blank tool."""
        reg = _MockRegistry(
            t1_response = {"status": "empty", "matches": []},
            t3_response = {"status": "error", "message": "T3 failed"},
        )
        d = LLMStylePolicy().next_action(reg)
        assert d.tool_name == ""

    def test_fallback_reason_mentions_t3_unavailable(self):
        """Fallback reason must explain T3 was unavailable."""
        reg = _MockRegistry(
            t1_response = {
                "status":  "ok",
                "matches": [{"deadrise_deg": 10.0, "resistance_N": 8300.0}],
            },
            t3_response = {"status": "error"},
        )
        d = LLMStylePolicy().next_action(reg)
        assert "T3" in d.reason or "fallback" in d.reason.lower() or "unavailable" in d.reason


# ---------------------------------------------------------------------------
# Invariants — no external T1/T2/T3; JSON; no LLM imports
# ---------------------------------------------------------------------------

class TestInvariants:
    def test_no_external_t1_decision(self):
        """Policy must never return t1_case_retrieval as outer decision."""
        for state_fn in [
            lambda: SharedState(),
            lambda: _state_with_obs_and_reflection(),
        ]:
            reg = _MockRegistry(state=state_fn())
            d   = LLMStylePolicy().next_action(reg)
            assert d.tool_name != "t1_case_retrieval"

    def test_no_external_t2_decision(self):
        """Policy must never return t2_savitsky as outer decision."""
        for state_fn in [
            lambda: SharedState(),
            lambda: _state_with_obs_and_reflection(),
        ]:
            reg = _MockRegistry(state=state_fn(), design=_BASE_DESIGN)
            d   = LLMStylePolicy().next_action(reg)
            assert d.tool_name != "t2_savitsky"

    def test_no_external_t3_decision(self):
        """Policy must never return t3_bo_assistant as outer decision."""
        for state_fn in [
            lambda: SharedState(),
            lambda: _state_with_obs_and_reflection(),
        ]:
            reg = _MockRegistry(state=state_fn())
            d   = LLMStylePolicy().next_action(reg)
            assert d.tool_name != "t3_bo_assistant"

    def test_cold_start_decision_json_serialisable(self):
        """T4 PolicyDecision args must not contain non-serialisable objects."""
        reg = _MockRegistry(design=_BASE_DESIGN)
        d   = LLMStylePolicy().next_action(reg)
        assert d.tool_name == "t4_orca3d_oracle"
        serialised = json.dumps(dataclasses.asdict(d))
        assert isinstance(serialised, str)

    def test_t5_decision_json_serialisable(self):
        """T5 PolicyDecision must also be JSON-serialisable."""
        state = SharedState()
        state.add_observation(_obs(iteration=1, deadrise_deg=6.0))
        reg = _MockRegistry(state=state)
        d   = LLMStylePolicy().next_action(reg)
        assert d.tool_name == "t5_reflection"
        serialised = json.dumps(dataclasses.asdict(d))
        assert isinstance(serialised, str)

    def test_no_llm_imports_in_module_source(self):
        """llm_policy.py must not import ollama or any LLM client."""
        import importlib.util
        from pathlib import Path
        spec = importlib.util.find_spec("planing_hull_agent.agent.llm_policy")
        assert spec is not None, "llm_policy module not found"
        src = Path(spec.origin).read_text()
        assert "import ollama" not in src, "ollama import found in llm_policy.py"
        assert "from ollama" not in src,   "ollama import found in llm_policy.py"
        assert "openai" not in src,        "openai import found in llm_policy.py"
        assert "anthropic" not in src,     "anthropic import found in llm_policy.py"


# ---------------------------------------------------------------------------
# Consistency — agrees with DeterministicPolicy on T4 candidate angle
# ---------------------------------------------------------------------------

class TestConsistency:
    def test_same_t4_angle_as_deterministic_policy_when_t3_ok(self):
        """Both policies choose the same T4 angle when T3 returns the same suggestion.

        LLMStylePolicy adds T1/T2 context to the reason but the decision
        angle is determined by T3, so it must agree with DeterministicPolicy.
        """
        from planing_hull_agent.agent.policy import DeterministicPolicy

        t3_resp = {
            "status":     "ok",
            "suggestion": {"deadrise_deg": 6.0, "reason": "test"},
        }

        reg_llm = _MockRegistry(t3_response=t3_resp)
        reg_det = _MockRegistry(t3_response=t3_resp)

        d_llm = LLMStylePolicy().next_action(reg_llm)
        d_det = DeterministicPolicy().next_action(reg_det)

        assert d_llm.tool_name == "t4_orca3d_oracle"
        assert d_det.tool_name == "t4_orca3d_oracle"
        assert d_llm.args["deadrise_deg"] == d_det.args["deadrise_deg"]

    def test_llm_policy_reason_richer_than_deterministic(self):
        """LLMStylePolicy reason must mention T1 and T2; DeterministicPolicy need not."""
        from planing_hull_agent.agent.policy import DeterministicPolicy

        reg_llm = _MockRegistry(design=_BASE_DESIGN)
        reg_det = _MockRegistry(design=_BASE_DESIGN)

        d_llm = LLMStylePolicy().next_action(reg_llm)
        d_det = DeterministicPolicy().next_action(reg_det)

        # LLM reason must mention T1 retrieval and T2 Savitsky
        assert "T1" in d_llm.reason
        assert "T2" in d_llm.reason or "Savitsky" in d_llm.reason

        # Both agree on tool name
        assert d_llm.tool_name == d_det.tool_name == "t4_orca3d_oracle"
