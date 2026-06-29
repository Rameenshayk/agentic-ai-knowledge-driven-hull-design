"""
tests/test_real_llm_policy.py — unit tests for RealLLMPolicy.

Design constraints:
  - No real API calls: requests.post is always mocked.
  - Valid JSON path → selects the LLM-chosen angle.
  - Invalid JSON / non-candidate angle → falls back to WeightedToolPolicy.
  - HTTP error → falls back to WeightedToolPolicy.
  - Missing env var → falls back to WeightedToolPolicy.
  - Selected angle always in the candidate list.
  - External tool names are exclusively t4_orca3d_oracle / t5_reflection / "".
  - --policy real-llm appears in the CLI help text.
"""

from __future__ import annotations

import json
import sys
import types
from argparse import ArgumentParser
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def _make_state(
    observations: list | None = None,
    reflections: list | None = None,
    candidate_angles: list[float] | None = None,
):
    """Return a minimal SharedState for testing."""
    from planing_hull_agent.state import SharedState, Observation, ReflectionRecord

    s = SharedState()
    if candidate_angles is not None:
        s.candidate_angles = list(candidate_angles)
    if observations:
        for obs in observations:
            s.add_observation(obs)
    if reflections:
        for r in reflections:
            s.add_reflection(r)
    return s


def _make_registry(state=None, speed_kn: float = 20.0):
    """
    Return a minimal ToolRegistry with all five tools registered.

    T3 always suggests 6.0°.  T1 returns a match at 6.0° with an
    'increasing' trend (so T1 weight is active and the test is not
    accidentally zeroing weights).  T2 returns a nominal resistance.
    T4 and T5 are no-ops (never called via the policy's outer decision
    in these unit tests because we intercept _try_llm / fallback).
    """
    from planing_hull_agent.state import SharedState, DesignConfig
    from planing_hull_agent.agent.registry import RegistryConfig, ToolRegistry

    if state is None:
        state = _make_state()

    design = DesignConfig(displacement_kg=3000.0, beam_m=3.5)
    config = RegistryConfig(speed_kn=speed_kn, design=design)
    registry = ToolRegistry(state=state, config=config)

    # T1 — returns a match at 6° with increasing trend
    def _t1(s, **kw):
        return {
            "status": "ok",
            "matches": [{
                "deadrise_deg": 6.0,
                "resistance_N": None,
                "metadata": {
                    "resistance_trend_with_deadrise": "increasing",
                    "trend_implication": "lower deadrise may be favourable",
                },
            }],
        }

    # T2 — returns a nominal resistance
    def _t2(s, **kw):
        deadrise = kw.get("deadrise_deg", 10.0)
        return {"status": "ok", "resistance_N": 7000.0 + deadrise * 50}

    # T3 — always suggests 6°
    def _t3(s, **kw):
        return {"status": "ok", "suggestion": {"deadrise_deg": 6.0}}

    # T4 / T5 — no-ops
    def _t4(s, **kw):
        return {"status": "not_found"}

    def _t5(s, **kw):
        return {"status": "ok"}

    registry.register("t1_case_retrieval", _t1)
    registry.register("t2_savitsky",       _t2)
    registry.register("t2_openplaning",    _t2)
    registry.register("t3_bo_assistant",   _t3)
    registry.register("t4_orca3d_oracle",  _t4)
    registry.register("t5_reflection",     _t5)

    return registry


def _make_llm_response(deadrise_deg: float, reason: str = "test") -> MagicMock:
    """Return a mock requests.Response whose json() yields a valid chat completion."""
    content = json.dumps({"deadrise_deg": deadrise_deg, "reason": reason})
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": content}}]
    }
    return mock_resp


_LLM_ENV = {
    "IDUN_BASE_URL": "https://fake.idun.ntnu.no/openai/v1",
    "IDUN_MODEL":    "mistral-7b-instruct",
    "IDUN_API_KEY":  "test-key-never-logged",
}


# ---------------------------------------------------------------------------
# Rule 1 — search complete (no API call)
# ---------------------------------------------------------------------------

class TestRule1SearchComplete:
    """When there are no unevaluated angles Rule 1 fires without calling the LLM."""

    def test_returns_empty_tool_name(self):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        state = _make_state(candidate_angles=[6.0])
        # Mark the only candidate as evaluated
        from planing_hull_agent.state import Observation
        obs = Observation(iteration=1, deadrise_deg=6.0, speed_kn=20.0, resistance=7000.0)
        state.add_observation(obs)

        registry = _make_registry(state=state)
        policy   = RealLLMPolicy()

        with patch("requests.post") as mock_post:
            decision = policy.next_action(registry)

        mock_post.assert_not_called()
        assert decision.tool_name == ""

    def test_reason_mentions_exhausted(self):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
        from planing_hull_agent.state import Observation

        state = _make_state(candidate_angles=[6.0])
        obs = Observation(iteration=1, deadrise_deg=6.0, speed_kn=20.0, resistance=7000.0)
        state.add_observation(obs)

        registry = _make_registry(state=state)
        decision = RealLLMPolicy().next_action(registry)
        assert "exhaust" in decision.reason.lower()


# ---------------------------------------------------------------------------
# Rule 2 — reflection needed (no API call)
# ---------------------------------------------------------------------------

class TestRule2ReflectionNeeded:
    """After a T4 evaluation without a matching reflection, T5 is dispatched."""

    def _state_needs_reflection(self) -> Any:
        from planing_hull_agent.state import Observation

        state = _make_state()
        obs = Observation(
            iteration=1, deadrise_deg=8.0, speed_kn=20.0, resistance=7500.0,
            tool_name="t4_orca3d_oracle", status="ok",
        )
        state.add_observation(obs)
        # No reflections added → Rule 2 should fire
        return state

    def test_dispatches_t5(self):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        state    = self._state_needs_reflection()
        registry = _make_registry(state=state)
        policy   = RealLLMPolicy()

        with patch("requests.post") as mock_post:
            decision = policy.next_action(registry)

        mock_post.assert_not_called()
        assert decision.tool_name == "t5_reflection"

    def test_does_not_call_api(self):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        state    = self._state_needs_reflection()
        registry = _make_registry(state=state)

        with patch("requests.post") as mock_post:
            RealLLMPolicy().next_action(registry)

        mock_post.assert_not_called()


# ---------------------------------------------------------------------------
# Rule 3 — valid LLM JSON selects candidate
# ---------------------------------------------------------------------------

class TestValidLLMResponse:
    """Successful API call with valid JSON should select the LLM-chosen angle."""

    def test_selects_llm_angle(self):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
        from planing_hull_agent.state import Observation, ReflectionRecord

        state = _make_state()
        obs   = Observation(iteration=1, deadrise_deg=8.0, speed_kn=20.0, resistance=7500.0)
        state.add_observation(obs)
        ref   = ReflectionRecord(
            iteration=1, hypothesis="h", trend="unknown", action_taken="eval"
        )
        state.add_reflection(ref)

        registry = _make_registry(state=state)
        policy   = RealLLMPolicy()

        mock_resp = _make_llm_response(deadrise_deg=6.0, reason="BO suggests 6°")
        with patch("requests.post", return_value=mock_resp) as mock_post:
            with patch.dict("os.environ", _LLM_ENV):
                decision = policy.next_action(registry)

        assert mock_post.called
        assert decision.tool_name == "t4_orca3d_oracle"
        assert abs(decision.args["deadrise_deg"] - 6.0) < 0.01

    def test_reason_contains_llm_label(self):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
        from planing_hull_agent.state import Observation, ReflectionRecord

        state = _make_state()
        obs = Observation(iteration=1, deadrise_deg=8.0, speed_kn=20.0, resistance=7500.0)
        state.add_observation(obs)
        state.add_reflection(
            ReflectionRecord(iteration=1, hypothesis="h", trend="t", action_taken="a")
        )
        registry = _make_registry(state=state)

        mock_resp = _make_llm_response(6.0, "BO agrees with T1")
        with patch("requests.post", return_value=mock_resp):
            with patch.dict("os.environ", _LLM_ENV):
                decision = RealLLMPolicy().next_action(registry)

        assert "LLM" in decision.reason

    def test_selected_angle_is_in_candidate_list(self):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
        from planing_hull_agent.state import Observation, ReflectionRecord

        state = _make_state()
        obs = Observation(iteration=1, deadrise_deg=8.0, speed_kn=20.0, resistance=7500.0)
        state.add_observation(obs)
        state.add_reflection(
            ReflectionRecord(iteration=1, hypothesis="h", trend="t", action_taken="a")
        )
        registry = _make_registry(state=state)

        candidates = state.unevaluated_angles()
        # LLM picks 4.0 (must be in the default candidate list)
        mock_resp = _make_llm_response(4.0)
        with patch("requests.post", return_value=mock_resp):
            with patch.dict("os.environ", _LLM_ENV):
                decision = RealLLMPolicy().next_action(registry)

        assert decision.args["deadrise_deg"] in candidates

    def test_cold_start_calls_api_without_prior_observations(self):
        """No observations yet (cold start): Rule 3 fires, API is called."""
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        registry  = _make_registry()          # no observations, no reflections
        mock_resp = _make_llm_response(6.0)

        with patch("requests.post", return_value=mock_resp):
            with patch.dict("os.environ", _LLM_ENV):
                decision = RealLLMPolicy().next_action(registry)

        assert decision.tool_name == "t4_orca3d_oracle"
        assert abs(decision.args["deadrise_deg"] - 6.0) < 0.01


# ---------------------------------------------------------------------------
# Fallback — invalid JSON
# ---------------------------------------------------------------------------

class TestInvalidJSONFallback:
    """Malformed LLM JSON must fall back to WeightedToolPolicy."""

    def _decision_with_content(self, content: str):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        state    = _make_state()
        registry = _make_registry(state=state)

        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": content}}]
        }
        with patch("requests.post", return_value=mock_resp):
            with patch.dict("os.environ", _LLM_ENV):
                return RealLLMPolicy().next_action(registry)

    def test_pure_gibberish(self):
        decision = self._decision_with_content("this is not json at all!")
        # Should fall back — tool_name still valid (T4 or T5 depending on state)
        assert decision.tool_name in ("t4_orca3d_oracle", "t5_reflection", "")

    def test_json_missing_deadrise_key(self):
        content  = json.dumps({"reason": "no deadrise here"})
        decision = self._decision_with_content(content)
        assert "fallback" in decision.reason.lower()

    def test_markdown_fenced_valid_json_succeeds(self):
        """Pass 2 (fence strip) should parse successfully — not a fallback."""
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        inner    = json.dumps({"deadrise_deg": 10.0, "reason": "via fence"})
        content  = f"```json\n{inner}\n```"

        state    = _make_state()
        registry = _make_registry(state=state)

        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": content}}]
        }
        with patch("requests.post", return_value=mock_resp):
            with patch.dict("os.environ", _LLM_ENV):
                decision = RealLLMPolicy().next_action(registry)

        assert decision.tool_name == "t4_orca3d_oracle"
        assert abs(decision.args["deadrise_deg"] - 10.0) < 0.01

    def test_json_embedded_in_prose_succeeds(self):
        """Pass 3 (first {...} block) should parse successfully."""
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        content  = (
            'I recommend the following angle: '
            '{"deadrise_deg": 12.0, "reason": "prose embedded"} '
            'because the resistance should be lower.'
        )
        state    = _make_state()
        registry = _make_registry(state=state)

        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": content}}]
        }
        with patch("requests.post", return_value=mock_resp):
            with patch.dict("os.environ", _LLM_ENV):
                decision = RealLLMPolicy().next_action(registry)

        assert decision.tool_name == "t4_orca3d_oracle"
        assert abs(decision.args["deadrise_deg"] - 12.0) < 0.01


# ---------------------------------------------------------------------------
# Fallback — angle not in candidate list
# ---------------------------------------------------------------------------

class TestInvalidAngleFallback:
    """LLM returning an angle outside the candidate list must fall back."""

    def test_out_of_range_angle_falls_back(self):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        state    = _make_state()
        registry = _make_registry(state=state)

        # Return 99.0° which is not a valid candidate
        mock_resp = _make_llm_response(99.0, "boundary extreme")
        with patch("requests.post", return_value=mock_resp):
            with patch.dict("os.environ", _LLM_ENV):
                decision = RealLLMPolicy().next_action(registry)

        assert "fallback" in decision.reason.lower()
        assert decision.tool_name in ("t4_orca3d_oracle", "t5_reflection", "")

    def test_fallback_angle_is_still_in_candidates(self):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        state      = _make_state()
        registry   = _make_registry(state=state)
        candidates = state.unevaluated_angles()

        mock_resp = _make_llm_response(99.0)
        with patch("requests.post", return_value=mock_resp):
            with patch.dict("os.environ", _LLM_ENV):
                decision = RealLLMPolicy().next_action(registry)

        if decision.tool_name == "t4_orca3d_oracle":
            assert decision.args["deadrise_deg"] in candidates

    def test_tolerance_boundary_exact_match(self):
        """An angle within ±0.5° of a candidate should resolve to that candidate."""
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        state    = _make_state()
        registry = _make_registry(state=state)

        # 6.3° is within 0.5° of the 6.0° candidate
        mock_resp = _make_llm_response(6.3)
        with patch("requests.post", return_value=mock_resp):
            with patch.dict("os.environ", _LLM_ENV):
                decision = RealLLMPolicy().next_action(registry)

        assert decision.tool_name == "t4_orca3d_oracle"
        assert abs(decision.args["deadrise_deg"] - 6.0) < 0.01


# ---------------------------------------------------------------------------
# Fallback — API / HTTP errors
# ---------------------------------------------------------------------------

class TestAPIErrorFallback:
    """Any requests exception must fall back gracefully."""

    def _fallback_on_error(self, side_effect):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
        import requests

        state    = _make_state()
        registry = _make_registry(state=state)

        with patch("requests.post", side_effect=side_effect):
            with patch.dict("os.environ", _LLM_ENV):
                return RealLLMPolicy().next_action(registry)

    def test_connection_error_falls_back(self):
        import requests as req_mod
        decision = self._fallback_on_error(req_mod.ConnectionError("unreachable"))
        assert "fallback" in decision.reason.lower()

    def test_timeout_falls_back(self):
        import requests as req_mod
        decision = self._fallback_on_error(req_mod.Timeout("timeout"))
        assert "fallback" in decision.reason.lower()

    def test_http_error_falls_back(self):
        mock_resp = MagicMock()
        import requests as req_mod
        mock_resp.raise_for_status.side_effect = req_mod.HTTPError("500 Server Error")
        mock_resp.json.return_value = {}

        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
        state    = _make_state()
        registry = _make_registry(state=state)

        with patch("requests.post", return_value=mock_resp):
            with patch.dict("os.environ", _LLM_ENV):
                decision = RealLLMPolicy().next_action(registry)

        assert "fallback" in decision.reason.lower()

    def test_fallback_reason_contains_exception_type(self):
        import requests as req_mod
        decision = self._fallback_on_error(req_mod.ConnectionError("down"))
        assert "ConnectionError" in decision.reason or "fallback" in decision.reason.lower()


# ---------------------------------------------------------------------------
# Fallback — missing environment variables
# ---------------------------------------------------------------------------

class TestMissingEnvVarFallback:
    """Missing IDUN_* env vars should trigger the fallback, not crash."""

    def _run_without_env(self):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        state    = _make_state()
        registry = _make_registry(state=state)

        # Patch os.environ to remove the required keys
        clean_env = {
            k: v for k, v in __import__("os").environ.items()
            if k not in ("IDUN_BASE_URL", "IDUN_MODEL", "IDUN_API_KEY")
        }
        with patch.dict("os.environ", clean_env, clear=True):
            return RealLLMPolicy().next_action(registry)

    def test_missing_base_url_falls_back(self):
        decision = self._run_without_env()
        assert "fallback" in decision.reason.lower()

    def test_fallback_tool_name_is_valid(self):
        decision = self._run_without_env()
        assert decision.tool_name in ("t4_orca3d_oracle", "t5_reflection", "")


# ---------------------------------------------------------------------------
# External tool names constraint
# ---------------------------------------------------------------------------

class TestExternalToolNames:
    """The policy must only issue T4, T5, or '' as external decisions."""

    _ALLOWED = frozenset({"t4_orca3d_oracle", "t5_reflection", ""})

    def test_valid_llm_response_gives_t4(self):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        registry  = _make_registry()
        mock_resp = _make_llm_response(6.0)

        with patch("requests.post", return_value=mock_resp):
            with patch.dict("os.environ", _LLM_ENV):
                decision = RealLLMPolicy().next_action(registry)

        assert decision.tool_name in self._ALLOWED

    def test_fallback_response_gives_allowed_name(self):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
        import requests as req_mod

        state    = _make_state()
        registry = _make_registry(state=state)

        with patch("requests.post", side_effect=req_mod.ConnectionError("down")):
            with patch.dict("os.environ", _LLM_ENV):
                decision = RealLLMPolicy().next_action(registry)

        assert decision.tool_name in self._ALLOWED

    def test_rule1_gives_empty_string(self):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
        from planing_hull_agent.state import Observation

        state = _make_state(candidate_angles=[6.0])
        state.add_observation(
            Observation(iteration=1, deadrise_deg=6.0, speed_kn=20.0, resistance=7000.0)
        )
        registry = _make_registry(state=state)
        decision = RealLLMPolicy().next_action(registry)
        assert decision.tool_name == ""

    def test_rule2_gives_t5(self):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
        from planing_hull_agent.state import Observation

        state = _make_state()
        state.add_observation(
            Observation(iteration=1, deadrise_deg=8.0, speed_kn=20.0, resistance=7500.0)
        )
        # No reflection added — Rule 2 should fire
        registry = _make_registry(state=state)

        with patch("requests.post") as mock_post:
            decision = RealLLMPolicy().next_action(registry)

        mock_post.assert_not_called()
        assert decision.tool_name == "t5_reflection"


# ---------------------------------------------------------------------------
# JSON extraction unit tests
# ---------------------------------------------------------------------------

class TestExtractJSON:
    """Direct tests of _extract_json with no network traffic."""

    def _policy(self):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
        return RealLLMPolicy()

    def test_raw_json_direct_parse(self):
        p = self._policy()
        result = p._extract_json('{"deadrise_deg": 8.0, "reason": "test"}')
        assert result["deadrise_deg"] == 8.0

    def test_markdown_fenced_json(self):
        p = self._policy()
        content = '```json\n{"deadrise_deg": 4.0, "reason": "fence"}\n```'
        result  = p._extract_json(content)
        assert result["deadrise_deg"] == 4.0

    def test_fence_without_language_tag(self):
        p = self._policy()
        content = '```\n{"deadrise_deg": 12.0, "reason": "no-lang"}\n```'
        result  = p._extract_json(content)
        assert result["deadrise_deg"] == 12.0

    def test_json_embedded_in_prose(self):
        p = self._policy()
        content = 'My recommendation is {"deadrise_deg": 10.0, "reason": "ok"} chosen.'
        result  = p._extract_json(content)
        assert result["deadrise_deg"] == 10.0

    def test_raises_on_pure_garbage(self):
        p = self._policy()
        with pytest.raises(ValueError, match="No valid JSON"):
            p._extract_json("completely unparseable garbage &$#@!")

    def test_raises_on_missing_deadrise_key(self):
        p = self._policy()
        with pytest.raises(ValueError, match="deadrise_deg"):
            p._extract_json('{"reason": "missing key"}')

    def test_raises_on_missing_reason_key(self):
        p = self._policy()
        with pytest.raises(ValueError, match="reason"):
            p._extract_json('{"deadrise_deg": 8.0}')


# ---------------------------------------------------------------------------
# Angle validation unit tests
# ---------------------------------------------------------------------------

class TestValidateAngle:
    """Direct tests of _validate_angle tolerance logic."""

    def _policy(self):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
        return RealLLMPolicy()

    def test_exact_match(self):
        p = self._policy()
        assert p._validate_angle(8.0, [2.0, 4.0, 6.0, 8.0, 10.0]) == 8.0

    def test_within_tolerance(self):
        p = self._policy()
        assert p._validate_angle(8.3, [2.0, 4.0, 6.0, 8.0, 10.0]) == 8.0

    def test_below_tolerance(self):
        p = self._policy()
        assert p._validate_angle(7.7, [2.0, 4.0, 6.0, 8.0, 10.0]) == 8.0

    def test_raises_on_out_of_range(self):
        p = self._policy()
        with pytest.raises(ValueError, match="not in the candidate list"):
            p._validate_angle(99.0, [2.0, 4.0, 6.0, 8.0])

    def test_raises_on_non_numeric(self):
        p = self._policy()
        with pytest.raises(ValueError, match="non-numeric"):
            p._validate_angle("best", [2.0, 4.0, 6.0])

    def test_integer_input_accepted(self):
        p = self._policy()
        assert p._validate_angle(6, [2.0, 4.0, 6.0, 8.0]) == 6.0


# ---------------------------------------------------------------------------
# CLI help text includes --policy real-llm
# ---------------------------------------------------------------------------

class TestCLIHelp:
    """Verify that run_agent.py exposes --policy real-llm."""

    def test_real_llm_in_choices(self):
        """Import the parser builder and check the allowed choices."""
        sys.path.insert(0, str(
            __import__("pathlib").Path(__file__).parent.parent / "scripts"
        ))
        try:
            import run_agent
        except ImportError:
            pytest.skip("run_agent not importable — skipping CLI help test")
        finally:
            sys.path.pop(0)

        parser: ArgumentParser = run_agent._build_parser()
        # Find the --policy argument
        policy_action = next(
            (a for a in parser._actions if "--policy" in (a.option_strings or [])),
            None,
        )
        assert policy_action is not None, "--policy argument not found in parser"
        assert "real-llm" in (policy_action.choices or []), (
            f"'real-llm' not in --policy choices: {policy_action.choices}"
        )

    def test_real_llm_description_in_help_text(self):
        """The help string for --policy should describe the real-llm option."""
        sys.path.insert(0, str(
            __import__("pathlib").Path(__file__).parent.parent / "scripts"
        ))
        try:
            import run_agent
        except ImportError:
            pytest.skip("run_agent not importable — skipping CLI help test")
        finally:
            sys.path.pop(0)

        parser: ArgumentParser = run_agent._build_parser()
        policy_action = next(
            (a for a in parser._actions if "--policy" in (a.option_strings or [])),
            None,
        )
        assert policy_action is not None
        assert "real-llm" in (policy_action.help or "").lower() or \
               "RealLLM" in (policy_action.help or ""), (
            "Help text for --policy does not mention real-llm"
        )


# ---------------------------------------------------------------------------
# is_complete
# ---------------------------------------------------------------------------

class TestIsComplete:
    def test_not_complete_when_candidates_remain(self):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
        state = _make_state()
        assert RealLLMPolicy().is_complete(state) is False

    def test_complete_when_all_evaluated(self):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
        from planing_hull_agent.state import Observation

        state = _make_state(candidate_angles=[6.0])
        state.add_observation(
            Observation(iteration=1, deadrise_deg=6.0, speed_kn=20.0, resistance=7000.0)
        )
        assert RealLLMPolicy().is_complete(state) is True


# ---------------------------------------------------------------------------
# Speed kn is forwarded in T4 args
# ---------------------------------------------------------------------------

class TestSpeedKnForwarded:
    def test_speed_kn_in_t4_args(self):
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        registry  = _make_registry(speed_kn=28.0)
        mock_resp = _make_llm_response(6.0)

        with patch("requests.post", return_value=mock_resp):
            with patch.dict("os.environ", _LLM_ENV):
                decision = RealLLMPolicy().next_action(registry)

        if decision.tool_name == "t4_orca3d_oracle":
            assert abs(decision.args.get("speed_kn", 0) - 28.0) < 0.01


# ---------------------------------------------------------------------------
# Reprompt-once for off-list angles
# ---------------------------------------------------------------------------

class TestRepromptOnce:
    """
    When the LLM returns a value not in the discrete candidate list
    (e.g. 5.0 between 4.0 and 6.0), RealLLMPolicy issues one correction
    turn and re-validates.

    If the reprompt response is valid → PolicyDecision with
    ``"after reprompt"`` in the reason.
    If the reprompt response is also invalid → fallback to WeightedToolPolicy
    (``"fallback"`` in reason).
    """

    _CANDIDATES = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0]

    def _make_registry_with_candidates(self, candidates):
        from planing_hull_agent.state import SharedState
        state = _make_state(candidate_angles=candidates)
        return _make_registry(state=state)

    def test_off_list_triggers_reprompt(self):
        """When first response is off-list, a second API call (reprompt) is made."""
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        registry = self._make_registry_with_candidates(self._CANDIDATES)
        # First call returns interpolated 5.0°; second call returns valid 4.0°.
        bad_resp  = _make_llm_response(5.0,  reason="interpolated")
        good_resp = _make_llm_response(4.0,  reason="corrected pick")

        with patch("requests.post", side_effect=[bad_resp, good_resp]) as mock_post:
            with patch.dict("os.environ", _LLM_ENV):
                decision = RealLLMPolicy().next_action(registry)

        assert mock_post.call_count == 2, (
            "Expected exactly 2 API calls (initial + reprompt)"
        )
        assert decision.tool_name == "t4_orca3d_oracle"
        assert abs(decision.args["deadrise_deg"] - 4.0) < 0.01

    def test_reprompt_reason_contains_reprompt_label(self):
        """Decision reason must mention that reprompting occurred."""
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        registry  = self._make_registry_with_candidates(self._CANDIDATES)
        bad_resp  = _make_llm_response(5.0)
        good_resp = _make_llm_response(6.0, reason="after correction")

        with patch("requests.post", side_effect=[bad_resp, good_resp]):
            with patch.dict("os.environ", _LLM_ENV):
                decision = RealLLMPolicy().next_action(registry)

        assert "reprompt" in decision.reason.lower(), (
            f"Expected 'reprompt' in reason, got: {decision.reason}"
        )

    def test_reprompt_angle_is_in_candidates(self):
        """After reprompt, the selected angle must be in the candidate list."""
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        registry  = self._make_registry_with_candidates(self._CANDIDATES)
        bad_resp  = _make_llm_response(5.0)
        good_resp = _make_llm_response(8.0, reason="valid choice")

        with patch("requests.post", side_effect=[bad_resp, good_resp]):
            with patch.dict("os.environ", _LLM_ENV):
                decision = RealLLMPolicy().next_action(registry)

        assert decision.tool_name == "t4_orca3d_oracle"
        assert decision.args["deadrise_deg"] in self._CANDIDATES

    def test_reprompt_fails_falls_back(self):
        """When both initial and reprompt responses are off-list → fallback."""
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        registry = self._make_registry_with_candidates(self._CANDIDATES)
        # Both responses return invalid intermediate angles.
        bad_resp1 = _make_llm_response(5.0, reason="still wrong")
        bad_resp2 = _make_llm_response(3.0, reason="still wrong again")

        with patch("requests.post", side_effect=[bad_resp1, bad_resp2]):
            with patch.dict("os.environ", _LLM_ENV):
                decision = RealLLMPolicy().next_action(registry)

        assert "fallback" in decision.reason.lower(), (
            f"Expected fallback after double failure, got: {decision.reason}"
        )

    def test_valid_first_response_no_reprompt(self):
        """When first response is valid, no reprompt call is made."""
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        registry = self._make_registry_with_candidates(self._CANDIDATES)
        good_resp = _make_llm_response(6.0, reason="first pick valid")

        with patch("requests.post", return_value=good_resp) as mock_post:
            with patch.dict("os.environ", _LLM_ENV):
                decision = RealLLMPolicy().next_action(registry)

        assert mock_post.call_count == 1, "No reprompt should occur for a valid first response"
        assert decision.tool_name == "t4_orca3d_oracle"
        assert "reprompt" not in decision.reason.lower()

    def test_reprompt_message_contains_candidate_list(self):
        """The reprompt user-turn must echo the exact candidate list."""
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        registry  = self._make_registry_with_candidates(self._CANDIDATES)
        bad_resp  = _make_llm_response(5.0)
        good_resp = _make_llm_response(4.0)

        with patch("requests.post", side_effect=[bad_resp, good_resp]) as mock_post:
            with patch.dict("os.environ", _LLM_ENV):
                RealLLMPolicy().next_action(registry)

        # Second call is the reprompt; check its messages for the candidate list
        assert mock_post.call_count == 2
        reprompt_payload = mock_post.call_args_list[1].kwargs.get("json", {})
        reprompt_messages = reprompt_payload.get("messages", [])
        # Last user message in the reprompt should mention the candidate list
        last_user_content = next(
            (m["content"] for m in reversed(reprompt_messages)
             if m["role"] == "user"),
            "",
        )
        # Candidate values should appear in the correction turn
        assert "4.0" in last_user_content or "6.0" in last_user_content, (
            f"Reprompt message should contain candidate list: {last_user_content[:200]}"
        )

    def test_prompt_contains_exact_list_warning(self):
        """User prompt must warn against interpolation and echo the candidate list."""
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        registry  = self._make_registry_with_candidates(self._CANDIDATES)
        good_resp = _make_llm_response(6.0)

        with patch("requests.post", return_value=good_resp) as mock_post:
            with patch.dict("os.environ", _LLM_ENV):
                RealLLMPolicy().next_action(registry)

        payload       = mock_post.call_args.kwargs.get("json", {})
        messages      = payload.get("messages", [])
        user_content  = next(
            m["content"] for m in messages if m["role"] == "user"
        )
        # Should explicitly warn about interpolation
        assert "interpolat" in user_content.lower() or "NOT" in user_content, (
            "Prompt must warn against interpolation"
        )
        # Candidate list must appear near the JSON instruction
        for c in [4.0, 6.0, 8.0]:
            assert str(c) in user_content, (
                f"Candidate {c} should appear in the user prompt"
            )


# ---------------------------------------------------------------------------
# Episodic memory injection into LLM prompt
# ---------------------------------------------------------------------------

class TestEpisodicMemoryInPrompt:
    """
    The LLM user prompt must include a RECENT EPISODIC MEMORY section.

    When observations and reflections exist the section must contain real
    content from summarize_recent().  When no memory exists it must contain
    the sentinel string so the LLM always sees the section header.
    """

    def _user_content_from_api_call(self, mock_post) -> str:
        payload  = mock_post.call_args.kwargs.get("json", {})
        messages = payload.get("messages", [])
        return next(m["content"] for m in messages if m["role"] == "user")

    def test_prompt_contains_episodic_section_header(self):
        """User prompt always includes the RECENT EPISODIC MEMORY header."""
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy

        registry  = _make_registry()           # no observations — cold start
        mock_resp = _make_llm_response(6.0)

        with patch("requests.post", return_value=mock_resp) as mock_post:
            with patch.dict("os.environ", _LLM_ENV):
                RealLLMPolicy().next_action(registry)

        user_content = self._user_content_from_api_call(mock_post)
        assert "RECENT EPISODIC MEMORY" in user_content

    def test_prompt_contains_sentinel_when_no_memory(self):
        """With no observations or reflections the sentinel string must appear."""
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
        from planing_hull_agent.memory.episodic_memory import EpisodicMemory

        registry  = _make_registry()           # no observations, no reflections
        mock_resp = _make_llm_response(6.0)

        with patch("requests.post", return_value=mock_resp) as mock_post:
            with patch.dict("os.environ", _LLM_ENV):
                RealLLMPolicy().next_action(registry)

        user_content = self._user_content_from_api_call(mock_post)
        # EpisodicMemory.summarize_recent returns this sentinel when empty
        assert "No episodic memory recorded yet." in user_content

    def test_prompt_contains_observation_summary_when_memory_exists(self):
        """After a T4 + T5 cycle the prompt must show the observation in the memory section."""
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
        from planing_hull_agent.state import Observation, ReflectionRecord

        state = _make_state()
        state.add_observation(
            Observation(
                iteration=1, deadrise_deg=8.0, speed_kn=20.0,
                resistance=7500.0, status="ok",
            )
        )
        state.add_reflection(
            ReflectionRecord(
                iteration=1,
                hypothesis="Current evaluation is the best resistance observed so far.",
                trend="insufficient history to determine trend",
                action_taken="eval",
            )
        )

        registry  = _make_registry(state=state)
        mock_resp = _make_llm_response(6.0)

        with patch("requests.post", return_value=mock_resp) as mock_post:
            with patch.dict("os.environ", _LLM_ENV):
                RealLLMPolicy().next_action(registry)

        user_content = self._user_content_from_api_call(mock_post)

        # The episodic section must mention the deadrise and resistance from the obs
        assert "8.0" in user_content          # deadrise_deg
        assert "7500" in user_content         # resistance value from summarize_recent
        # The reflection hypothesis must appear
        assert "best resistance" in user_content.lower()

    def test_decision_carries_episodic_memory_excerpt(self):
        """
        PolicyDecision.episodic_memory_excerpt must be non-empty and contain
        the observation data when state has observations and reflections.
        It is also propagated to RuntimeStep via the runtime.
        """
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
        from planing_hull_agent.state import Observation, ReflectionRecord

        state = _make_state()
        state.add_observation(
            Observation(
                iteration=1, deadrise_deg=8.0, speed_kn=20.0,
                resistance=7500.0, status="ok",
            )
        )
        state.add_reflection(
            ReflectionRecord(
                iteration=1,
                hypothesis="Current evaluation is the best resistance observed so far.",
                trend="insufficient history to determine trend",
                action_taken="eval",
            )
        )

        registry  = _make_registry(state=state)
        mock_resp = _make_llm_response(6.0)

        with patch("requests.post", return_value=mock_resp):
            with patch.dict("os.environ", _LLM_ENV):
                decision = RealLLMPolicy().next_action(registry)

        assert decision.tool_name == "t4_orca3d_oracle", (
            "Expected T4 decision (reflection already exists for iter 1)"
        )
        assert decision.episodic_memory_excerpt != "", (
            "episodic_memory_excerpt must be non-empty when obs/reflections exist"
        )
        assert "8.0" in decision.episodic_memory_excerpt, (
            "excerpt must contain the deadrise angle from the observation"
        )
        assert "7500" in decision.episodic_memory_excerpt, (
            "excerpt must contain the resistance value from the observation"
        )

    def test_episodic_section_precedes_oracle_section(self):
        """RECENT EPISODIC MEMORY must appear before ORACLE EVALUATIONS in the prompt."""
        from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
        from planing_hull_agent.state import Observation, ReflectionRecord

        state = _make_state()
        state.add_observation(
            Observation(iteration=1, deadrise_deg=6.0, speed_kn=20.0, resistance=7200.0)
        )
        state.add_reflection(
            ReflectionRecord(iteration=1, hypothesis="h", trend="t", action_taken="a")
        )

        registry  = _make_registry(state=state)
        mock_resp = _make_llm_response(10.0)

        with patch("requests.post", return_value=mock_resp) as mock_post:
            with patch.dict("os.environ", _LLM_ENV):
                RealLLMPolicy().next_action(registry)

        user_content = self._user_content_from_api_call(mock_post)
        mem_pos    = user_content.find("RECENT EPISODIC MEMORY")
        oracle_pos = user_content.find("ORACLE EVALUATIONS")
        assert mem_pos != -1,    "RECENT EPISODIC MEMORY section not found"
        assert oracle_pos != -1, "ORACLE EVALUATIONS section not found"
        assert mem_pos < oracle_pos, (
            "RECENT EPISODIC MEMORY should appear before ORACLE EVALUATIONS"
        )
