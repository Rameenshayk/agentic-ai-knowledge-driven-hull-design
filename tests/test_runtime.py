"""
tests/test_runtime.py — unit tests for agent/runtime.py.

Uses lightweight mock registry and policy objects built inline.
No CSV files; no LLM; no ollama.
"""

import dataclasses
import json

import pytest

from planing_hull_agent.agent.policy import PolicyDecision
from planing_hull_agent.agent.runtime import (
    DeterministicRuntime,
    RuntimeResult,
    RuntimeStep,
    _local_confidence_can_stop,
    _neighbours_of_best,
    _promising_region,
    _MIN_ORACLE_EVALS,
)
from planing_hull_agent.state import CaseRecord, Observation, SharedState


# ---------------------------------------------------------------------------
# Mock helpers (spec-prescribed base objects)
# ---------------------------------------------------------------------------

class _MockConfig:
    """Minimal config stub: early stopping disabled by default."""
    early_stop_patience = None


class MockRegistry:
    """Registry double: records dispatch calls, always returns ok."""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.config = _MockConfig()

    def dispatch(self, tool_name: str, args: dict) -> dict:
        self.calls.append((tool_name, args))
        return {"status": "ok"}


class MockPolicy:
    """Policy double: always recommends the same tool."""

    def next_action(self, registry) -> PolicyDecision:
        return PolicyDecision(
            tool_name="t1_case_retrieval",
            args={"deadrise_deg": 4.0},
            reason="test",
        )


# ---------------------------------------------------------------------------
# Additional mock variants for specific scenarios
# ---------------------------------------------------------------------------

class _ImmediateCompletePolicy:
    """Signals completion on the very first call."""

    def next_action(self, registry) -> PolicyDecision:
        return PolicyDecision(tool_name="", args={}, reason="Search space exhausted.")


class _NStepsThenCompletePolicy:
    """
    Returns a real tool for the first *n* calls, then signals completion.

    Allows setting up a run with a known number of steps.
    """

    def __init__(self, n: int, tool_name: str = "t1_case_retrieval") -> None:
        self._n         = n
        self._tool_name = tool_name
        self._count     = 0

    def next_action(self, registry) -> PolicyDecision:
        if self._count < self._n:
            idx = self._count
            self._count += 1
            return PolicyDecision(
                tool_name=self._tool_name,
                args={"deadrise_deg": float(idx)},
                reason=f"step-{idx}",
            )
        return PolicyDecision(tool_name="", args={}, reason="Done.")


class _ErrorRegistry:
    """Registry that always returns an error status."""

    config = _MockConfig()

    def dispatch(self, tool_name: str, args: dict) -> dict:
        return {"status": "error", "message": "simulated failure"}


class _ExplodingRegistry:
    """Registry that raises an exception on dispatch."""

    config = _MockConfig()

    def dispatch(self, tool_name: str, args: dict) -> dict:
        raise RuntimeError("kaboom")


def _make_runtime(
    *,
    policy=None,
    registry=None,
    max_steps: int = 100,
) -> DeterministicRuntime:
    return DeterministicRuntime(
        registry  = registry  or MockRegistry(),
        policy    = policy    or MockPolicy(),
        max_steps = max_steps,
    )


# ---------------------------------------------------------------------------
# Constructor
# ---------------------------------------------------------------------------

class TestConstructor:
    def test_stores_registry(self):
        reg     = MockRegistry()
        runtime = _make_runtime(registry=reg)
        assert runtime.registry is reg

    def test_stores_policy(self):
        pol     = MockPolicy()
        runtime = _make_runtime(policy=pol)
        assert runtime.policy is pol

    def test_stores_max_steps(self):
        runtime = _make_runtime(max_steps=42)
        assert runtime.max_steps == 42


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class TestValidation:
    def test_max_steps_zero_raises_value_error(self):
        with pytest.raises(ValueError):
            _make_runtime(max_steps=0)

    def test_max_steps_negative_raises_value_error(self):
        with pytest.raises(ValueError):
            _make_runtime(max_steps=-1)


# ---------------------------------------------------------------------------
# Complete path
# ---------------------------------------------------------------------------

class TestCompletePath:
    def test_empty_tool_name_terminates_with_complete_status(self):
        result = _make_runtime(policy=_ImmediateCompletePolicy()).run()
        assert result.status == "complete"

    def test_no_steps_recorded_on_immediate_completion(self):
        """Policy signals done before any tool is dispatched → empty history."""
        result = _make_runtime(policy=_ImmediateCompletePolicy()).run()
        assert result.steps == []
        assert result.total_steps == 0

    def test_complete_termination_reason_matches_decision_reason(self):
        result = _make_runtime(policy=_ImmediateCompletePolicy()).run()
        assert result.termination_reason == "Search space exhausted."


# ---------------------------------------------------------------------------
# Step recording
# ---------------------------------------------------------------------------

class TestStepRecording:
    def test_tool_execution_appends_one_step(self):
        result = _make_runtime(policy=_NStepsThenCompletePolicy(1)).run()
        assert len(result.steps) == 1

    def test_runtime_step_fields_stored_correctly(self):
        result = _make_runtime(policy=_NStepsThenCompletePolicy(1)).run()
        step   = result.steps[0]
        assert step.step_index    == 0
        assert step.tool_name     == "t1_case_retrieval"
        assert step.args          == {"deadrise_deg": 0.0}
        assert step.result_status == "ok"
        assert step.reason        == "step-0"

    def test_result_status_captured_from_tool_output(self):
        """result_status comes from result.get('status') returned by registry."""
        custom_reg = MockRegistry()
        # Override dispatch to return a non-standard status
        custom_reg.dispatch = lambda name, args: {"status": "not_found"}  # type: ignore[method-assign]
        result = _make_runtime(
            policy   = _NStepsThenCompletePolicy(1),
            registry = custom_reg,
        ).run()
        assert result.steps[0].result_status == "not_found"

    def test_step_ordering_preserved(self):
        """step_index values must be 0, 1, 2 for a three-step run."""
        result = _make_runtime(policy=_NStepsThenCompletePolicy(3)).run()
        assert [s.step_index for s in result.steps] == [0, 1, 2]

    def test_dispatch_called_with_correct_tool_name(self):
        reg = MockRegistry()
        _make_runtime(policy=_NStepsThenCompletePolicy(1), registry=reg).run()
        assert reg.calls[0][0] == "t1_case_retrieval"

    def test_dispatch_called_with_correct_args(self):
        reg = MockRegistry()
        _make_runtime(policy=_NStepsThenCompletePolicy(1), registry=reg).run()
        assert reg.calls[0][1] == {"deadrise_deg": 0.0}


# ---------------------------------------------------------------------------
# Error path
# ---------------------------------------------------------------------------

class TestErrorPath:
    def test_runtime_stops_on_tool_error_status(self):
        result = _make_runtime(
            policy   = _NStepsThenCompletePolicy(10),
            registry = _ErrorRegistry(),
        ).run()
        assert result.status == "error"

    def test_error_stops_after_first_failing_step(self):
        """Only one step is recorded — the one that errored."""
        result = _make_runtime(
            policy   = _NStepsThenCompletePolicy(10),
            registry = _ErrorRegistry(),
        ).run()
        assert result.total_steps == 1

    def test_error_termination_reason_includes_tool_name(self):
        result = _make_runtime(
            policy   = _NStepsThenCompletePolicy(10),
            registry = _ErrorRegistry(),
        ).run()
        assert "t1_case_retrieval" in result.termination_reason


# ---------------------------------------------------------------------------
# Max-steps path
# ---------------------------------------------------------------------------

class TestMaxStepsPath:
    def test_returns_max_steps_status_when_limit_reached(self):
        """MockPolicy always returns a real tool; loop must hit max_steps."""
        result = _make_runtime(
            policy    = MockPolicy(),
            registry  = MockRegistry(),
            max_steps = 5,
        ).run()
        assert result.status == "max_steps"

    def test_total_steps_equals_max_steps_when_limit_reached(self):
        result = _make_runtime(
            policy    = MockPolicy(),
            registry  = MockRegistry(),
            max_steps = 5,
        ).run()
        assert result.total_steps == 5

    def test_max_steps_termination_reason(self):
        result = _make_runtime(
            policy    = MockPolicy(),
            registry  = MockRegistry(),
            max_steps = 3,
        ).run()
        assert result.termination_reason == "Maximum step count reached."


# ---------------------------------------------------------------------------
# Invariants
# ---------------------------------------------------------------------------

class TestInvariants:
    def test_total_steps_equals_len_steps_on_complete(self):
        result = _make_runtime(policy=_NStepsThenCompletePolicy(3)).run()
        assert result.total_steps == len(result.steps)

    def test_total_steps_equals_len_steps_on_error(self):
        result = _make_runtime(
            policy=_NStepsThenCompletePolicy(5), registry=_ErrorRegistry()
        ).run()
        assert result.total_steps == len(result.steps)

    def test_total_steps_equals_len_steps_on_max_steps(self):
        result = _make_runtime(policy=MockPolicy(), registry=MockRegistry(), max_steps=4).run()
        assert result.total_steps == len(result.steps)

    def test_runtime_result_json_serialisable(self):
        result     = _make_runtime(policy=_NStepsThenCompletePolicy(2)).run()
        serialised = json.dumps(dataclasses.asdict(result))
        assert isinstance(serialised, str)

    def test_exceptions_from_dispatch_propagate(self):
        """Runtime must not swallow exceptions raised by registry.dispatch."""
        with pytest.raises(RuntimeError, match="kaboom"):
            _make_runtime(
                policy   = _NStepsThenCompletePolicy(5),
                registry = _ExplodingRegistry(),
            ).run()


# ---------------------------------------------------------------------------
# Early stopping — mock helpers
# ---------------------------------------------------------------------------

class _EarlyStopConfig:
    """Minimal config stub with a non-None early_stop_patience."""
    def __init__(self, patience: int) -> None:
        self.early_stop_patience = patience


class _EarlyStopRegistry:
    """
    Registry for early stopping tests.

    Dispatching 't4_orca3d_oracle' adds an Observation to state and returns
    status="ok".  The resistance values are taken from *resistances* in order.
    Any other tool returns status="ok" without touching state.
    Once the resistances list is exhausted, T4 returns status="not_found".
    """

    def __init__(self, patience: int, resistances: list[float]) -> None:
        self.config = _EarlyStopConfig(patience)
        self.state  = SharedState()
        self._resistances = list(resistances)
        self._t4_idx = 0

    def dispatch(self, tool_name: str, args: dict) -> dict:
        if tool_name == "t4_orca3d_oracle":
            if self._t4_idx >= len(self._resistances):
                return {"status": "not_found"}
            r = self._resistances[self._t4_idx]
            self.state.add_observation(Observation(
                iteration    = self._t4_idx + 1,
                deadrise_deg = float(args.get("deadrise_deg", self._t4_idx)),
                speed_kn     = 25.0,
                resistance   = r,
            ))
            self._t4_idx += 1
            return {"status": "ok"}
        return {"status": "ok"}


class _LocalConfidenceRegistry:
    """
    Registry for local-confidence early stopping tests.

    Dispatching 't4_orca3d_oracle' records Observations from *eval_sequence*
    in order.  State is initialised with *candidates* so that best-observation
    and neighbour queries return meaningful results.

    Any other tool returns status="ok" without mutating state.
    Once the eval sequence is exhausted, T4 returns status="not_found".
    """

    def __init__(
        self,
        patience: int,
        eval_sequence: list[tuple[float, float]],  # (deadrise_deg, resistance)
        candidates: list[float] | None = None,
    ) -> None:
        self.config = _EarlyStopConfig(patience)
        _cands = candidates or [4.0, 6.0, 8.0, 10.0, 12.0]
        self.state  = SharedState(candidate_angles=list(_cands))
        self._eval_seq = list(eval_sequence)
        self._idx = 0

    def dispatch(self, tool_name: str, args: dict) -> dict:
        if tool_name == "t4_orca3d_oracle":
            if self._idx >= len(self._eval_seq):
                return {"status": "not_found"}
            deadrise, resistance = self._eval_seq[self._idx]
            self.state.add_observation(Observation(
                iteration    = self._idx + 1,
                deadrise_deg = deadrise,
                speed_kn     = 25.0,
                resistance   = resistance,
            ))
            self._idx += 1
            return {"status": "ok"}
        return {"status": "ok"}


class _ContinuousT4Policy:
    """Policy that always emits a t4_orca3d_oracle decision."""

    def __init__(self) -> None:
        self._count = 0

    def next_action(self, registry) -> PolicyDecision:
        d = PolicyDecision(
            tool_name = "t4_orca3d_oracle",
            args      = {"deadrise_deg": float(self._count)},
            reason    = f"eval-{self._count}",
        )
        self._count += 1
        return d


class _SequenceT4Policy:
    """Evaluates a fixed sequence of deadrise angles via T4."""

    def __init__(self, sequence: list[float]) -> None:
        self._seq = list(sequence)
        self._idx = 0

    def next_action(self, registry) -> PolicyDecision:
        if self._idx < len(self._seq):
            d = self._seq[self._idx]
            self._idx += 1
            return PolicyDecision(
                tool_name = "t4_orca3d_oracle",
                args      = {"deadrise_deg": d},
                reason    = f"eval-{d}",
            )
        return PolicyDecision(tool_name="", args={}, reason="exhausted")


class _InterleavedT4T5Policy:
    """Alternates t4_orca3d_oracle and t5_reflection decisions."""

    def __init__(self) -> None:
        self._count = 0

    def next_action(self, registry) -> PolicyDecision:
        if self._count % 2 == 0:
            d = PolicyDecision(
                tool_name = "t4_orca3d_oracle",
                args      = {"deadrise_deg": float(self._count)},
                reason    = "T4-eval",
            )
        else:
            d = PolicyDecision(
                tool_name = "t5_reflection",
                args      = {},
                reason    = "T5-reflect",
            )
        self._count += 1
        return d


class _SequenceInterleavedT4T5Policy:
    """Interleaves T4 evals (from a fixed angle sequence) with T5 reflections."""

    def __init__(self, t4_sequence: list[float]) -> None:
        self._t4_seq = list(t4_sequence)
        self._count  = 0

    def next_action(self, registry) -> PolicyDecision:
        if self._count % 2 == 0:
            t4_idx = self._count // 2
            if t4_idx < len(self._t4_seq):
                d = self._t4_seq[t4_idx]
                self._count += 1
                return PolicyDecision(
                    tool_name = "t4_orca3d_oracle",
                    args      = {"deadrise_deg": d},
                    reason    = "T4-eval",
                )
        self._count += 1
        return PolicyDecision(tool_name="t5_reflection", args={}, reason="T5-reflect")


# ---------------------------------------------------------------------------
# Standard 5-eval scenario used across multiple early-stop tests.
#
# candidates = [4, 6, 8, 10, 12]
# eval order: 8(best), 6(left neighbour), 10(right neighbour), 4, 12
# resistances: 8000, 9000, 9100, 9500, 9800 — monotonically worse after best
# After eval 5: oracle=5, neighbours verified, cni≥patience → early_stop
# ---------------------------------------------------------------------------

_STD_CANDS = [4.0, 6.0, 8.0, 10.0, 12.0]
_STD_SEQ   = [(8.0, 8000.0), (6.0, 9000.0), (10.0, 9100.0), (4.0, 9500.0), (12.0, 9800.0)]
_STD_DEGS  = [d for d, _ in _STD_SEQ]


# ---------------------------------------------------------------------------
# Early stopping — tests
# ---------------------------------------------------------------------------

class TestEarlyStopping:
    """Tests for the local-confidence early stopping rule in DeterministicRuntime."""

    def test_early_stopping_disabled_when_patience_none(self):
        """With patience=None (default), the runtime must never return early_stop."""
        result = _make_runtime(
            policy    = MockPolicy(),
            registry  = MockRegistry(),
            max_steps = 5,
        ).run()
        assert result.status != "early_stop"
        assert result.status == "max_steps"

    def test_early_stop_triggers_after_all_guards_pass(self):
        """Patience=2: stop after 5 evals once patience, neighbours, and min-evals satisfied."""
        reg = _LocalConfidenceRegistry(patience=2, eval_sequence=_STD_SEQ)
        result = _make_runtime(
            policy    = _SequenceT4Policy(_STD_DEGS),
            registry  = reg,
            max_steps = 100,
        ).run()
        assert result.status == "early_stop"

    def test_early_stop_status_string(self):
        reg = _LocalConfidenceRegistry(patience=2, eval_sequence=_STD_SEQ)
        result = _make_runtime(
            policy    = _SequenceT4Policy(_STD_DEGS),
            registry  = reg,
            max_steps = 100,
        ).run()
        assert result.status == "early_stop"

    def test_early_stop_reason_contains_patience_value(self):
        """termination_reason must mention the patience count."""
        reg = _LocalConfidenceRegistry(patience=3, eval_sequence=_STD_SEQ)
        result = _make_runtime(
            policy    = _SequenceT4Policy(_STD_DEGS),
            registry  = reg,
            max_steps = 100,
        ).run()
        assert result.status == "early_stop"
        assert "3" in result.termination_reason

    def test_early_stop_total_steps_equals_len_steps(self):
        """Invariant: total_steps == len(steps) on early_stop termination."""
        reg = _LocalConfidenceRegistry(patience=2, eval_sequence=_STD_SEQ)
        result = _make_runtime(
            policy    = _SequenceT4Policy(_STD_DEGS),
            registry  = reg,
            max_steps = 100,
        ).run()
        assert result.status == "early_stop"
        assert result.total_steps == len(result.steps)

    def test_improving_evaluation_resets_counter(self):
        """An improving T4 result resets the non-improving counter to zero."""
        # 9000 (best, ctr=0) → 9500 (ctr=1) → 8000 (new best, ctr=0)
        # → 9800 (ctr=1) → 9900 (ctr=2) → stop after 5 T4 steps.
        # best=2.0° (idx 0 in default candidate list); right neighbour=4.0°
        # is evaluated at step 4 (deadrise=4.0 from _ContinuousT4Policy).
        reg = _EarlyStopRegistry(
            patience    = 2,
            resistances = [9000.0, 9500.0, 8000.0, 9800.0, 9900.0],
        )
        result = _make_runtime(
            policy    = _ContinuousT4Policy(),
            registry  = reg,
            max_steps = 100,
        ).run()
        assert result.status == "early_stop"
        assert result.total_steps == 5  # improvement at step 2 delayed stop to step 4

    def test_only_t4_ok_steps_count_toward_patience(self):
        """T5 reflection steps between T4 evals must not affect the patience counter."""
        # Interleaved: T4, T5, T4, T5, T4 — three T4 + two T5 = 5 steps total.
        # T4 evals: 8°(8000,cni=0), 6°(9000,cni=1), 10°(9100,cni=2≥patience=2).
        # After 3rd T4: guard 1 passes (oracle=3), 8° is bracketed by 6° and 10°
        # (both evaluated and worse), no T3 → early_stop at step 4.
        reg = _LocalConfidenceRegistry(patience=2, eval_sequence=_STD_SEQ)
        result = _make_runtime(
            policy    = _SequenceInterleavedT4T5Policy(_STD_DEGS),
            registry  = reg,
            max_steps = 100,
        ).run()
        assert result.status == "early_stop"
        assert result.total_steps == 5  # 3 T4 + 2 T5

    def test_t4_not_found_does_not_count_toward_patience(self):
        """T4 steps with status != 'ok' must not increment the patience counter."""
        # T4 always returns not_found (registry exhausted) → counter never moves
        # → should hit max_steps, not early_stop
        reg = _EarlyStopRegistry(patience=1, resistances=[])  # exhausted immediately
        result = _make_runtime(
            policy    = _ContinuousT4Policy(),
            registry  = reg,
            max_steps = 4,
        ).run()
        assert result.status == "max_steps"
        assert result.status != "early_stop"


# ---------------------------------------------------------------------------
# Local-confidence helper unit tests
# ---------------------------------------------------------------------------

class TestNeighboursOfBest:
    def test_middle_has_both_neighbours(self):
        cands = [2.0, 4.0, 6.0, 8.0, 10.0]
        assert _neighbours_of_best(6.0, cands) == (4.0, 8.0)

    def test_leftmost_has_no_left_neighbour(self):
        cands = [2.0, 4.0, 6.0]
        assert _neighbours_of_best(2.0, cands) == (None, 4.0)

    def test_rightmost_has_no_right_neighbour(self):
        cands = [2.0, 4.0, 6.0]
        assert _neighbours_of_best(6.0, cands) == (4.0, None)

    def test_not_in_list_returns_none_none(self):
        assert _neighbours_of_best(5.0, [2.0, 4.0, 6.0]) == (None, None)

    def test_single_element_list(self):
        assert _neighbours_of_best(4.0, [4.0]) == (None, None)


class TestPromisingRegion:
    def test_middle_of_list(self):
        cands = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]
        assert _promising_region(6.0, cands) == {2.0, 4.0, 6.0, 8.0, 10.0}

    def test_clamps_at_left_edge(self):
        cands = [2.0, 4.0, 6.0, 8.0, 10.0]
        assert _promising_region(2.0, cands) == {2.0, 4.0, 6.0}

    def test_clamps_at_right_edge(self):
        cands = [2.0, 4.0, 6.0, 8.0, 10.0]
        assert _promising_region(10.0, cands) == {6.0, 8.0, 10.0}

    def test_not_in_list_returns_empty(self):
        assert _promising_region(5.0, [2.0, 4.0, 6.0]) == set()

    def test_all_candidates_when_list_small(self):
        cands = [4.0, 6.0, 8.0]
        assert _promising_region(6.0, cands) == {4.0, 6.0, 8.0}


# ---------------------------------------------------------------------------
# _local_confidence_can_stop unit tests
# ---------------------------------------------------------------------------

def _make_lc_state(
    candidates: list[float],
    observations: list[tuple[float, float]],
    case_deadrises: list[float] | None = None,
) -> SharedState:
    """Build a SharedState with the given candidates, observations, and T1 cases."""
    state = SharedState(candidate_angles=list(candidates))
    for i, (deg, res) in enumerate(observations):
        state.add_observation(Observation(
            iteration=i + 1, deadrise_deg=deg, speed_kn=25.0, resistance=res,
        ))
    for deg in (case_deadrises or []):
        state.add_case(CaseRecord(
            case_id=f"c{deg}", source="test", deadrise_deg=deg, speed_kn=25.0,
        ))
    return state


# All-guards-pass scenario: best=8°, neighbours 6° and 10° evaluated,
# full promising region {4,6,8,10,12} evaluated, no T1/T3 support for anyone.
_LC_CANDS     = [4.0, 6.0, 8.0, 10.0, 12.0]
_LC_OBS_FULL  = [(8.0, 8000.0), (6.0, 9000.0), (10.0, 9100.0), (4.0, 9500.0), (12.0, 9800.0)]


class TestLocalConfidenceCanStop:

    def test_can_stop_when_all_guards_pass(self):
        state = _make_lc_state(_LC_CANDS, _LC_OBS_FULL)
        can_stop, _ = _local_confidence_can_stop(
            oracle_eval_count         = 5,
            consecutive_non_improving = 4,
            patience                  = 2,
            state                     = state,
            last_bo_suggestion        = None,
        )
        assert can_stop is True

    # Guard 1 — minimum evaluations

    def test_guard1_blocks_when_fewer_than_min_evals(self):
        # oracle_eval_count=2 is below the new minimum of 3
        state = _make_lc_state(_LC_CANDS, _LC_OBS_FULL[:2])
        can_stop, reason = _local_confidence_can_stop(
            oracle_eval_count         = 2,
            consecutive_non_improving = 1,
            patience                  = 1,
            state                     = state,
            last_bo_suggestion        = None,
        )
        assert can_stop is False
        assert str(_MIN_ORACLE_EVALS) in reason

    def test_guard1_passes_at_exactly_min_evals(self):
        state = _make_lc_state(_LC_CANDS, _LC_OBS_FULL)
        can_stop, _ = _local_confidence_can_stop(
            oracle_eval_count         = _MIN_ORACLE_EVALS,
            consecutive_non_improving = 4,
            patience                  = 2,
            state                     = state,
            last_bo_suggestion        = None,
        )
        assert can_stop is True

    # Guard 3 — patience

    def test_guard3_blocks_when_patience_not_exhausted(self):
        state = _make_lc_state(_LC_CANDS, _LC_OBS_FULL)
        can_stop, reason = _local_confidence_can_stop(
            oracle_eval_count         = 5,
            consecutive_non_improving = 1,
            patience                  = 3,
            state                     = state,
            last_bo_suggestion        = None,
        )
        assert can_stop is False
        assert "patience" in reason

    def test_guard3_passes_when_cni_equals_patience(self):
        state = _make_lc_state(_LC_CANDS, _LC_OBS_FULL)
        can_stop, _ = _local_confidence_can_stop(
            oracle_eval_count         = 5,
            consecutive_non_improving = 2,
            patience                  = 2,
            state                     = state,
            last_bo_suggestion        = None,
        )
        assert can_stop is True

    # Guard 2 — immediate neighbours

    def test_guard2_blocks_when_left_neighbour_unevaluated(self):
        # best=8°, but 6° is not evaluated
        cands = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
        obs   = [(8.0, 8000.0), (10.0, 9100.0), (4.0, 9500.0), (12.0, 9800.0), (2.0, 9900.0)]
        state = _make_lc_state(cands, obs)
        can_stop, reason = _local_confidence_can_stop(
            oracle_eval_count=5, consecutive_non_improving=4,
            patience=2, state=state, last_bo_suggestion=None,
        )
        assert can_stop is False
        assert "6.0°" in reason

    def test_guard2_blocks_when_right_neighbour_unevaluated(self):
        # best=8°, but 10° is not evaluated
        cands = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
        obs   = [(8.0, 8000.0), (6.0, 9000.0), (4.0, 9500.0), (12.0, 9800.0), (2.0, 9900.0)]
        state = _make_lc_state(cands, obs)
        can_stop, reason = _local_confidence_can_stop(
            oracle_eval_count=5, consecutive_non_improving=4,
            patience=2, state=state, last_bo_suggestion=None,
        )
        assert can_stop is False
        assert "10.0°" in reason

    def test_guard2_passes_when_best_at_left_edge(self):
        # best=4° (leftmost): no left neighbour required, only right (6°)
        cands = [4.0, 6.0, 8.0, 10.0, 12.0]
        obs   = [(4.0, 8000.0), (6.0, 9000.0), (8.0, 9100.0), (10.0, 9500.0), (12.0, 9800.0)]
        state = _make_lc_state(cands, obs)
        can_stop, _ = _local_confidence_can_stop(
            oracle_eval_count=5, consecutive_non_improving=4,
            patience=2, state=state, last_bo_suggestion=None,
        )
        assert can_stop is True

    def test_guard2_passes_when_best_at_right_edge(self):
        # best=12° (rightmost): only left neighbour (10°) required
        cands = [4.0, 6.0, 8.0, 10.0, 12.0]
        obs   = [(12.0, 8000.0), (10.0, 9000.0), (8.0, 9100.0), (6.0, 9500.0), (4.0, 9800.0)]
        state = _make_lc_state(cands, obs)
        can_stop, _ = _local_confidence_can_stop(
            oracle_eval_count=5, consecutive_non_improving=4,
            patience=2, state=state, last_bo_suggestion=None,
        )
        assert can_stop is True

    def test_guard2_blocks_when_left_neighbour_not_worse(self):
        # best=8°, left=6° evaluated but resistance ≤ best → not a local min → blocks.
        # (Equal resistance: 8° and 6° tied; the minimum is still reported as 8° because
        # it appears first in the observation list, but 6° is not strictly worse.)
        cands = [4.0, 6.0, 8.0, 10.0, 12.0]
        obs   = [(8.0, 8000.0), (6.0, 8000.0), (10.0, 9100.0), (4.0, 9500.0), (12.0, 9800.0)]
        state = _make_lc_state(cands, obs)
        # best_observation() returns 8° (first min in list); left=6° has resistance=8000 ≤ 8000
        can_stop, reason = _local_confidence_can_stop(
            oracle_eval_count=5, consecutive_non_improving=4,
            patience=2, state=state, last_bo_suggestion=None,
        )
        assert can_stop is False
        assert "not worse" in reason or "not bracketed" in reason

    def test_guard2_blocks_when_right_neighbour_not_worse(self):
        # best=8°, right=10° evaluated but resistance tied with best → blocks.
        cands = [4.0, 6.0, 8.0, 10.0, 12.0]
        obs   = [(8.0, 8000.0), (6.0, 9000.0), (10.0, 8000.0), (4.0, 9500.0), (12.0, 9800.0)]
        state = _make_lc_state(cands, obs)
        can_stop, reason = _local_confidence_can_stop(
            oracle_eval_count=5, consecutive_non_improving=4,
            patience=2, state=state, last_bo_suggestion=None,
        )
        assert can_stop is False
        assert "not worse" in reason or "not bracketed" in reason

    # Guard 4 — T3-only extension (T1 alone is excluded)

    def test_guard4_t1_alone_does_not_block_after_bracketing(self):
        # T1 proximity is a weak non-monotonic prior and must NOT keep the search alive.
        # best=8°, bracketed (6° and 10° both worse), T1 case at 4° — no T3 suggestion.
        cands = [4.0, 6.0, 8.0, 10.0, 12.0]
        obs   = [(8.0, 8000.0), (6.0, 9000.0), (10.0, 9100.0)]  # 4 and 12 unevaluated
        state = _make_lc_state(cands, obs, case_deadrises=[4.0])
        can_stop, _ = _local_confidence_can_stop(
            oracle_eval_count=5, consecutive_non_improving=4,
            patience=2, state=state, last_bo_suggestion=None,
        )
        assert can_stop is True  # T1 alone cannot block stopping

    def test_guard4_blocks_when_t3_suggestion_in_promising_region(self):
        # best=8°, 4° unevaluated and in region, T3 suggests 4°
        cands = [4.0, 6.0, 8.0, 10.0, 12.0]
        obs   = [(8.0, 8000.0), (6.0, 9000.0), (10.0, 9100.0)]
        state = _make_lc_state(cands, obs)
        can_stop, reason = _local_confidence_can_stop(
            oracle_eval_count=5, consecutive_non_improving=4,
            patience=2, state=state, last_bo_suggestion=4.0,
        )
        assert can_stop is False
        assert "T3" in reason

    def test_guard4_t3_within_half_degree_counts_as_support(self):
        # T3 suggestion 4.3° is within 0.5° of candidate 4.0° → blocked
        cands = [4.0, 6.0, 8.0, 10.0, 12.0]
        obs   = [(8.0, 8000.0), (6.0, 9000.0), (10.0, 9100.0)]
        state = _make_lc_state(cands, obs)
        can_stop, _ = _local_confidence_can_stop(
            oracle_eval_count=5, consecutive_non_improving=4,
            patience=2, state=state, last_bo_suggestion=4.3,
        )
        assert can_stop is False

    def test_guard4_blocks_when_t3_suggests_any_unevaluated_candidate(self):
        # T3 suggesting ANY unevaluated candidate blocks stopping, regardless of region.
        # best=8°, bracketed; T3 suggests 14° (far away but still unevaluated) → blocks.
        cands = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
        obs   = [
            (8.0, 8000.0), (6.0, 9000.0), (10.0, 9100.0),
            (4.0, 9500.0), (12.0, 9800.0),
        ]
        state = _make_lc_state(cands, obs)
        can_stop, reason = _local_confidence_can_stop(
            oracle_eval_count=5, consecutive_non_improving=4,
            patience=2, state=state, last_bo_suggestion=14.0,
        )
        assert can_stop is False
        assert "T3" in reason

    def test_guard4_passes_when_t3_suggests_already_evaluated_candidate(self):
        # T3 suggestion points to an already-evaluated angle → no unevaluated match → passes.
        cands = [4.0, 6.0, 8.0, 10.0, 12.0]
        obs   = [(8.0, 8000.0), (6.0, 9000.0), (10.0, 9100.0), (4.0, 9500.0), (12.0, 9800.0)]
        state = _make_lc_state(cands, obs)
        can_stop, _ = _local_confidence_can_stop(
            oracle_eval_count=5, consecutive_non_improving=4,
            patience=2, state=state, last_bo_suggestion=6.0,  # 6° is already evaluated
        )
        assert can_stop is True

    def test_guard4_passes_when_t1_case_outside_region(self):
        # T1 case at 16° is far from best at 8° — well outside promising region
        cands = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
        obs   = [
            (8.0, 8000.0), (6.0, 9000.0), (10.0, 9100.0),
            (4.0, 9500.0), (12.0, 9800.0),
        ]
        state = _make_lc_state(cands, obs, case_deadrises=[16.0])
        can_stop, _ = _local_confidence_can_stop(
            oracle_eval_count=5, consecutive_non_improving=4,
            patience=2, state=state, last_bo_suggestion=None,
        )
        assert can_stop is True

    def test_guard4_passes_when_no_case_records(self):
        # Empty case library: T1 provides no support for any candidate
        cands = [4.0, 6.0, 8.0, 10.0, 12.0]
        obs   = [(8.0, 8000.0), (6.0, 9000.0), (10.0, 9100.0)]  # 4 and 12 unevaluated
        state = _make_lc_state(cands, obs, case_deadrises=[])
        can_stop, _ = _local_confidence_can_stop(
            oracle_eval_count=5, consecutive_non_improving=4,
            patience=2, state=state, last_bo_suggestion=None,
        )
        assert can_stop is True


# ---------------------------------------------------------------------------
# Local-confidence guards — runtime-level integration tests
# ---------------------------------------------------------------------------

class TestLocalConfidenceGuards:
    """Integration tests that verify each guard fires correctly in the runtime."""

    def _rt(self, reg, policy, max_steps: int = 50) -> DeterministicRuntime:
        return DeterministicRuntime(registry=reg, policy=policy, max_steps=max_steps)

    def test_all_guards_satisfied_triggers_early_stop(self):
        reg = _LocalConfidenceRegistry(patience=2, eval_sequence=_STD_SEQ)
        result = self._rt(reg, _SequenceT4Policy(_STD_DEGS)).run()
        assert result.status == "early_stop"

    def test_guard1_patience_alone_cannot_stop_before_min_evals(self):
        # Only 2 evals (below the minimum of 3): guard 1 blocks even with patience=1 met.
        two_eval_seq = [(8.0, 8000.0), (6.0, 9000.0)]  # cni=1 ≥ patience=1 after eval 2
        reg = _LocalConfidenceRegistry(patience=1, eval_sequence=two_eval_seq)
        result = self._rt(reg, _SequenceT4Policy([d for d, _ in two_eval_seq])).run()
        assert result.status != "early_stop"

    def test_guard2_blocks_when_right_neighbour_skipped(self):
        # Sequence deliberately skips 10° (right neighbour of best 8°).
        skipped_seq = [
            (8.0, 8000.0), (6.0, 9000.0),
            (4.0, 9500.0), (12.0, 9800.0), (2.0, 9900.0),
        ]
        cands = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
        reg = _LocalConfidenceRegistry(patience=2, eval_sequence=skipped_seq, candidates=cands)
        result = self._rt(reg, _SequenceT4Policy([d for d, _ in skipped_seq])).run()
        assert result.status != "early_stop"

    def test_guard2_blocks_when_neighbour_not_worse_than_best(self):
        # 10° is evaluated but has same resistance as best 8° → not bracketed → no stop.
        tied_seq = [
            (8.0, 8000.0), (6.0, 9000.0), (10.0, 8000.0),  # 10° tied with best
            (4.0, 9500.0), (12.0, 9800.0),
        ]
        reg = _LocalConfidenceRegistry(patience=2, eval_sequence=tied_seq)
        result = self._rt(reg, _SequenceT4Policy([d for d, _ in tied_seq])).run()
        assert result.status != "early_stop"

    def test_guard3_blocks_when_patience_too_large(self):
        # patience=10 but only 4 non-improving evals possible → guard 3 blocks.
        reg = _LocalConfidenceRegistry(patience=10, eval_sequence=_STD_SEQ)
        result = self._rt(reg, _SequenceT4Policy(_STD_DEGS)).run()
        assert result.status != "early_stop"

    def test_early_stop_reason_mentions_best_angle(self):
        reg = _LocalConfidenceRegistry(patience=2, eval_sequence=_STD_SEQ)
        result = self._rt(reg, _SequenceT4Policy(_STD_DEGS)).run()
        assert result.status == "early_stop"
        assert "8.0°" in result.termination_reason

    def test_t3_suggestion_cached_and_used_by_guard4(self):
        """A T3 suggestion pointing into the promising region blocks early stop."""
        # Only neighbours evaluated (3 T4 evals). T3 will suggest 4° (in region).
        # We need a registry that also handles T3 responses.
        class _T3SupportRegistry(_LocalConfidenceRegistry):
            def dispatch(self, tool_name, args):
                if tool_name == "t3_bo_assistant":
                    return {
                        "status":     "ok",
                        "suggestion": {"deadrise_deg": 4.0, "reason": "mock"},
                    }
                return super().dispatch(tool_name, args)

        class _T3ThenT4Policy:
            """Emits one T3 call then falls through to a T4 sequence."""
            def __init__(self, t4_seq):
                self._t4_seq = list(t4_seq)
                self._step = 0

            def next_action(self, registry):
                if self._step == 0:
                    self._step += 1
                    return PolicyDecision(
                        tool_name="t3_bo_assistant", args={}, reason="BO query"
                    )
                idx = self._step - 1
                self._step += 1
                if idx < len(self._t4_seq):
                    d = self._t4_seq[idx]
                    return PolicyDecision(
                        tool_name="t4_orca3d_oracle",
                        args={"deadrise_deg": d},
                        reason=f"eval-{d}",
                    )
                return PolicyDecision(tool_name="", args={}, reason="done")

        # Eval sequence: 5 evals, 4 and 12 remain unevaluated after first 3
        partial_seq = [(8.0, 8000.0), (6.0, 9000.0), (10.0, 9100.0)]
        cands = [4.0, 6.0, 8.0, 10.0, 12.0]
        reg = _T3SupportRegistry(patience=2, eval_sequence=partial_seq, candidates=cands)
        # T3 suggests 4.0° which is in the promising region — guard 4 blocks
        pol = _T3ThenT4Policy([d for d, _ in partial_seq])
        result = DeterministicRuntime(registry=reg, policy=pol, max_steps=20).run()
        assert result.status != "early_stop"
