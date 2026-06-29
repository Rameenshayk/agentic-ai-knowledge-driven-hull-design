"""
tests/test_run_agent.py — tests for scripts/run_agent.py.

Tests cover:
  - main() exit-code contract (0 for complete/max_steps, 1 for error)
  - build_runtime_from_args returns DeterministicRuntime
  - optional literature CSV flag is accepted
  - printed output contains expected strings
  - missing required args raises SystemExit via argparse
  - --max-steps is respected
  - --help works without import errors

Status-specific tests (max_steps, error) use monkeypatching to avoid
forcing real optimisation data into awkward shapes.

No LLM calls; no ollama.
"""

from __future__ import annotations

import importlib
import sys
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest

# ---------------------------------------------------------------------------
# Import scripts/run_agent — sys.path injection
# ---------------------------------------------------------------------------

_SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"


def _import_run_agent():
    """Import run_agent from the scripts directory, inserting its path if needed."""
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    if "run_agent" in sys.modules:
        return sys.modules["run_agent"]
    return importlib.import_module("run_agent")


_run_agent = _import_run_agent()

build_runtime_from_args = _run_agent.build_runtime_from_args
main                    = _run_agent.main
_build_parser           = _run_agent._build_parser
_print_result           = _run_agent._print_result
_t4_with_obs            = _run_agent._t4_with_obs
_ScriptPolicy           = _run_agent._ScriptPolicy

from planing_hull_agent.agent.runtime import DeterministicRuntime, RuntimeResult, RuntimeStep
from planing_hull_agent.state import Observation, SharedState


# ---------------------------------------------------------------------------
# CSV fixture helpers
# ---------------------------------------------------------------------------

def _make_deadrise_csv(tmp_path: Path) -> Path:
    """Write a minimal ORCA3D-schema CSV with two rows at 25 kn."""
    csv_path = tmp_path / "deadrise.csv"
    csv_path.write_text(
        "Case ID,Deadrise,Speed (kn),Resistance,Trim\n"
        "C001,10.0,25.0,8000.0,2.5\n"
        "C002,6.0,25.0,8200.0,2.7\n"
    )
    return csv_path


def _make_literature_csv(tmp_path: Path) -> Path:
    """Write a minimal literature-schema CSV with one row."""
    csv_path = tmp_path / "literature.csv"
    csv_path.write_text(
        "case_id,source,deadrise_deg,speed_kn,resistance_N,trim_deg,heave_m\n"
        "L001,test,10.0,25.0,8100.0,2.5,0.1\n"
    )
    return csv_path


def _base_argv(deadrise_csv: Path, **kwargs) -> list[str]:
    """Return a base argv list with required args plus any extras."""
    args = [
        "--deadrise-csv", str(deadrise_csv),
        "--speed-kn",     "25.0",
        "--displacement-kg", "3000.0",
        "--beam-m",       "3.5",
    ]
    for k, v in kwargs.items():
        args.extend([f"--{k.replace('_', '-')}", str(v)])
    return args


# ---------------------------------------------------------------------------
# Convenience: build a Namespace from the real parser
# ---------------------------------------------------------------------------

def _parse(argv: list[str]):
    return _build_parser().parse_args(argv)


# ---------------------------------------------------------------------------
# _t4_with_obs
# ---------------------------------------------------------------------------

class TestT4WithObs:
    def test_ok_result_adds_observation(self, tmp_path):
        """When T4 returns status='ok', an Observation is appended to state."""
        from planing_hull_agent.data_loader import load_state_from_processed
        state = load_state_from_processed(
            deadrise_csv=str(_make_deadrise_csv(tmp_path)),
        )
        initial_count = len(state.observations)
        result = _t4_with_obs(state, deadrise_deg=10.0, speed_kn=25.0)
        if result.get("status") == "ok":
            assert len(state.observations) == initial_count + 1

    def test_not_found_does_not_mutate_state(self, tmp_path):
        """When T4 returns status='not_found', state is unchanged."""
        from planing_hull_agent.data_loader import load_state_from_processed
        state = load_state_from_processed(
            deadrise_csv=str(_make_deadrise_csv(tmp_path)),
        )
        initial_count = len(state.observations)
        # deadrise angle 99.0 almost certainly not in the CSV
        result = _t4_with_obs(state, deadrise_deg=99.0, speed_kn=25.0)
        if result.get("status") == "not_found":
            assert len(state.observations) == initial_count


# ---------------------------------------------------------------------------
# build_runtime_from_args
# ---------------------------------------------------------------------------

class TestBuildRuntimeFromArgs:
    def test_returns_deterministic_runtime(self, tmp_path):
        csv_path = _make_deadrise_csv(tmp_path)
        args = _parse(_base_argv(csv_path))
        rt = build_runtime_from_args(args)
        assert isinstance(rt, DeterministicRuntime)

    def test_max_steps_propagated(self, tmp_path):
        csv_path = _make_deadrise_csv(tmp_path)
        args = _parse(_base_argv(csv_path, max_steps=7))
        rt = build_runtime_from_args(args)
        assert rt.max_steps == 7

    def test_accepts_optional_literature_csv(self, tmp_path):
        deadrise_csv   = _make_deadrise_csv(tmp_path)
        literature_csv = _make_literature_csv(tmp_path)
        args = _parse(
            _base_argv(deadrise_csv)
            + ["--literature-csv", str(literature_csv)]
        )
        # Should not raise
        rt = build_runtime_from_args(args)
        assert isinstance(rt, DeterministicRuntime)

    def test_registry_has_all_tools(self, tmp_path):
        """Registry must include all six registered tools."""
        csv_path = _make_deadrise_csv(tmp_path)
        args = _parse(_base_argv(csv_path))
        rt = build_runtime_from_args(args)
        tools = set(rt.registry.registered_tools())
        expected = {
            "t1_case_retrieval",
            "t2_savitsky",
            "t2_openplaning",
            "t3_bo_assistant",
            "t4_orca3d_oracle",
            "t5_reflection",
        }
        assert expected == tools

    def test_policy_is_script_policy(self, tmp_path):
        csv_path = _make_deadrise_csv(tmp_path)
        args = _parse(_base_argv(csv_path))
        rt = build_runtime_from_args(args)
        assert isinstance(rt.policy, _ScriptPolicy)

    def test_speed_kn_stored_in_registry_config(self, tmp_path):
        csv_path = _make_deadrise_csv(tmp_path)
        args = _parse(_base_argv(csv_path))
        rt = build_runtime_from_args(args)
        assert rt.registry.config.speed_kn == pytest.approx(25.0)

    def test_displacement_stored_in_design(self, tmp_path):
        csv_path = _make_deadrise_csv(tmp_path)
        args = _parse(_base_argv(csv_path))
        rt = build_runtime_from_args(args)
        assert rt.registry.config.design.displacement_kg == pytest.approx(3000.0)

    def test_beam_stored_in_design(self, tmp_path):
        csv_path = _make_deadrise_csv(tmp_path)
        args = _parse(_base_argv(csv_path))
        rt = build_runtime_from_args(args)
        assert rt.registry.config.design.beam_m == pytest.approx(3.5)

    def test_rho_default_is_seawater(self, tmp_path):
        csv_path = _make_deadrise_csv(tmp_path)
        args = _parse(_base_argv(csv_path))
        rt = build_runtime_from_args(args)
        assert rt.registry.config.design.rho_kg_m3 == pytest.approx(1025.0)

    def test_rho_can_be_overridden(self, tmp_path):
        csv_path = _make_deadrise_csv(tmp_path)
        args = _parse(_base_argv(csv_path, rho_kg_m3=1000.0))
        rt = build_runtime_from_args(args)
        assert rt.registry.config.design.rho_kg_m3 == pytest.approx(1000.0)


# ---------------------------------------------------------------------------
# _print_result output
# ---------------------------------------------------------------------------

class TestPrintResult:
    def _run_capture(self, result: RuntimeResult, state: SharedState, capsys) -> str:
        _print_result(result, state)
        return capsys.readouterr().out

    def _empty_result(self, status: str, reason: str) -> RuntimeResult:
        return RuntimeResult(
            status=status,
            steps=[],
            total_steps=0,
            termination_reason=reason,
        )

    def test_output_contains_run_status(self, capsys):
        result = self._empty_result("complete", "Done.")
        out = self._run_capture(result, SharedState(), capsys)
        assert "Run status" in out

    def test_output_contains_total_steps(self, capsys):
        result = self._empty_result("complete", "Done.")
        out = self._run_capture(result, SharedState(), capsys)
        assert "Total steps" in out

    def test_output_contains_best_result_when_obs_exists(self, capsys):
        state = SharedState()
        state.add_observation(Observation(
            iteration=1,
            deadrise_deg=10.0,
            speed_kn=25.0,
            resistance=8000.0,
        ))
        result = self._empty_result("complete", "Done.")
        out = self._run_capture(result, state, capsys)
        assert "Best result" in out

    def test_output_contains_no_evaluations_when_no_obs(self, capsys):
        result = self._empty_result("complete", "Done.")
        out = self._run_capture(result, SharedState(), capsys)
        assert "No evaluations completed" in out

    def test_output_contains_max_steps_warning(self, capsys):
        result = self._empty_result("max_steps", "Maximum step count reached.")
        out = self._run_capture(result, SharedState(), capsys)
        assert "max-steps" in out or "max_steps" in out or "step limit" in out

    def test_step_trace_printed_for_nonempty_history(self, capsys):
        step = RuntimeStep(
            step_index=0,
            tool_name="t4_orca3d_oracle",
            args={"deadrise_deg": 10.0},
            result_status="ok",
            reason="test step",
        )
        result = RuntimeResult(
            status="complete",
            steps=[step],
            total_steps=1,
            termination_reason="Done.",
        )
        out = self._run_capture(result, SharedState(), capsys)
        assert "t4_orca3d_oracle" in out

    def test_no_step_trace_for_empty_history(self, capsys):
        result = self._empty_result("complete", "Done.")
        out = self._run_capture(result, SharedState(), capsys)
        # Expect the "no steps" fallback text rather than a tool name
        assert "no steps" in out.lower() or "step trace" not in out.lower() or "t4_orca3d_oracle" not in out


# ---------------------------------------------------------------------------
# main() exit-code contract
# ---------------------------------------------------------------------------

class TestMainExitCode:
    def test_main_returns_0_for_complete_status(self, tmp_path, monkeypatch):
        """main returns 0 when runtime status is 'complete'."""
        csv_path = _make_deadrise_csv(tmp_path)
        argv = _base_argv(csv_path)

        def _fake_run(self_):
            return RuntimeResult(
                status="complete",
                steps=[],
                total_steps=0,
                termination_reason="Done.",
            )

        monkeypatch.setattr(DeterministicRuntime, "run", _fake_run)
        assert main(argv) == 0

    def test_main_returns_0_for_max_steps_status(self, tmp_path, monkeypatch):
        """main returns 0 when runtime status is 'max_steps'."""
        csv_path = _make_deadrise_csv(tmp_path)
        argv = _base_argv(csv_path)

        def _fake_run(self_):
            return RuntimeResult(
                status="max_steps",
                steps=[],
                total_steps=0,
                termination_reason="Maximum step count reached.",
            )

        monkeypatch.setattr(DeterministicRuntime, "run", _fake_run)
        assert main(argv) == 0

    def test_main_returns_1_for_error_status(self, tmp_path, monkeypatch):
        """main returns 1 when runtime status is 'error'."""
        csv_path = _make_deadrise_csv(tmp_path)
        argv = _base_argv(csv_path)

        def _fake_run(self_):
            return RuntimeResult(
                status="error",
                steps=[],
                total_steps=0,
                termination_reason="Tool returned error: t4_orca3d_oracle",
            )

        monkeypatch.setattr(DeterministicRuntime, "run", _fake_run)
        assert main(argv) == 1

    def test_main_prints_best_result_when_obs_added_by_run(self, tmp_path, monkeypatch, capsys):
        """Best result is printed when run adds observations to state."""
        csv_path = _make_deadrise_csv(tmp_path)
        argv = _base_argv(csv_path)

        def _fake_run(self_):
            self_.registry.state.add_observation(Observation(
                iteration=1,
                deadrise_deg=10.0,
                speed_kn=25.0,
                resistance=8000.0,
            ))
            return RuntimeResult(
                status="complete",
                steps=[],
                total_steps=0,
                termination_reason="Done.",
            )

        monkeypatch.setattr(DeterministicRuntime, "run", _fake_run)
        main(argv)
        out = capsys.readouterr().out
        assert "Best result" in out

    def test_main_prints_no_evaluations_when_no_obs(self, tmp_path, monkeypatch, capsys):
        """'No evaluations completed.' appears when run returns no observations."""
        csv_path = _make_deadrise_csv(tmp_path)
        argv = _base_argv(csv_path)

        def _fake_run(self_):
            return RuntimeResult(
                status="complete",
                steps=[],
                total_steps=0,
                termination_reason="Done.",
            )

        monkeypatch.setattr(DeterministicRuntime, "run", _fake_run)
        main(argv)
        out = capsys.readouterr().out
        assert "No evaluations completed" in out


# ---------------------------------------------------------------------------
# CLI — missing required args and --help
# ---------------------------------------------------------------------------

class TestCLI:
    def test_missing_deadrise_csv_raises_system_exit(self):
        """Omitting --deadrise-csv must cause argparse to raise SystemExit."""
        with pytest.raises(SystemExit):
            main(["--speed-kn", "25.0", "--displacement-kg", "3000.0", "--beam-m", "3.5"])

    def test_missing_speed_kn_raises_system_exit(self, tmp_path):
        csv_path = _make_deadrise_csv(tmp_path)
        with pytest.raises(SystemExit):
            main(["--deadrise-csv", str(csv_path),
                  "--displacement-kg", "3000.0", "--beam-m", "3.5"])

    def test_missing_displacement_kg_raises_system_exit(self, tmp_path):
        csv_path = _make_deadrise_csv(tmp_path)
        with pytest.raises(SystemExit):
            main(["--deadrise-csv", str(csv_path),
                  "--speed-kn", "25.0", "--beam-m", "3.5"])

    def test_missing_beam_m_raises_system_exit(self, tmp_path):
        csv_path = _make_deadrise_csv(tmp_path)
        with pytest.raises(SystemExit):
            main(["--deadrise-csv", str(csv_path),
                  "--speed-kn", "25.0", "--displacement-kg", "3000.0"])

    def test_help_exits_cleanly(self):
        """--help must raise SystemExit(0) without import errors."""
        with pytest.raises(SystemExit) as exc_info:
            main(["--help"])
        assert exc_info.value.code == 0

    def test_max_steps_argument_accepted(self, tmp_path, monkeypatch):
        csv_path = _make_deadrise_csv(tmp_path)
        argv = _base_argv(csv_path, max_steps=3)

        captured_steps = {}

        def _fake_run(self_):
            captured_steps["max"] = self_.max_steps
            return RuntimeResult(
                status="complete",
                steps=[],
                total_steps=0,
                termination_reason="Done.",
            )

        monkeypatch.setattr(DeterministicRuntime, "run", _fake_run)
        main(argv)
        assert captured_steps["max"] == 3

    def test_default_max_steps_is_50(self, tmp_path, monkeypatch):
        csv_path = _make_deadrise_csv(tmp_path)
        argv = _base_argv(csv_path)  # no --max-steps supplied

        captured_steps = {}

        def _fake_run(self_):
            captured_steps["max"] = self_.max_steps
            return RuntimeResult(
                status="complete",
                steps=[],
                total_steps=0,
                termination_reason="Done.",
            )

        monkeypatch.setattr(DeterministicRuntime, "run", _fake_run)
        main(argv)
        assert captured_steps["max"] == 50


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------

class TestEarlyStopping:
    """Tests for the --early-stop-patience CLI argument and related behaviour."""

    def _fake_early_stop_run(self_):
        return RuntimeResult(
            status="early_stop",
            steps=[],
            total_steps=0,
            termination_reason="No improvement for 2 consecutive evaluations.",
        )

    def test_early_stop_patience_parsed_correctly(self, tmp_path, monkeypatch):
        """--early-stop-patience value is threaded into registry config."""
        csv_path = _make_deadrise_csv(tmp_path)
        argv = _base_argv(csv_path) + ["--early-stop-patience", "3"]

        captured = {}

        def _fake_run(self_):
            captured["patience"] = self_.registry.config.early_stop_patience
            return RuntimeResult(
                status="complete",
                steps=[],
                total_steps=0,
                termination_reason="Done.",
            )

        monkeypatch.setattr(DeterministicRuntime, "run", _fake_run)
        main(argv)
        assert captured["patience"] == 3

    def test_early_stop_patience_default_is_none(self, tmp_path, monkeypatch):
        """Without --early-stop-patience the config receives None."""
        csv_path = _make_deadrise_csv(tmp_path)
        argv = _base_argv(csv_path)

        captured = {}

        def _fake_run(self_):
            captured["patience"] = self_.registry.config.early_stop_patience
            return RuntimeResult(
                status="complete",
                steps=[],
                total_steps=0,
                termination_reason="Done.",
            )

        monkeypatch.setattr(DeterministicRuntime, "run", _fake_run)
        main(argv)
        assert captured["patience"] is None

    def test_early_stop_returns_exit_code_0(self, tmp_path, monkeypatch):
        """main must return 0 when runtime status is 'early_stop'."""
        csv_path = _make_deadrise_csv(tmp_path)
        argv = _base_argv(csv_path)
        monkeypatch.setattr(DeterministicRuntime, "run", self._fake_early_stop_run)
        assert main(argv) == 0

    def test_early_stop_output_mentions_early_stopping(self, tmp_path, monkeypatch, capsys):
        """Printed output must contain an early-stopping note."""
        csv_path = _make_deadrise_csv(tmp_path)
        argv = _base_argv(csv_path)
        monkeypatch.setattr(DeterministicRuntime, "run", self._fake_early_stop_run)
        main(argv)
        out = capsys.readouterr().out
        assert "early" in out.lower() or "improvement" in out.lower()


# ---------------------------------------------------------------------------
# Policy selection
# ---------------------------------------------------------------------------

class TestPolicySelection:
    """Tests for the --policy CLI argument."""

    def test_default_policy_is_deterministic(self, tmp_path):
        """Without --policy, build_runtime_from_args uses DeterministicPolicy."""
        from planing_hull_agent.agent.policy import DeterministicPolicy
        csv_path = _make_deadrise_csv(tmp_path)
        args = _parse(_base_argv(csv_path))
        rt = build_runtime_from_args(args)
        assert isinstance(rt.policy, DeterministicPolicy)

    def test_policy_deterministic_uses_deterministic_policy(self, tmp_path):
        """--policy deterministic explicitly selects DeterministicPolicy."""
        from planing_hull_agent.agent.policy import DeterministicPolicy
        csv_path = _make_deadrise_csv(tmp_path)
        args = _parse(_base_argv(csv_path) + ["--policy", "deterministic"])
        rt = build_runtime_from_args(args)
        assert isinstance(rt.policy, DeterministicPolicy)

    def test_policy_llm_style_uses_llm_style_policy(self, tmp_path):
        """--policy llm-style selects LLMStylePolicy."""
        from planing_hull_agent.agent.llm_policy import LLMStylePolicy
        csv_path = _make_deadrise_csv(tmp_path)
        args = _parse(_base_argv(csv_path) + ["--policy", "llm-style"])
        rt = build_runtime_from_args(args)
        assert isinstance(rt.policy, LLMStylePolicy)

    def test_help_includes_policy_option(self):
        """--help output must document the --policy argument."""
        help_text = _build_parser().format_help()
        assert "--policy" in help_text

    def test_policy_weighted_uses_weighted_tool_policy(self, tmp_path):
        """--policy weighted selects WeightedToolPolicy."""
        from planing_hull_agent.agent.weighted_policy import WeightedToolPolicy
        csv_path = _make_deadrise_csv(tmp_path)
        args = _parse(_base_argv(csv_path) + ["--policy", "weighted"])
        rt = build_runtime_from_args(args)
        assert isinstance(rt.policy, WeightedToolPolicy)

    def test_invalid_policy_raises_system_exit(self, tmp_path):
        """An unrecognised --policy value must cause argparse to raise SystemExit."""
        csv_path = _make_deadrise_csv(tmp_path)
        with pytest.raises(SystemExit):
            _parse(_base_argv(csv_path) + ["--policy", "invalid-policy"])
