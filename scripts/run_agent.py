"""
scripts/run_agent.py — End-to-end deterministic optimisation demo.

Runs one full planing hull deadrise optimisation loop on processed ORCA3D
CSV data using the DeterministicRuntime and DeterministicPolicy.

No LLM calls; no ollama; no async; no plotting.

Usage example
-------------
python scripts/run_agent.py \\
    --deadrise-csv  data/orca3d_deadrise.csv \\
    --speed-kn      25.0 \\
    --displacement-kg 3000.0 \\
    --beam-m        3.5

Design note — state-mutation bridge
------------------------------------
T4 (query_oracle) is a pure lookup tool that intentionally does not add
an Observation to SharedState.  '_t4_with_obs' is a thin wrapper that
calls query_oracle and, on success, creates and appends an Observation to
SharedState.  It is registered as 't4_orca3d_oracle' so the rest of the
system never sees the difference.

DeterministicPolicy dispatches T3 internally and returns T4 as the outer
decision for both the cold-start case (no observations) and the
steady-state case (obs + reflection present).  No script-local policy
subclass is required.
"""

from __future__ import annotations

import argparse
import sys

from planing_hull_agent.data_loader import load_state_from_processed
from planing_hull_agent.state import DesignConfig, Observation, SharedState
from planing_hull_agent.agent.policy import DeterministicPolicy, PolicyDecision
from planing_hull_agent.agent.llm_policy import LLMStylePolicy
from planing_hull_agent.agent.weighted_policy import WeightedToolPolicy
from planing_hull_agent.agent.real_llm_policy import RealLLMPolicy
from planing_hull_agent.agent.registry import RegistryConfig, ToolRegistry
from planing_hull_agent.agent.runtime import DeterministicRuntime, RuntimeResult
from planing_hull_agent.tools.t1_case_retrieval import retrieve_cases
from planing_hull_agent.tools.t2_savitsky import estimate as _savitsky_estimate
from planing_hull_agent.tools.t2_openplaning import estimate_openplaning as _op_estimate
from planing_hull_agent.tools.t3_bo_assistant import suggest
from planing_hull_agent.tools.t4_orca3d_oracle import query_oracle
from planing_hull_agent.tools.t5_reflection import reflect

# Backward-compatibility alias.  _ScriptPolicy was a DeterministicPolicy
# subclass that bridged the old Rule 1 cold-start gap; it is no longer
# needed because DeterministicPolicy now handles cold start internally.
# The alias is preserved so that existing tests can import the name without
# modification.
_ScriptPolicy = DeterministicPolicy


# ---------------------------------------------------------------------------
# T4 wrapper — adds Observation to state on successful oracle lookup
# ---------------------------------------------------------------------------

def _t4_with_obs(
    state: SharedState,
    *,
    deadrise_deg: float,
    speed_kn: float,
    **kwargs,
) -> dict:
    """
    Dispatch T4 and record the result as an Observation when successful.

    A new Observation is appended to *state* only when T4 returns
    ``status="ok"``.  Failed lookups (``"not_found"``) are returned as-is
    without mutating state — the angle remains a candidate for future
    evaluation.
    """
    result = query_oracle(state, deadrise_deg=deadrise_deg, speed_kn=speed_kn, **kwargs)

    if result.get("status") == "ok":
        obs = Observation(
            iteration=state.current_iteration + 1,
            deadrise_deg=result["deadrise_deg"],
            speed_kn=result["speed_kn"],
            resistance=result["resistance_N"],
            trim_deg=result.get("trim_deg"),
            heave=result.get("heave_m"),
            tool_name="t4_orca3d_oracle",
            status="ok",
        )
        state.add_observation(obs)

    return result


# ---------------------------------------------------------------------------
# Runtime builder
# ---------------------------------------------------------------------------

def build_runtime_from_args(args) -> DeterministicRuntime:
    """
    Build a fully-wired ``DeterministicRuntime`` from parsed CLI arguments.

    Steps
    -----
    1. Load ``SharedState`` from the ORCA3D CSV (and optional literature CSV).
    2. Create ``DesignConfig`` from hull geometry arguments.
    3. Create ``RegistryConfig`` (speed + design).
    4. Create ``ToolRegistry`` and register all five tools.
    5. Create ``DeterministicPolicy``.
    6. Create and return ``DeterministicRuntime``.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments (see ``_build_parser``).
    """
    # 1. State
    db_speeds: set[float] | None = None
    if args.database_speeds:
        db_speeds = {float(s) for s in args.database_speeds.split(",")}

    state = load_state_from_processed(
        deadrise_csv=args.deadrise_csv,
        literature_csv=args.literature_csv,
        design_brief="Minimise resistance at target speed.",
        database_speeds=db_speeds,
        test_speed_kn=args.speed_kn if db_speeds is not None else None,
    )

    # 1b. Long-term case library (optional) — adds past observations with
    #     real resistance values to state.case_records so T1 can retrieve them.
    if args.case_library:
        from planing_hull_agent.memory.case_library import CaseLibrary
        lib_records = CaseLibrary.load(args.case_library)
        for r in lib_records:
            state.add_case(r)
        if lib_records:
            print(
                f"[case library] loaded {len(lib_records)} records "
                f"from {args.case_library}"
            )

    # 2–3. Design and config
    design = DesignConfig(
        displacement_kg = args.displacement_kg,
        beam_m          = args.beam_m,
        rho_kg_m3       = args.rho_kg_m3,
        lcg_m           = args.lcg_m,
        vcg_m           = args.vcg_m,
        loa_m           = args.loa_m,
    )
    config = RegistryConfig(
        speed_kn             = args.speed_kn,
        design               = design,
        kappa                = args.kappa,
        early_stop_patience  = args.early_stop_patience,
    )

    # 4. Registry
    registry = ToolRegistry(state=state, config=config)
    registry.register("t1_case_retrieval", retrieve_cases)
    registry.register("t2_savitsky",       lambda s, **kw: _savitsky_estimate(**kw))
    registry.register("t2_openplaning",    lambda s, **kw: _op_estimate(**kw))
    registry.register("t3_bo_assistant",   suggest)
    registry.register("t4_orca3d_oracle",  _t4_with_obs)
    registry.register("t5_reflection",     reflect)

    # 5. Policy
    if args.policy == "deterministic":
        policy = DeterministicPolicy()
    elif args.policy == "llm-style":
        policy = LLMStylePolicy()
    elif args.policy == "weighted":
        policy = WeightedToolPolicy(
            use_literature_prior=args.use_literature_prior,
        )
    elif args.policy == "real-llm":
        policy = RealLLMPolicy()
    else:
        raise ValueError(f"Unknown policy: {args.policy!r}")

    # 6. Runtime
    return DeterministicRuntime(
        registry=registry,
        policy=policy,
        max_steps=args.max_steps,
    )


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _print_result(result: RuntimeResult, state: SharedState) -> None:
    """Print a readable run trace and best-result summary to stdout."""
    print(f"\nRun status:   {result.status}")
    print(f"Total steps:  {result.total_steps}")
    print(f"Reason:       {result.termination_reason}")

    if result.steps:
        print("\nStep trace:")
        # _t4_with_obs appends one Observation per successful T4 call in step
        # order.  We walk the observations list in parallel with successful T4
        # steps to retrieve deadrise_deg and resistance_N for the trace line.
        t4_obs_idx = 0
        for step in result.steps:
            line = (
                f"  [{step.step_index:3d}]  {step.tool_name:<22s}"
                f"  status={step.result_status:<12s}  {step.reason}"
            )
            if step.tool_name == "t4_orca3d_oracle":
                deadrise = step.args.get("deadrise_deg")
                resistance = None
                if step.result_status == "ok" and t4_obs_idx < len(state.observations):
                    resistance = state.observations[t4_obs_idx].resistance
                    t4_obs_idx += 1
                if deadrise is not None:
                    line += f"  deadrise={deadrise:.1f}°"
                if resistance is not None:
                    line += f"  resistance={resistance:.0f} N"
            print(line)
    else:
        print("\n(no steps recorded)")

    print()

    best = state.best_observation()
    if best is not None:
        print("Best result:")
        print(f"  deadrise_deg  = {best.deadrise_deg:.1f} °")
        print(f"  speed_kn      = {best.speed_kn:.1f} kn")
        print(f"  resistance_N  = {best.resistance:.0f} N")
    else:
        print("No evaluations completed.")

    if result.status == "max_steps":
        print(
            "\nWarning: search did not converge within the step limit.  "
            "Try increasing --max-steps."
        )

    if result.status == "early_stop":
        print(
            "\nNote: Search terminated early — no improvement was detected "
            "within the configured patience window.  "
            "Try increasing --early-stop-patience or disabling it entirely."
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Run a deterministic planing hull deadrise optimisation loop "
            "on pre-computed ORCA3D resistance data."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--deadrise-csv", required=True,
        help="Path to the ORCA3D deadrise resistance CSV file.",
    )
    p.add_argument(
        "--literature-csv", default=None,
        help="Optional path to a literature benchmark CSV file.",
    )
    p.add_argument(
        "--database-speeds", default=None,
        help=(
            "Comma-separated list of historical reference speeds (kn) to load "
            "as T1 case records.  Rows at these speeds are stripped of "
            "resistance values and used as context only.  All other speeds "
            "in the CSV are treated as the test-speed oracle.  "
            "Example: --database-speeds 26,28,30,32"
        ),
    )
    p.add_argument(
        "--case-library", default=None,
        help=(
            "Path to the long-term case library CSV.  "
            "Records from past runs are loaded at startup so T1 can retrieve "
            "historically evaluated resistance values.  "
            "After each successful run the new observations are appended "
            "automatically (file is created if it does not exist)."
        ),
    )
    p.add_argument(
        "--speed-kn", required=True, type=float,
        help="Target vessel speed in knots.",
    )
    p.add_argument(
        "--displacement-kg", required=True, type=float,
        help="Vessel displacement in kilograms.",
    )
    p.add_argument(
        "--beam-m", required=True, type=float,
        help="Hull beam in metres.",
    )
    p.add_argument(
        "--rho-kg-m3", default=1025.0, type=float,
        help="Water density in kg/m³.",
    )
    p.add_argument(
        "--lcg-m", default=None, type=float,
        help=(
            "Longitudinal centre of gravity measured from the transom, in metres. "
            "Required (along with --vcg-m and --loa-m) to enable the OpenPlaning "
            "T2 solver.  When omitted, the policy falls back to the Savitsky "
            "closed-form approximation."
        ),
    )
    p.add_argument(
        "--vcg-m", default=None, type=float,
        help=(
            "Vertical centre of gravity measured above the keel, in metres. "
            "Required (along with --lcg-m and --loa-m) to enable OpenPlaning."
        ),
    )
    p.add_argument(
        "--loa-m", default=None, type=float,
        help=(
            "Length overall of the hull, in metres. "
            "Required (along with --lcg-m and --vcg-m) to enable OpenPlaning."
        ),
    )
    p.add_argument(
        "--max-steps", default=50, type=int,
        help="Maximum number of optimisation steps.",
    )
    p.add_argument(
        "--kappa", default=2.0, type=float,
        help="UCB exploration weight for the BO assistant (T3). "
             "Higher values favour exploration; lower values favour exploitation.",
    )
    p.add_argument(
        "--early-stop-patience", default=None, type=int,
        help=(
            "Stop early after this many consecutive non-improving T4 evaluations. "
            "None (default) disables early stopping."
        ),
    )
    p.add_argument(
        "--use-literature-prior",
        action="store_true",
        default=False,
        help=(
            "Enable the literature prior in WeightedToolPolicy.  "
            "Only use when literature_csv contains data geometrically "
            "comparable to the current hull.  Disabled by default to "
            "prevent unrelated reference data from biasing candidate scoring."
        ),
    )
    p.add_argument(
        "--policy",
        choices=["deterministic", "llm-style", "weighted", "real-llm"],
        default="deterministic",
        help=(
            "Policy to use for the optimisation loop.  "
            "'deterministic' (default) uses the rule-based DeterministicPolicy.  "
            "'llm-style' uses the LLMStylePolicy scaffold that consults T1/T2/T3 "
            "internally before each T4 decision.  "
            "'weighted' uses WeightedToolPolicy, which scores every unevaluated "
            "candidate with a weighted combination of T1, T2, T3, and literature "
            "signals — the BO suggestion can be overridden when the physics model "
            "predicts better performance elsewhere.  "
            "'real-llm' uses RealLLMPolicy, which sends the same scored candidate "
            "table to the NTNU IDUN / Mistral API and lets the LLM choose the next "
            "evaluation angle.  Requires env vars IDUN_BASE_URL, IDUN_MODEL, "
            "IDUN_API_KEY.  Falls back to WeightedToolPolicy on any API failure."
        ),
    )
    return p


def main(argv: list[str] | None = None) -> int:
    """
    Parse arguments, run the optimisation loop, and print results.

    Returns
    -------
    int
        0 for status ``"complete"`` or ``"max_steps"``.
        1 for status ``"error"``.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    runtime = build_runtime_from_args(args)
    result = runtime.run()
    state = runtime.registry.state

    _print_result(result, state)

    # Persist observations to the long-term case library for future T1 retrieval.
    if args.case_library and result.status in {"complete", "max_steps", "early_stop"}:
        from planing_hull_agent.memory.case_library import CaseLibrary
        design_cfg = runtime.registry.config.design
        added = CaseLibrary.append(
            args.case_library,
            state.observations,
            displacement_kg = design_cfg.displacement_kg,
            beam_m          = design_cfg.beam_m,
            speed_kn        = args.speed_kn,
            lcg_m           = getattr(design_cfg, "lcg_m", None),
            vcg_m           = getattr(design_cfg, "vcg_m", None),
            loa_m           = getattr(design_cfg, "loa_m", None),
        )
        if added:
            print(
                f"[case library] saved {added} observations to {args.case_library}"
            )

    return 0 if result.status in {"complete", "max_steps", "early_stop"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
