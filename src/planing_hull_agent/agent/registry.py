"""
agent/registry.py — Tool registry for the planing hull agent.

Binds registered tool functions to a SharedState and RegistryConfig,
then dispatches calls by tool name.  State is injected automatically
so callers only supply the extra keyword arguments.

No LLM calls; no ollama; fully deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from planing_hull_agent.state import DesignConfig, SharedState
from planing_hull_agent.tools.t2_savitsky import estimate as _savitsky_estimate


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class RegistryConfig:
    """
    Runtime query parameters for one optimisation run.

    speed_kn is the target query speed; it is intentionally separate from
    DesignConfig because the same hull may be evaluated at multiple speeds.

    design holds the fixed hull geometry and fluid properties.  When set,
    the registry can build a physics-informed Savitsky prior for T3.

    kappa is the UCB exploration weight forwarded to T3 (t3_bo_assistant).
    Higher values favour exploration; lower values favour exploitation.
    The default of 2.0 matches T3's own default.  Any caller-supplied kappa
    inside dispatch args is silently replaced by this value so the
    configuration is the single source of truth.

    early_stop_patience controls early termination.  None disables it.
    An integer N stops the run after N consecutive T4 evaluations that do
    not improve on the current best resistance.  Only successful T4
    evaluations (status == "ok") count toward the patience counter.

    random_state controls the T3 BO initialisation seed.  When set, the
    registry injects it into every t3_bo_assistant dispatch so that both
    the space-filling warm-start and the GP hyperparameter optimisation are
    reproducibly seed-dependent.  None (default) preserves the original
    deterministic behaviour (fixed first/last/mid warm-start, GP seed = 0).
    An explicit ``random_state`` key inside dispatch args takes precedence.
    """

    speed_kn: float
    design: DesignConfig | None = None
    kappa: float = 2.0
    early_stop_patience: int | None = None
    random_state: int | None = None


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class ToolRegistry:
    """
    Lightweight dispatcher that maps tool names to callables.

    All tools share the same ``SharedState`` and ``RegistryConfig`` via
    the registry instance.  On every ``dispatch`` call the tool is invoked
    as ``fn(state, **args)`` — state is injected automatically.
    """

    def __init__(self, state: SharedState, config: RegistryConfig) -> None:
        self.state = state
        self.config = config
        self._tools: dict[str, Callable] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, name: str, fn: Callable) -> None:
        """Register a tool function under *name*."""
        self._tools[name] = fn

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def dispatch(self, tool_name: str, args: dict) -> dict:
        """
        Call a registered tool by name.

        Parameters
        ----------
        tool_name : str
            Key used when the tool was registered.
        args : dict
            Extra keyword arguments forwarded to the tool.

        Returns
        -------
        dict
            The tool's return value, or a ``{"status": "error", ...}`` dict
            if the tool is not registered or raises during execution.
        """
        if tool_name not in self._tools:
            return {
                "status":    "error",
                "tool_name": tool_name,
                "message":   f"Tool '{tool_name}' is not registered.",
            }
        try:
            if tool_name == "t3_bo_assistant":
                # kappa: config is authoritative — strip any caller-supplied value.
                # random_state: caller-supplied value takes precedence; fall back
                # to config.random_state so all internal T3 calls (WeightedPolicy,
                # RealLLMPolicy, PureBOPolicy) inherit the same seed automatically.
                call_args = {k: v for k, v in args.items() if k != "kappa"}
                call_args["kappa"] = self.config.kappa
                if "random_state" not in call_args and self.config.random_state is not None:
                    call_args["random_state"] = self.config.random_state
                return self._tools[tool_name](self.state, **call_args)
            return self._tools[tool_name](self.state, **args)
        except Exception as exc:
            return {
                "status":    "error",
                "tool_name": tool_name,
                "message":   str(exc),
            }

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def registered_tools(self) -> list[str]:
        """Return the names of all currently registered tools."""
        return list(self._tools.keys())

    # ------------------------------------------------------------------
    # Prior construction
    # ------------------------------------------------------------------

    def make_prior_fn(self) -> Callable | None:
        """
        Return a Savitsky physics prior for ``t3_bo_assistant``, or None.

        When ``config.design`` is set the returned callable wraps
        ``t2_savitsky.estimate`` with the hull geometry fixed from the design.
        The closure signature matches the ``prior_mean_fn`` interface expected
        by T3::

            prior_fn(*, deadrise_deg: float, speed_kn: float) -> dict

        T3's ``_call_prior`` helper extracts ``resistance_N`` from the dict and
        handles any error response gracefully, so no extra guarding is needed
        here.

        Returns ``None`` when ``config.design is None``, meaning T3 will
        proceed without a physics prior.
        """
        design = self.config.design
        if design is None:
            return None

        def _prior(*, deadrise_deg: float, speed_kn: float) -> dict:
            return _savitsky_estimate(
                deadrise_deg=deadrise_deg,
                speed_kn=speed_kn,
                displacement_kg=design.displacement_kg,
                beam_m=design.beam_m,
                rho_kg_m3=design.rho_kg_m3,
            )

        return _prior
