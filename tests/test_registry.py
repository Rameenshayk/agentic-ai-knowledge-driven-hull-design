"""
tests/test_registry.py — unit tests for agent/registry.py.

No CSV files; no LLM; no ollama.
"""

import pytest

from planing_hull_agent.state import DesignConfig, SharedState
from planing_hull_agent.agent.registry import RegistryConfig, ToolRegistry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_registry(
    *,
    speed_kn: float = 25.0,
    state: SharedState | None = None,
    design: DesignConfig | None = None,
    kappa: float = 2.0,
) -> ToolRegistry:
    return ToolRegistry(
        state=state or SharedState(),
        config=RegistryConfig(speed_kn=speed_kn, design=design, kappa=kappa),
    )


_BASE_DESIGN = DesignConfig(displacement_kg=3000.0, beam_m=3.5)


# ---------------------------------------------------------------------------
# RegistryConfig
# ---------------------------------------------------------------------------

class TestRegistryConfig:
    def test_speed_kn_stored(self):
        cfg = RegistryConfig(speed_kn=28.0)
        assert cfg.speed_kn == 28.0

    def test_is_dataclass(self):
        assert hasattr(RegistryConfig, "__dataclass_fields__")

    def test_design_defaults_to_none(self):
        cfg = RegistryConfig(speed_kn=25.0)
        assert cfg.design is None

    def test_design_can_be_set(self):
        cfg = RegistryConfig(speed_kn=25.0, design=_BASE_DESIGN)
        assert cfg.design is _BASE_DESIGN

    def test_design_geometry_accessible(self):
        cfg = RegistryConfig(speed_kn=25.0, design=_BASE_DESIGN)
        assert cfg.design.displacement_kg == 3000.0
        assert cfg.design.beam_m == 3.5

    def test_kappa_default_is_2_0(self):
        cfg = RegistryConfig(speed_kn=25.0)
        assert cfg.kappa == 2.0

    def test_kappa_can_be_overridden(self):
        cfg = RegistryConfig(speed_kn=25.0, kappa=3.5)
        assert cfg.kappa == 3.5

    def test_early_stop_patience_default_is_none(self):
        cfg = RegistryConfig(speed_kn=25.0)
        assert cfg.early_stop_patience is None

    def test_early_stop_patience_accepts_integer(self):
        cfg = RegistryConfig(speed_kn=25.0, early_stop_patience=3)
        assert cfg.early_stop_patience == 3


# ---------------------------------------------------------------------------
# ToolRegistry — construction
# ---------------------------------------------------------------------------

class TestToolRegistryConstruction:
    def test_state_accessible(self):
        state = SharedState()
        reg   = make_registry(state=state)
        assert reg.state is state

    def test_config_accessible(self):
        reg = make_registry(speed_kn=30.0)
        assert reg.config.speed_kn == 30.0

    def test_no_tools_registered_initially(self):
        reg = make_registry()
        assert reg.registered_tools() == []


# ---------------------------------------------------------------------------
# Registration and dispatch
# ---------------------------------------------------------------------------

class TestDispatch:
    def test_register_and_dispatch(self):
        reg = make_registry()
        reg.register("echo", lambda state, **kw: {"status": "ok", **kw})
        result = reg.dispatch("echo", {"val": 99})
        assert result["status"] == "ok"
        assert result["val"] == 99

    def test_dispatch_unknown_tool_returns_error(self):
        reg = make_registry()
        result = reg.dispatch("no_such_tool", {})
        assert result["status"] == "error"

    def test_dispatch_unknown_includes_tool_name(self):
        reg = make_registry()
        result = reg.dispatch("no_such_tool", {})
        assert result["tool_name"] == "no_such_tool"

    def test_dispatch_exception_returns_error(self):
        reg = make_registry()
        reg.register("bad", lambda state, **kw: (_ for _ in ()).throw(ValueError("boom")))
        result = reg.dispatch("bad", {})
        assert result["status"] == "error"
        assert "boom" in result["message"]

    def test_state_injected_as_first_argument(self):
        state    = SharedState()
        reg      = make_registry(state=state)
        captured = {}
        def capture(s, **kw):
            captured["state"] = s
            return {"status": "ok"}
        reg.register("capture", capture)
        reg.dispatch("capture", {})
        assert captured["state"] is state

    def test_args_forwarded_to_tool(self):
        reg = make_registry()
        received = {}
        def recorder(state, **kw):
            received.update(kw)
            return {"status": "ok"}
        reg.register("rec", recorder)
        reg.dispatch("rec", {"x": 1, "y": 2})
        assert received == {"x": 1, "y": 2}


# ---------------------------------------------------------------------------
# Introspection
# ---------------------------------------------------------------------------

class TestRegisteredTools:
    def test_lists_registered_names(self):
        reg = make_registry()
        reg.register("t1", lambda s, **kw: {})
        reg.register("t2", lambda s, **kw: {})
        assert set(reg.registered_tools()) == {"t1", "t2"}

    def test_returns_list(self):
        reg = make_registry()
        assert isinstance(reg.registered_tools(), list)


# ---------------------------------------------------------------------------
# make_prior_fn
# ---------------------------------------------------------------------------

class TestMakePriorFn:
    def test_returns_none_when_design_is_none(self):
        reg = make_registry()
        assert reg.make_prior_fn() is None

    def test_returns_callable_when_design_set(self):
        reg = make_registry(design=_BASE_DESIGN)
        assert callable(reg.make_prior_fn())

    def test_prior_fn_accepts_keyword_deadrise_and_speed(self):
        reg = make_registry(design=_BASE_DESIGN)
        fn  = reg.make_prior_fn()
        result = fn(deadrise_deg=10.0, speed_kn=25.0)
        assert result is not None

    def test_prior_fn_returns_dict(self):
        reg = make_registry(design=_BASE_DESIGN)
        fn  = reg.make_prior_fn()
        assert isinstance(fn(deadrise_deg=10.0, speed_kn=25.0), dict)

    def test_prior_fn_result_has_resistance_N(self):
        reg = make_registry(design=_BASE_DESIGN)
        fn  = reg.make_prior_fn()
        result = fn(deadrise_deg=10.0, speed_kn=25.0)
        assert "resistance_N" in result
        assert isinstance(result["resistance_N"], float)

    def test_prior_fn_resistance_is_positive(self):
        reg = make_registry(design=_BASE_DESIGN)
        fn  = reg.make_prior_fn()
        assert fn(deadrise_deg=10.0, speed_kn=25.0)["resistance_N"] > 0.0

    def test_prior_fn_varies_with_speed(self):
        reg    = make_registry(design=_BASE_DESIGN)
        fn     = reg.make_prior_fn()
        r_slow = fn(deadrise_deg=10.0, speed_kn=15.0)["resistance_N"]
        r_fast = fn(deadrise_deg=10.0, speed_kn=35.0)["resistance_N"]
        assert r_fast != r_slow

    def test_prior_fn_uses_design_rho(self):
        """Fresh-water design produces lower resistance than seawater default."""
        seawater  = DesignConfig(displacement_kg=3000.0, beam_m=3.5, rho_kg_m3=1025.0)
        freshwater = DesignConfig(displacement_kg=3000.0, beam_m=3.5, rho_kg_m3=1000.0)
        r_sea   = make_registry(design=seawater).make_prior_fn()(deadrise_deg=10.0, speed_kn=25.0)
        r_fresh = make_registry(design=freshwater).make_prior_fn()(deadrise_deg=10.0, speed_kn=25.0)
        assert r_sea["resistance_N"] > r_fresh["resistance_N"]

    def test_multiple_calls_deterministic(self):
        """Each call to make_prior_fn returns an independent but equivalent closure."""
        reg = make_registry(design=_BASE_DESIGN)
        fn1 = reg.make_prior_fn()
        fn2 = reg.make_prior_fn()
        assert (
            fn1(deadrise_deg=10.0, speed_kn=25.0)["resistance_N"]
            == fn2(deadrise_deg=10.0, speed_kn=25.0)["resistance_N"]
        )


# ---------------------------------------------------------------------------
# T3 kappa injection
# ---------------------------------------------------------------------------

class TestT3KappaInjection:
    """
    Verify that dispatch of 't3_bo_assistant' always uses config.kappa,
    regardless of what is (or is not) supplied in the args dict.
    """

    def _capture_tool(self, received: dict):
        """Return a tool function that records its kwargs into *received*."""
        def _fn(state, **kw):
            received.update(kw)
            return {"status": "ok"}
        return _fn

    def test_config_kappa_forwarded_to_t3(self):
        """dispatch('t3_bo_assistant') must pass config.kappa to the tool."""
        reg = make_registry(kappa=3.5)
        received: dict = {}
        reg.register("t3_bo_assistant", self._capture_tool(received))
        reg.dispatch("t3_bo_assistant", {"speed_kn": 25.0})
        assert received.get("kappa") == 3.5

    def test_default_kappa_forwarded_when_not_overridden(self):
        """Default config.kappa == 2.0 must reach the tool."""
        reg = make_registry()          # kappa defaults to 2.0
        received: dict = {}
        reg.register("t3_bo_assistant", self._capture_tool(received))
        reg.dispatch("t3_bo_assistant", {"speed_kn": 25.0})
        assert received.get("kappa") == 2.0

    def test_user_provided_kappa_in_args_is_overridden(self):
        """A kappa key supplied by the caller must be replaced by config.kappa."""
        reg = make_registry(kappa=1.5)
        received: dict = {}
        reg.register("t3_bo_assistant", self._capture_tool(received))
        reg.dispatch("t3_bo_assistant", {"speed_kn": 25.0, "kappa": 99.0})
        assert received.get("kappa") == 1.5

    def test_original_args_dict_not_mutated(self):
        """dispatch must not modify the caller's args dict."""
        reg = make_registry(kappa=3.0)
        reg.register("t3_bo_assistant", self._capture_tool({}))
        original = {"speed_kn": 25.0, "kappa": 99.0}
        snapshot = dict(original)
        reg.dispatch("t3_bo_assistant", original)
        assert original == snapshot

    def test_kappa_not_injected_into_non_t3_tools(self):
        """Non-T3 tools must not have kappa silently added to their args."""
        reg = make_registry(kappa=3.5)
        received: dict = {}
        reg.register("t4_orca3d_oracle", self._capture_tool(received))
        reg.dispatch("t4_orca3d_oracle", {"deadrise_deg": 10.0})
        assert "kappa" not in received
