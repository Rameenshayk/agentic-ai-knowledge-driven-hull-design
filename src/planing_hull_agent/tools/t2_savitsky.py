"""
tools/t2_savitsky.py — simplified Savitsky-inspired planing hull physics advisor.

Provides fast, deterministic resistance and trim estimates as a physics-informed
prior for the LLM agent and the Bayesian Optimisation surrogate before any
ORCA3D oracle evaluations have been made.

This is NOT a full nonlinear iterative Savitsky solver.  It uses a simplified,
physically consistent formulation that can be explained in a paper methods section.
Do not treat outputs as substitutes for ORCA3D resistance evaluations.

Dependencies: numpy only.
No LLM calls; no ollama; fully deterministic.

Output field naming convention (consistent across all tools)
────────────────────────────────────────────────────────────
R_total  →  resistance_N
Aw       →  wetted_area_m2
"""

from __future__ import annotations

import math

import numpy as np

_TOOL_NAME = "t2_savitsky"

# Physical constants
_G: float = 9.81          # gravitational acceleration, m/s²
_NU: float = 1.19e-6      # kinematic viscosity of seawater, m²/s


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def estimate(
    *,
    deadrise_deg: float,
    speed_kn: float,
    displacement_kg: float,
    beam_m: float,
    rho_kg_m3: float = 1025.0,
) -> dict:
    """
    Estimate resistance and running trim for a planing hull.

    Uses a simplified Savitsky-inspired formulation:
      - ITTC-57 friction line for skin-friction resistance.
      - Pressure resistance via weight × tan(trim).
      - Running trim estimated from deadrise and beam Froude number.

    Parameters
    ----------
    deadrise_deg : float
        Deadrise angle of the hull in degrees (typically 0–30°).
    speed_kn : float
        Vessel speed in knots. Must be positive.
    displacement_kg : float
        Vessel displacement in kilograms. Must be positive.
    beam_m : float
        Hull beam in metres. Must be positive.
    rho_kg_m3 : float
        Water density in kg/m³. Default 1025.0 (seawater).

    Returns
    -------
    dict
        ``status: "ok"`` with resistance and geometry estimates when inputs are
        valid; ``status: "error"`` with a message for critical input failures.
        A ``warnings`` list is included in all responses.
    """
    warnings: list[str] = []

    # ------------------------------------------------------------------
    # Guard: collect non-critical warnings first, then check criticals
    # ------------------------------------------------------------------
    if deadrise_deg < 0:
        warnings.append("Negative deadrise is not physical")
    if deadrise_deg > 30:
        warnings.append("Deadrise above 30 deg is outside typical planing range")
    if displacement_kg <= 0:
        warnings.append("Displacement must be positive")
    if beam_m <= 0:
        warnings.append("Beam must be positive")

    # Critical errors — return immediately
    if displacement_kg <= 0:
        return {
            "status": "error",
            "tool_name": _TOOL_NAME,
            "message": "displacement_kg must be positive.",
            "warnings": warnings,
        }
    if beam_m <= 0:
        return {
            "status": "error",
            "tool_name": _TOOL_NAME,
            "message": "beam_m must be positive.",
            "warnings": warnings,
        }
    if speed_kn <= 0:
        return {
            "status": "error",
            "tool_name": _TOOL_NAME,
            "message": "speed_kn must be positive.",
            "warnings": warnings,
        }

    # ------------------------------------------------------------------
    # Step 1 — Basic parameters
    # ------------------------------------------------------------------
    V_ms: float = speed_kn * 0.5144                         # knots → m/s
    Cv: float = V_ms / math.sqrt(_G * beam_m)               # beam Froude number
    W: float = displacement_kg * _G                         # weight force, N

    if Cv < 1.0:
        warnings.append("Speed may be below planing regime (Cv < 1.0)")
    if Cv > 5.0:
        warnings.append("Speed is very high, estimates may be unreliable (Cv > 5.0)")

    # ------------------------------------------------------------------
    # Step 2 — Running trim estimate
    # ------------------------------------------------------------------
    tau_deg: float = max(1.0, 6.0 - 0.15 * deadrise_deg + 0.5 * Cv)
    tau_deg = float(np.clip(tau_deg, 1.0, 15.0))

    # ------------------------------------------------------------------
    # Step 3 — Wetted keel length
    # ------------------------------------------------------------------
    Lk: float = beam_m * (0.5 + 0.1 * Cv)
    Lk = max(Lk, beam_m * 0.3)

    # ------------------------------------------------------------------
    # Step 4 — Wetted area
    # ------------------------------------------------------------------
    deadrise_rad: float = math.radians(deadrise_deg)
    Aw: float = Lk * beam_m / math.cos(deadrise_rad)

    # ------------------------------------------------------------------
    # Step 5 — Friction resistance (ITTC-57)
    # ------------------------------------------------------------------
    Re: float = V_ms * Lk / _NU
    if Re < 1e5:
        Cf: float = 0.01
    else:
        Cf = 0.075 / (math.log10(Re) - 2.0) ** 2

    Rf: float = 0.5 * rho_kg_m3 * V_ms ** 2 * Cf * Aw

    # ------------------------------------------------------------------
    # Step 6 — Pressure resistance
    # ------------------------------------------------------------------
    tau_rad: float = math.radians(tau_deg)
    Rp: float = W * math.tan(tau_rad)

    # ------------------------------------------------------------------
    # Step 7 — Total resistance
    # ------------------------------------------------------------------
    R_total: float = Rf + Rp

    return {
        "status":              "ok",
        "tool_name":           _TOOL_NAME,
        "deadrise_deg":        float(deadrise_deg),
        "speed_kn":            float(speed_kn),
        "resistance_N":        float(R_total),
        "trim_deg":            float(tau_deg),
        "beam_froude_number":  float(Cv),
        "wetted_area_m2":      float(Aw),
        "warnings":            warnings,
    }
