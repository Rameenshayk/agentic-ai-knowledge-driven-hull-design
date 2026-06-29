"""
tools/t2_openplaning.py — Production T2 physics advisor using OpenPlaning.

Wraps the OpenPlaning PlaningBoat class (Savitsky-based iterative solver) to
provide a physics-informed resistance and trim estimate for a prismatic planing
hull.  This is the production replacement for the simplified Savitsky
approximation in t2_savitsky.py.

OpenPlaning uses the full Savitsky (1964) lift, moment, and force equilibrium
equations, iterating to find the equilibrium running trim for the given hull
geometry and loading condition.  It is substantially more accurate than the
closed-form approximation and correctly reproduces the deadrise–resistance trend
observed in ORCA3D evaluations.

References
----------
- Savitsky, D. (1964). Hydrodynamic Design of Planing Hulls. Marine Technology.
- OpenPlaning library: https://github.com/elcf/openplaning

Output field naming convention (consistent across all tools)
────────────────────────────────────────────────────────────
resistance_N  — total equilibrium resistance in Newtons
trim_deg      — equilibrium running trim angle in degrees

No LLM calls; no ollama; fully deterministic.
"""

from __future__ import annotations

_TOOL_NAME = "t2_openplaning"
_G: float   = 9.81          # m/s²
_KN_TO_MS   = 0.514444      # knots → m/s conversion factor


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def estimate_openplaning(
    *,
    deadrise_deg:           float,
    speed_kn:               float,
    displacement_kg:        float,
    beam_m:                 float,
    lcg_m:                  float,
    vcg_m:                  float,
    loa_m:                  float,
    rho_kg_m3:              float        = 997.56,
    mu_pa_s:                float        = 8.8871e-4,
    epsilon_deg:            float        = 0.0,
    vT_m:                   float | None = None,
    lT_m:                   float | None = None,
    wetted_lengths_type:    int          = 3,
    roughness_penalty_type: int          = 1,
) -> dict:
    """
    Estimate resistance and running trim using the OpenPlaning iterative solver.

    Parameters
    ----------
    deadrise_deg : float
        Hull deadrise angle in degrees (typically 0–30°).
    speed_kn : float
        Vessel speed in knots. Must be positive.
    displacement_kg : float
        Vessel displacement in kilograms. Must be positive.
    beam_m : float
        Hull beam (chine-to-chine) in metres. Must be positive.
    lcg_m : float
        Longitudinal centre of gravity measured from the stern in metres.
        Must be positive.
    vcg_m : float
        Vertical centre of gravity measured from the keel in metres.
        Must be positive.
    loa_m : float
        Overall vessel length in metres. Used for radius of gyration and
        OpenPlaning's seaway behaviour estimates. Must be positive.
    rho_kg_m3 : float
        Water density in kg/m³. Default 997.56 (near-fresh water, OMAE2026).
    mu_pa_s : float
        Dynamic viscosity of water in Pa·s. Default 8.8871e-4.
        Kinematic viscosity is derived as nu = mu / rho.
    epsilon_deg : float
        Thrust line angle relative to the keel in degrees (CCW positive).
        Default 0.0 (horizontal thrust).
    vT_m : float or None
        Vertical position of the thrust line above the keel in metres.
        Defaults to ``vcg_m`` when not supplied.
    lT_m : float or None
        Horizontal position of the thrust line from the stern in metres.
        Defaults to ``lcg_m`` when not supplied.
    wetted_lengths_type : int
        Wetted-length estimation method passed to OpenPlaning:
        1 = Faltinsen (2005), 2 = Savitsky '64, 3 = Savitsky '76. Default 3.
    roughness_penalty_type : int
        Hull roughness penalty model: 1 = Mosaad '86, 2 = Townsin '84.
        Default 1.

    Returns
    -------
    dict
        ``status: "ok"`` with a full set of equilibrium quantities, or
        ``status: "error"`` with a message when inputs are invalid or the
        OpenPlaning solver fails.

    Notes
    -----
    ``resistance_N`` is taken from ``boat.net_force[0]``, which is the total
    equilibrium resistance (= required thrust) in Newtons.  OpenPlaning does
    not expose a ``thrust_mag`` attribute; at steady equilibrium the required
    thrust equals the total resistance, so ``thrust_N`` is set to the same
    value.

    ``effective_power_kW`` is computed as ``resistance_N × V_ms / 1000``
    because OpenPlaning does not expose an ``effective_power`` attribute
    directly.
    """
    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------
    errors: list[str] = []
    if speed_kn <= 0:
        errors.append("speed_kn must be positive.")
    if displacement_kg <= 0:
        errors.append("displacement_kg must be positive.")
    if beam_m <= 0:
        errors.append("beam_m must be positive.")
    if lcg_m <= 0:
        errors.append("lcg_m must be positive.")
    if vcg_m <= 0:
        errors.append("vcg_m must be positive.")
    if loa_m <= 0:
        errors.append("loa_m must be positive.")

    if errors:
        return {
            "status":      "error",
            "tool_name":   _TOOL_NAME,
            "message":     "Invalid inputs: " + " ".join(errors),
            "deadrise_deg": float(deadrise_deg),
            "speed_kn":    float(speed_kn),
        }

    # ------------------------------------------------------------------
    # Unit conversions and derived quantities
    # ------------------------------------------------------------------
    speed_ms:  float = speed_kn   * _KN_TO_MS
    weight_N:  float = displacement_kg * _G
    nu_m2_s:   float = mu_pa_s   / rho_kg_m3
    r_g:       float = 0.25      * loa_m

    if vT_m is None:
        vT_m = vcg_m
    if lT_m is None:
        lT_m = lcg_m

    # ------------------------------------------------------------------
    # OpenPlaning evaluation
    # ------------------------------------------------------------------
    try:
        from openplaning import PlaningBoat

        boat = PlaningBoat(
            speed   = speed_ms,
            weight  = weight_N,
            beam    = beam_m,
            lcg     = lcg_m,
            vcg     = vcg_m,
            r_g     = r_g,
            beta    = float(deadrise_deg),
            epsilon = float(epsilon_deg),
            vT      = float(vT_m),
            lT      = float(lT_m),
            loa              = float(loa_m),
            rho              = float(rho_kg_m3),
            nu               = float(nu_m2_s),
            wetted_lengths_type    = int(wetted_lengths_type),
            roughness_penalty_type = int(roughness_penalty_type),
        )
        boat.get_steady_trim()

    except Exception as exc:
        return {
            "status":      "error",
            "tool_name":   _TOOL_NAME,
            "message":     str(exc),
            "deadrise_deg": float(deadrise_deg),
            "speed_kn":    float(speed_kn),
        }

    # ------------------------------------------------------------------
    # Extract results
    # ------------------------------------------------------------------
    resistance_N:          float = float(boat.net_force[0])
    trim_deg_val:          float = float(boat.tau)
    # OpenPlaning has no .thrust_mag or .effective_power attributes;
    # at steady equilibrium thrust = resistance and PE = R × V.
    thrust_N:              float = resistance_N
    effective_power_kW:    float = resistance_N * speed_ms / 1000.0

    return {
        "status":               "ok",
        "tool_name":            _TOOL_NAME,
        "resistance_N":         resistance_N,
        "trim_deg":             trim_deg_val,
        "speed_kn":             float(speed_kn),
        "deadrise_deg":         float(deadrise_deg),
        "lcg_m":                float(lcg_m),
        "vcg_m":                float(vcg_m),
        "loa_m":                float(loa_m),
        "beam_m":               float(beam_m),
        "lambda_ratio":         float(boat.lambda_W),
        "L_K_m":                float(boat.L_K),
        "L_C_m":                float(boat.L_C),
        "LCP_m":                float(boat.lcp),
        "wetted_bottom_area_m2": float(boat.wetted_bottom_area),
        "thrust_N":             thrust_N,
        "effective_power_kW":   effective_power_kW,
        "warnings":             [],
    }
