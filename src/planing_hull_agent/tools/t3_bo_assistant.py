"""
tools/t3_bo_assistant.py — Bayesian Optimisation assistant for the planing hull agent.

Fits a Gaussian Process surrogate on completed ORCA3D resistance evaluations and
uses a UCB acquisition function to suggest the next deadrise angle to query.

Role
----
T3 *assists* the LLM agent — it does not make decisions.  The agent reads the
suggestion and GP predictions, then decides whether to follow the recommendation
or override it based on its own reasoning.

Acquisition function
--------------------
UCB minimisation:  score = μ(x) - κ·σ(x)

Lower score → more promising candidate (lower predicted resistance OR higher
uncertainty at a given resistance level, controlled by κ).

Evaluation phases
-----------------
Phase 1 — Space-filling (n_train < _GP_MIN_POINTS):
    T3 enforces an interior design before the GP activates.  Design points
    are the first interior (second-smallest), last interior (second-largest),
    and midpoint candidates of the full candidate list, suggested in that
    priority order.  Hard boundaries (min and max) are excluded so the warm-
    start sequence does not accidentally coincide with known extremes.

Phase 2 — GP-UCB (n_train ≥ _GP_MIN_POINTS):
    A Gaussian Process is fitted on speed-matched oracle observations.  The
    UCB acquisition score drives candidate selection.

Fallback:
    When space-filling points are exhausted but n_train < _GP_MIN_POINTS (e.g.
    speed-filter mismatch), T3 falls back to a physics prior (if available)
    or the middle candidate.

Kernel design for deterministic oracle
---------------------------------------
ORCA3D is deterministic — the same angle always yields the same resistance.
The WhiteKernel noise level is therefore bounded near zero so the GP explains
variation as function curvature rather than observation noise.  The Matern
length-scale is bounded to prevent pathological fits at the extremes.

No T1 qualitative prior is injected.  T3 is a neutral BO baseline.

Dependencies: numpy, scikit-learn only.
No LLM calls; fully deterministic given random_state=0.

Output field naming convention (consistent across all tools)
────────────────────────────────────────────────────────────
GP prediction  →  predicted_resistance_N
GP std         →  uncertainty_N
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from planing_hull_agent.state import SharedState

_TOOL_NAME     = "t3_bo_assistant"
_SPEED_TOL_KN: float = 0.5   # training-data speed-matching window
_GP_MIN_POINTS: int  = 3     # minimum speed-matched observations before GP runs

_NULL_PRED = {
    "predicted_resistance_N": None,
    "uncertainty_N":          None,
    "acquisition_score":      None,
}


# ---------------------------------------------------------------------------
# GP kernel — deterministic-oracle configuration
# ---------------------------------------------------------------------------

def _make_kernel():
    """
    Matern-2.5 signal kernel with bounded length scale and near-zero noise.

    WhiteKernel noise is bounded to [1e-10, 1e-4] so the GP explains
    resistance variation as function shape, not observation noise.
    Length-scale bounds [0.5, 50.0] prevent pathological extrapolation
    outside the typical deadrise range of 0°–20°.
    """
    return (
        ConstantKernel(1.0, constant_value_bounds=(1e-3, 1e4))
        * Matern(nu=2.5, length_scale=1.0, length_scale_bounds=(0.5, 50.0))
        + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-10, 1e-4))
    )


# ---------------------------------------------------------------------------
# Space-filling design
# ---------------------------------------------------------------------------

def _space_filling_design(all_candidates: list[float]) -> list[float]:
    """
    Return up to three interior design points from the full candidate list,
    in [first_interior, last_interior, mid] priority order.

    Hard boundaries (the minimum and maximum candidates) are avoided.
    For lists with fewer than 3 candidates, all candidates are returned
    in sorted order (no interior points exist to select).

    Points that collapse to the same index are deduplicated while preserving
    the first → last → mid priority order.

    The design is computed from the **full** candidate list (including already-
    evaluated angles) so that covered positions are recognised even when their
    angle is no longer unevaluated.

    Parameters
    ----------
    all_candidates : list[float]
        All candidate deadrise angles (evaluated and unevaluated), unsorted.

    Returns
    -------
    list[float]
        Up to three distinct design points.

    Examples
    --------
    >>> _space_filling_design([0, 2, 4, 6, 8, 10, 12, 14, 16, 18])
    [2.0, 16.0, 10.0]
    >>> _space_filling_design([4.0, 8.0, 12.0])
    [8.0]
    """
    n = len(all_candidates)
    if n == 0:
        return []

    sc = sorted(all_candidates)

    if n < 3:
        return [float(c) for c in sc]

    idx_first = 1       # first interior: skip hard lower boundary
    idx_last  = n - 2   # last interior: skip hard upper boundary
    idx_mid   = n // 2  # midpoint of full sorted list

    seen: set[float] = set()
    result: list[float] = []
    for idx in (idx_first, idx_last, idx_mid):
        c = float(sc[idx])
        if c not in seen:
            seen.add(c)
            result.append(c)
    return result


def _random_space_filling_design(
    all_candidates: list[float],
    random_state: int,
    n: int = _GP_MIN_POINTS,
) -> list[float]:
    """
    Sample *n* unique interior design points using a seeded RNG.

    Interior means all candidates except the minimum and maximum (hard
    boundaries).  If fewer than *n* interior points exist, all interior
    points are returned.  If only 1–2 candidates exist there are no interior
    points; all candidates are returned in that case.

    The returned order is the evaluation priority (first element = next
    suggested point).

    Parameters
    ----------
    all_candidates : list[float]
        All candidate angles (evaluated + unevaluated), unsorted.
    random_state : int
        Seed for ``numpy.random.default_rng``; ensures reproducibility.
    n : int
        Number of design points to sample.  Defaults to ``_GP_MIN_POINTS``.
    """
    sc = sorted(all_candidates)
    interior = sc[1:-1] if len(sc) >= 3 else sc
    if not interior:
        return []
    rng  = np.random.default_rng(random_state)
    k    = min(n, len(interior))
    idxs = rng.choice(len(interior), size=k, replace=False)
    return [float(interior[i]) for i in idxs]


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _call_prior(
    prior_mean_fn: Callable,
    deadrise_deg: float,
    speed_kn: float,
) -> float | None:
    """
    Call prior_mean_fn safely and extract a float resistance estimate.

    Accepts return values that are either:
      - a plain float / int
      - a dict containing key "resistance_N"

    Returns None if the call raises, returns an error status, or does not
    contain a valid numeric resistance.
    """
    try:
        result = prior_mean_fn(deadrise_deg=deadrise_deg, speed_kn=speed_kn)
    except Exception:
        return None

    if isinstance(result, dict):
        if result.get("status") == "error":
            return None
        val = result.get("resistance_N")
        if val is None or not isinstance(val, (int, float)):
            return None
        return float(val)

    if isinstance(result, (int, float)) and not isinstance(result, bool):
        return float(result)

    return None


def _prior_predictions(
    unevaluated: list[float],
    speed_kn:    float,
    kappa:       float,
    prior_mean_fn: Callable | None,
) -> list[dict]:
    """Build per-angle predictions from prior_mean_fn (or null if unavailable)."""
    preds = []
    for angle in unevaluated:
        r_prior = (
            _call_prior(prior_mean_fn, angle, speed_kn)
            if prior_mean_fn is not None else None
        )
        if r_prior is not None:
            pred_r = float(r_prior)
            unc    = float(abs(pred_r) * 0.20)
            score  = float(pred_r - kappa * unc)
        else:
            pred_r = unc = score = None
        preds.append({
            "deadrise_deg":           float(angle),
            "predicted_resistance_N": pred_r,
            "uncertainty_N":          unc,
            "acquisition_score":      score,
        })
    return preds


def _sort_key(pred: dict):
    """Sort key: None acquisition_scores sort last."""
    score = pred["acquisition_score"]
    return (score is None, score if score is not None else 0.0)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def suggest(
    state: SharedState,
    *,
    speed_kn: float,
    kappa: float = 2.0,
    prior_mean_fn: Callable[..., float | dict] | None = None,
    random_state: int | None = None,
) -> dict:
    """
    Suggest the next deadrise angle to evaluate using Bayesian Optimisation.

    Parameters
    ----------
    state : SharedState
        The agent's shared blackboard.  Reads ``state.unevaluated_angles()``,
        ``state.candidate_angles``, and ``state.observations``.
    speed_kn : float
        Target speed in knots.  Only observations within ±0.5 kn are used
        as GP training data.
    kappa : float
        Exploration–exploitation trade-off parameter for UCB.
        Higher → more exploration; lower → more exploitation.
    prior_mean_fn : Callable | None
        Optional physics-informed prior (e.g. T2 Savitsky estimate).
        Used for predictions during the space-filling phase and the fallback.
        May return a float or a dict with key ``"resistance_N"``.
    random_state : int | None
        When set, replaces the fixed first/last/mid space-filling design with
        a seed-dependent random sample of interior candidates, and forwards
        the same seed to ``GaussianProcessRegressor`` for reproducible kernel
        hyperparameter optimisation.  ``None`` preserves the original
        deterministic behaviour (fixed warm-start, GP seed = 0).

    Returns
    -------
    dict
        ``status: "ok"`` with suggestion and predictions when unevaluated
        angles exist; ``status: "complete"`` when the search space is
        exhausted.
    """

    # ------------------------------------------------------------------
    # Step 1 — Identify unevaluated candidate angles
    # ------------------------------------------------------------------
    unevaluated: list[float] = state.unevaluated_angles()

    if not unevaluated:
        return {
            "status":            "complete",
            "tool_name":         _TOOL_NAME,
            "message":           "All candidate angles have been evaluated.",
            "predictions":       [],
            "gp_fitted":         False,
            "n_training_points": 0,
            "warnings":          [],
        }

    unevaluated_set = set(unevaluated)

    # ------------------------------------------------------------------
    # Step 2 — Space-filling design (from full candidate list)
    # ------------------------------------------------------------------
    all_candidates: list[float] = (
        list(state.candidate_angles)
        if getattr(state, "candidate_angles", None)
        else list(unevaluated)
    )
    sf_design = (
        _random_space_filling_design(all_candidates, random_state)
        if random_state is not None
        else _space_filling_design(all_candidates)
    )
    sf_remaining = [c for c in sf_design if c in unevaluated_set]

    # ------------------------------------------------------------------
    # Step 3 — Collect speed-matched training data
    # ------------------------------------------------------------------
    training_angles:      list[float] = []
    training_resistances: list[float] = []

    for obs in state.observations:
        if (
            abs(obs.speed_kn - speed_kn) <= _SPEED_TOL_KN
            and obs.resistance is not None
        ):
            training_angles.append(obs.deadrise_deg)
            training_resistances.append(obs.resistance)

    n_train: int = len(training_angles)

    # Phase gate: GP activates only when enough speed-matched data exists.
    in_gp_phase: bool = n_train >= _GP_MIN_POINTS

    # ------------------------------------------------------------------
    # Step 4 — Build per-angle predictions and select suggestion
    # ------------------------------------------------------------------
    gp_fitted:   bool       = False
    predictions: list[dict] = []

    if not in_gp_phase and sf_remaining:
        # ── Phase 1: Space-filling ────────────────────────────────────
        suggestion_angle = sf_remaining[0]
        n_done  = len(sf_design) - len(sf_remaining)
        if random_state is not None:
            reason = (
                f"space-filling design point {n_done + 1}/{len(sf_design)} "
                f"(random interior coverage, seed={random_state})"
            )
        else:
            reason = (
                f"space-filling design point {n_done + 1}/{len(sf_design)} "
                f"(first/last/mid interior coverage)"
            )
        predictions = _prior_predictions(unevaluated, speed_kn, kappa, prior_mean_fn)

    elif in_gp_phase:
        # ── Phase 2: GP-UCB ───────────────────────────────────────────
        X_train = np.array(training_angles).reshape(-1, 1)
        y_train = np.array(training_resistances)

        gp = GaussianProcessRegressor(
            kernel               = _make_kernel(),
            n_restarts_optimizer = 5,
            normalize_y          = True,
            random_state         = random_state if random_state is not None else 0,
        )
        try:
            gp.fit(X_train, y_train)
            gp_fitted = True
        except Exception:
            gp_fitted = False

        if gp_fitted:
            for angle in unevaluated:
                mu, sigma = gp.predict(np.array([[angle]]), return_std=True)
                pred_r = float(mu[0])
                unc    = float(sigma[0])
                score  = float(pred_r - kappa * unc)
                predictions.append({
                    "deadrise_deg":           float(angle),
                    "predicted_resistance_N": pred_r,
                    "uncertainty_N":          unc,
                    "acquisition_score":      score,
                })
        else:
            # GP fitting failed — null predictions, fallback to prior/midpoint
            predictions = _prior_predictions(unevaluated, speed_kn, kappa, prior_mean_fn)
            if all(p["predicted_resistance_N"] is None for p in predictions):
                for angle in unevaluated:
                    predictions.append({"deadrise_deg": float(angle), **_NULL_PRED})
                predictions = [{"deadrise_deg": float(a), **_NULL_PRED}
                               for a in unevaluated]

    else:
        # ── Fallback: n_train < _GP_MIN_POINTS, no SF points remain ──
        # Rare: happens when speed-filtered observations don't include the
        # space-filling angles (e.g. speed mismatch from a previous run).
        predictions = _prior_predictions(unevaluated, speed_kn, kappa, prior_mean_fn)

    # ------------------------------------------------------------------
    # Step 5 — Sort predictions (None acquisition scores last)
    # ------------------------------------------------------------------
    predictions.sort(key=_sort_key)

    # ------------------------------------------------------------------
    # Step 6 — Select suggestion for GP / fallback phases
    # ------------------------------------------------------------------
    if in_gp_phase or (not sf_remaining):
        has_scores = any(p["acquisition_score"] is not None for p in predictions)
        if has_scores:
            suggestion_angle = predictions[0]["deadrise_deg"]
            reason = (
                "lowest acquisition score (UCB minimisation)"
                if in_gp_phase and gp_fitted
                else "insufficient GP training data; using physics prior"
            )
        else:
            suggestion_angle = float(unevaluated[len(unevaluated) // 2])
            reason = "no acquisition scores available; defaulting to middle candidate"

    # ------------------------------------------------------------------
    # Step 7 — Validate suggestion is unevaluated
    # ------------------------------------------------------------------
    if suggestion_angle not in unevaluated_set:
        # Safety net — should never fire in normal operation
        suggestion_angle = float(unevaluated[0])
        reason = f"safety fallback: {reason}"

    # ------------------------------------------------------------------
    # Step 8 — Warnings (abnormal conditions only)
    # ------------------------------------------------------------------
    warnings: list[str] = []

    if in_gp_phase and not gp_fitted:
        warnings.append("GP fitting failed; predictions unavailable.")

    if speed_kn < 20.0:
        warnings.append(
            "Speed below typical planing range (< 20 kn). Estimates may be unreliable."
        )
    if kappa < 0.0:
        warnings.append(
            "Negative kappa penalises uncertainty and may suppress exploration."
        )
    if kappa > 5.0:
        warnings.append(
            "High kappa strongly favours exploration over exploitation."
        )

    # ------------------------------------------------------------------
    # Step 9 — Return
    # ------------------------------------------------------------------
    return {
        "status":    "ok",
        "tool_name": _TOOL_NAME,
        "suggestion": {
            "deadrise_deg": suggestion_angle,
            "reason":       reason,
        },
        "predictions":       predictions,
        "gp_fitted":         gp_fitted,
        "n_training_points": n_train,
        "warnings":          warnings,
    }
