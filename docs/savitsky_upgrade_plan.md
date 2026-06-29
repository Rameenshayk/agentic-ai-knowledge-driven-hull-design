# Savitsky Upgrade Plan

**Purpose.**  This document describes what a full Savitsky (1964) implementation
requires, what the OMAE2026 benchmark paper provides, where assumptions are still
needed, and how a replacement for the current simplified T2 model should be
structured.

---

## 1. Equations required for a full Savitsky implementation

The Savitsky (1964) method is a system of empirical regression equations derived
from systematic towing-tank tests of prismatic planing hulls.  It finds the
equilibrium running trim and mean wetted length simultaneously, then computes
resistance from the converged geometry.

### 1.1 Beam Froude number

The beam Froude number `Cv` is the non-dimensional speed that appears in every
lift and pressure equation:

```
Cv = V / √(g · b)
```

where `V` is speed in m/s, `g` is gravitational acceleration, and `b` is the
hull beam in metres.  All subsequent lift and geometry equations are functions of
`Cv` and of the mean wetted length-to-beam ratio `λ`.

### 1.2 Flat-plate lift coefficient

Savitsky fits a flat-plate lift coefficient `CL₀` as a function of trim angle
`τ` (degrees) and `λ`:

```
CL₀ = τ^1.1 · ( 0.012 · √λ  +  0.0055 · λ^2.5 / Cv² )
```

This equation embodies the central physics of planing: lift grows with trim,
with wetted length, and with the square of speed (through `Cv`).

### 1.3 Deadrise correction to lift

A prismatic V-section hull with deadrise angle `β` (degrees) generates less lift
than a flat plate of the same projected area.  Savitsky's correction is:

```
CL_β = CL₀  −  0.0065 · β · CL₀^0.6
```

`CL_β` is the actual lift coefficient for the deadrise hull.

### 1.4 Force equilibrium

At planing equilibrium the hydrodynamic lift equals the vessel weight `W` (for
a horizontal thrust line and small angles):

```
W = ½ · ρ · V² · b² · CL_β
```

Because `W`, `ρ`, `V`, and `b` are all known inputs, this equation gives a
*target* value for `CL_β` before the trim or wetted length are known.  The
solver must find the (τ, λ) pair that satisfies this target.

### 1.5 Wetted length geometry

For a prismatic hull with constant deadrise `β` and running trim `τ`, the
wetted keel length `Lk` and wetted chine length `Lc` are related by:

```
Lk − Lc = b · tan(β) / tan(τ)
```

The mean wetted length-to-beam ratio is:

```
λ = (Lk + Lc) / (2 · b)
```

Combining:

```
Lk = b · ( λ  +  tan(β) / (2 · tan(τ)) )
Lc = b · ( λ  −  tan(β) / (2 · tan(τ)) )
```

`Lc` must be non-negative; a negative value signals that the chine is entirely
clear of the water, which violates the prismatic model.

### 1.6 Wetted bottom area

The projected planform area of a V-section hull is `b · λ · b`.  To obtain the
actual wetted area, this is divided by `cos(β)` to account for the inclined
deadrise panels:

```
Aw = b² · λ / cos(β)
```

### 1.7 Centre of dynamic pressure

The longitudinal distance of the centre of dynamic pressure from the transom,
`lp`, is given by Savitsky's regression:

```
lp = b · λ · [ 0.75  −  1 / ( 5.21 · Cv² / λ²  +  2.39 ) ]
```

This is the key quantity for the moment equation: it is where the net
hydrodynamic normal force acts on the hull bottom.

### 1.8 Moment equilibrium

For equilibrium, the sum of moments about the centre of gravity must be zero.
The dominant terms are:

- **Hydrodynamic lift** acting at `lp` from the transom.
- **Weight** acting at LCG from the transom (call it `a`).
- **Thrust** — if the propeller shaft is inclined by angle `ε` and is at height
  `h_T` above the baseline, thrust produces both a forward force and a moment
  about the CG.
- **Drag** — acts horizontally at the waterline level; its moment arm relative
  to VCG introduces a trim-increasing contribution.

For the simplified case of a horizontal thrust line and small angles, the
moment balance reduces to requiring:

```
lp ≈ a  (LCG from transom)
```

In the general case the equilibrium condition is a transcendental equation in
`τ` involving LCG, VCG, drag, lift, and the thrust geometry.

### 1.9 Resistance components

Once the equilibrium (τ, λ) pair is found, total resistance has two components:

**Friction resistance** uses the ITTC-57 friction line applied over the actual
wetted area.  The Reynolds number is based on the wetted keel length `Lk` (the
longer of the two edges, and the relevant scale for the boundary layer):

```
Re = V · Lk / ν
Cf = 0.075 / (log₁₀(Re) − 2)²
Rf = ½ · ρ · V² · Aw · Cf
```

**Pressure (induced) resistance** is the component of the hydrodynamic normal
force resolved in the direction of motion:

```
Rp = W · tan(τ)          (for small trim angles and horizontal thrust)
```

**Total resistance:**

```
R_total = Rf + Rp
```

Appendage drag (rudder, shafting, brackets) is not part of the Savitsky method
and must be added separately if needed.

### 1.10 The iterative solver structure

The equations in Sections 1.1–1.8 form a coupled nonlinear system with two
unknowns, `τ` and `λ`.  The standard solution strategy is:

1. Set the target lift coefficient `CL_β^* = W / (½ · ρ · V² · b²)`.
2. Scan or bisect over trim `τ` in a physically plausible range (typically 1°–15°).
3. For each candidate `τ`, invert the deadrise-correction equation to recover `CL₀`
   from `CL_β^*` and `β`.  This requires a one-dimensional numerical root-find
   because the correction is nonlinear in `CL₀`.
4. With `CL₀` and `τ` known, solve the flat-plate lift equation for `λ`.
   Again, a one-dimensional numerical root-find (λ appears to the 0.5 and 2.5
   powers; Newton's method or bisection converges in fewer than 20 iterations).
5. Check that `Lc ≥ 0`; if not, `τ` is too small for this geometry.
6. Compute `lp` from Section 1.7.
7. Evaluate the moment residual `lp − a` (adjusted for thrust and VCG if
   applicable).  The converged `τ` is the one that drives this residual to zero.
8. From the converged pair, compute `Lk`, `Aw`, `Rf`, `Rp`, `R_total`.

The outer loop on `τ` typically converges in fewer than 50 evaluations.

---

## 2. Which equations are present in the current T2 model

The current `t2_savitsky.py` (the simplified approximation) implements:

| Equation | Present? | Notes |
|---|---|---|
| Beam Froude number `Cv` | Yes | Correctly computed |
| Flat-plate lift coefficient `CL₀` | **No** | Absent entirely |
| Deadrise correction `CL_β` | **No** | Absent entirely |
| Force equilibrium `W = ½ρV²b²CL_β` | **No** | Not used to determine trim |
| Wetted keel/chine geometry | Partial | `Lk = b·(0.5 + 0.1·Cv)` — empirical, not from equilibrium |
| Wetted area | Partial | `Aw = Lk·b/cos(β)` — geometry correct but `Lk` is wrong |
| Centre of pressure `lp` | **No** | Absent entirely |
| Moment equilibrium | **No** | No LCG input; not attempted |
| ITTC-57 friction line | Yes | Correctly computed on approximate `Lk` |
| Pressure resistance `Rp = W·tan(τ)` | Yes | Applied to empirical trim |

**Trim estimation** is the most critical difference.  The current model uses:

```
τ_deg = 6.0 − 0.15 · β + 0.5 · Cv
```

This polynomial is not derived from any source in the docstring or comments.  It
has the right *direction* (trim falls with deadrise, rises with Cv) but the
absolute values are not calibrated to any hull geometry or weight condition.
Because `Rp = W·tan(τ)` is the dominant resistance term, an incorrect trim
directly propagates into a large resistance error.

---

## 3. Inputs required for a full implementation

### 3.1 Required inputs

| Input | Symbol | Unit | Role |
|---|---|---|---|
| Deadrise angle | β | degrees | Lift correction; wetted geometry |
| Speed | V | knots → m/s | Froude number; Reynolds number; lift |
| Displacement | W = m·g | kg → N | Force balance target |
| Beam (chine to chine) | b | m | Froude number; lift scale; geometry |
| Water density | ρ | kg/m³ | Lift and friction |
| LCG from transom | a | m | Moment equilibrium; determines trim |

**LCG is the most important addition.**  Without it the moment equation cannot be
formed, so the solver has no way to determine which trim angle is physically
correct.  The current model omits LCG entirely.

### 3.2 Optional inputs (improve accuracy; sensible defaults exist)

| Input | Symbol | Unit | Default assumption | Effect |
|---|---|---|---|---|
| VCG above baseline | f | m | `~0.15 · b` heuristic | Drag moment arm; minor effect |
| Thrust angle | ε | degrees | 0° (horizontal) | Modifies force and moment balance |
| Kinematic viscosity | ν | m²/s | 1.19 × 10⁻⁶ (seawater) | Reynolds number for friction |
| Hull form factor | (1+k) | — | 1.0 | Augments friction for 3-D effects |

---

## 4. Inputs available from the OMAE2026 paper

The OMAE2026 benchmark paper provides the following for the flat-hull validation
case:

| Quantity | Value | Notes |
|---|---|---|
| Beam (`b`) | 3.4 m | Chine-to-chine; primary scaling dimension |
| Displacement (`m`) | 7 000 kg | Gives `W = 68 670 N` |
| Water density (`ρ`) | 997.56 kg/m³ | Near-fresh water; close to fresh-water standard |
| Speed | 30 kn | Single operating point for validation |
| Reference Savitsky resistance | 9 889 N | From paper's Savitsky calculation |
| Reference CFD resistance | 9 594 N | RANS simulation result |
| Deadrise | 0° | Flat hull (primary benchmark case) |

The paper's own Savitsky result (9 889 N) implies that the paper authors ran the
full iterative Savitsky method with their hull geometry — including a specific
LCG value — to obtain that number.  If the paper reports the LCG position (which
most OMAE performance papers do in the hull particulars table), it is the most
important number to extract for reproducing their result.

**Quantities the paper likely reports but that are not yet in the benchmark
constants in the codebase:**

- Hull length (load waterline length or projected planing length)
- LCG from transom (or as a fraction of hull length)
- VCG above baseline
- Trim angle observed in CFD or model tests (for validation of the converged τ)

These should be extracted from the paper before implementation begins.

---

## 5. Assumptions that would still be needed

Even with the OMAE2026 paper's full hull particulars, the following assumptions
would remain:

### 5.1 Prismatic hull form

Savitsky (1964) was developed for *prismatic* planing hulls — hulls with
constant deadrise from bow to transom and constant beam along the waterline.
Real hulls (including most that ORCA3D evaluates) taper in beam toward the bow
and may have variable deadrise.  Savitsky's equations treat the entire wetted
bottom as if it had the transom section's deadrise and beam.  This is the
method's primary geometric limitation.

### 5.2 Steady-state planing regime

The method assumes the hull is fully in the planing regime (`Cv ≥ 1.0`).  At
the OMAE benchmark speed of 30 kn and beam of 3.4 m, `Cv ≈ 2.67`, so this
condition is satisfied.  For lower speeds, transition or semi-displacement
effects would require a different formulation.

### 5.3 No appendage contribution

Propeller, rudder, shafting, and bracket drag are not included.  For a clean
bare-hull comparison with CFD (which the OMAE paper likely performs) this is
consistent and appropriate.

### 5.4 Horizontal thrust line

Unless the paper specifies a shaft inclination, a horizontal thrust line
(`ε = 0°`) is assumed.  For a shaft inclination of 10° (typical for a planing
craft), the thrust component perpendicular to the shaft adds a measurable
trim-reducing moment.  The error introduced by ignoring this is typically
0.2°–0.5° of trim, which corresponds to roughly 2–5% of `Rp`.

### 5.5 VCG heuristic if not reported

If the paper does not report VCG, it is standard to use `f ≈ 0.15 · b` as a
representative value for a light planing hull.  This introduces an uncertainty
in the drag-moment arm but has a smaller effect than LCG uncertainty.

### 5.6 Neglect of hydrostatic buoyancy

At `Cv > 2`, the hydrostatic buoyancy component of lift (approximately
`ρ · g · ∇` where `∇` is the submerged displaced volume) is small relative to
the hydrodynamic lift and is conventionally neglected.  For lighter craft or
lower speeds, including a hydrostatic correction would improve accuracy.

### 5.7 ITTC-57 friction correlation without form factor

The current model and the proposed upgrade both use the ITTC-57 friction line
without a hull form factor `(1+k)`.  For planing hulls at high speed, the form
factor is typically close to 1.0 and its omission is standard practice in
Savitsky applications.

---

## 6. Proposed implementation plan

### 6.1 Scope

The upgrade replaces the empirical polynomial trim estimate with a proper
iterative Savitsky solver while maintaining backward compatibility: the existing
function signature and output dictionary contract remain unchanged.  Three new
optional parameters are added with defaults that approximate the current
behaviour when LCG is unknown.

### 6.2 New required parameters and defaults

One parameter — LCG — is the minimum addition needed to enable moment
equilibrium.  Because it is not always available, it should accept either an
explicit metre value or a fractional default:

- `lcg_frac` — LCG expressed as a fraction of the *a priori* estimated wetted
  keel length, measured from the transom.  A default of 0.65 reflects typical
  light planing hull practice.  This fraction is converted to metres internally
  once `Lk` is estimated from the first pass of the solver.

Two additional optional parameters improve accuracy if the paper or design brief
provides them:

- `vcg_m` — VCG above the baseline in metres.  If not supplied, defaults to
  `0.15 · b`.
- `thrust_deg` — shaft inclination angle in degrees.  Defaults to 0.0.

### 6.3 Implementation phases

**Phase 1 — Core equations (no iteration)**

Implement each of the Savitsky equations as isolated, well-named, pure functions:
- `_flat_plate_lift_coeff(tau_deg, lambda_, cv)` → `CL₀`
- `_deadrise_correction(CL0, beta_deg)` → `CL_β`
- `_centre_of_pressure(lambda_, cv, beam_m)` → `lp` in metres
- `_wetted_geometry(tau_deg, lambda_, beta_deg, beam_m)` → `(Lk, Lc, Aw)`
- `_moment_residual(tau_deg, lambda_, lcg_m, vcg_m, thrust_deg, ...)` → residual in metres

Each function is independently testable and maps one-to-one to the equations in
Savitsky (1964).

**Phase 2 — Force-balance solver**

For a given trim angle `τ`, derive `λ` from the force-balance condition
`CL_β = W / (½·ρ·V²·b²)`:

1. Compute `CL_β^*` from the known inputs (a constant for a given problem).
2. Invert the deadrise correction: given `CL_β^*` and `β`, solve for `CL₀` via
   one-dimensional Newton iteration on `CL₀ − 0.0065·β·CL₀^0.6 − CL_β^* = 0`.
3. Invert the flat-plate lift equation: given `CL₀` and `τ`, solve for `λ` via
   one-dimensional bisection on the nonlinear `λ` equation.

This phase produces a function `lambda_from_force_balance(tau_deg, ...)`.

**Phase 3 — Moment-balance solver (outer loop)**

Iterate over `τ` to find the value that also satisfies moment equilibrium:

1. Bisect on `τ` over the range [1°, 15°].
2. For each candidate `τ`, call `lambda_from_force_balance` to get `λ`.
3. Compute `lp` and the moment residual.
4. Converge to `τ^*` such that `|moment residual| < ε` (e.g. `ε = 0.001 m`).

Typical convergence: 20–40 outer bisection steps.

**Phase 4 — Resistance and output**

From the converged `(τ^*, λ^*)`:

1. Compute `Lk`, `Lc`, `Aw` from `_wetted_geometry`.
2. Compute Reynolds number on `Lk`, apply ITTC-57 to get `Cf`, then `Rf`.
3. Compute `Rp = W · tan(τ^*)`.
4. Assemble the output dictionary with all existing keys plus new diagnostic keys:
   `lambda_`, `lp_m`, `Lk_m`, `Lc_m`.

**Phase 5 — Fallback behaviour**

If the iterative solver fails to converge (e.g. the force balance has no
solution in the [1°, 15°] range, which can happen at very low speeds or extreme
deadrise values), the implementation should:

1. Return `status = "warning"` (not `"error"`) with the best available estimate.
2. Include a warning string explaining why convergence failed.
3. Fall back to the existing empirical trim as a last resort so downstream
   consumers always receive a numeric resistance value.

### 6.4 Validation against OMAE2026 benchmark

After implementation:

1. Run the solver at the OMAE benchmark point (β = 0°, V = 30 kn, m = 7 000 kg,
   b = 3.4 m, ρ = 997.56 kg/m³) with the LCG value extracted from the paper.
2. Compare `resistance_N` against the paper's Savitsky value of 9 889 N.
   Target: agreement within ±3% (i.e. ±300 N) once LCG is correctly specified.
3. Compare `trim_deg` against the paper's reported trim (or CFD trim if
   available).  This is a stronger test of the moment solver than resistance
   alone.
4. Run the sweep over β = 0°, 4°, 8°, 12°, 16°, 18° and verify that the
   resistance trend is monotonically decreasing, which is physically expected
   for a prismatic hull at constant speed and displacement.

### 6.5 File and interface plan

| File | Action |
|---|---|
| `src/planing_hull_agent/tools/t2_savitsky.py` | Leave unchanged (existing simplified model) |
| `src/planing_hull_agent/tools/t2_savitsky_full.py` | New file: full iterative Savitsky solver |
| `tests/test_t2_savitsky_full.py` | New file: unit tests for each sub-function and the full solver |
| `scripts/validate_savitsky.py` | Extend to call both `t2_savitsky.estimate` and `t2_savitsky_full.estimate`, showing side-by-side comparison |

The existing `t2_savitsky.py` is retained so that:
- All 659 existing tests continue to pass without modification.
- The agent can continue to use the simplified model as a fast warm-start prior
  while the full model is being validated.
- The registry can be configured to use either model, enabling A/B comparison of
  the physics prior's influence on BO convergence.

### 6.6 Expected improvement over current T2

| Metric | Current simplified T2 | Expected after upgrade |
|---|---|---|
| 0° case vs ref Savitsky (9 889 N) | +15.5% | ≤ ±3% with correct LCG |
| Trim at 0° | 7.34° (empirical) | Iterated from moment balance |
| Inputs | 5 (no LCG) | 5 + lcg_frac optional |
| Convergence | Closed-form (1 step) | ~30–40 iterations |
| Runtime | < 0.1 ms | < 5 ms (still suitable as BO prior) |

The 5 ms upper bound is four orders of magnitude faster than a single ORCA3D
evaluation, so the full solver is entirely appropriate as an agent prior even
inside a tight optimisation loop.

---

## References

Savitsky, D. (1964). "Hydrodynamic Design of Planing Hulls."
*Marine Technology*, Vol. 1, No. 1, pp. 71–95.
Society of Naval Architects and Marine Engineers.

The Savitsky equations used in this document are taken directly from that paper
and are consistent with the implementations described in:

- Blount, D. L., & Fox, D. L. (1976). "Small Craft Power Prediction."
  *Marine Technology*, 13(1), 14–45.
- Savitsky, D., & Brown, P. W. (1976). "Procedures for Hydrodynamic Evaluation
  of Planing Hulls in Smooth and Rough Water."  *Marine Technology*, 13(4),
  381–400.
