"""
agent/real_llm_policy.py — LLM-guided policy using the NTNU IDUN / Mistral API.

Uses the same internal signal-gathering pipeline as WeightedToolPolicy
(T1 case retrieval, T2 physics estimate, T3 Bayesian Optimisation) and
presents a candidate scoring table to the LLM.  The LLM selects one
candidate deadrise angle and returns JSON.

Any failure (missing env var, HTTP error, invalid JSON, angle not in
candidate list) falls back transparently to WeightedToolPolicy so the
optimisation loop is never blocked by an API problem.

Configuration — environment variables only (never hard-code):
    IDUN_BASE_URL   Base URL of the OpenAI-compatible endpoint
                    e.g. https://idun.hpc.ntnu.no/openai/v1
    IDUN_MODEL      Model identifier, e.g. mistral-7b-instruct
    IDUN_API_KEY    Bearer token / API key

Usage:
    export IDUN_BASE_URL=...
    export IDUN_MODEL=...
    export IDUN_API_KEY=...
    python scripts/run_agent.py --policy real-llm ...

External PolicyDecision tool names are exclusively:
    "t4_orca3d_oracle"  — evaluate a candidate angle
    "t5_reflection"     — reflect after each evaluation
    ""                  — terminate

T1, T2, and T3 are internal advisors; they are never surfaced as outer
decisions.

No LLM calls; no ollama; no hard-coded credentials.
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import TYPE_CHECKING

try:
    import requests
    _REQUESTS_AVAILABLE = True
except ImportError:
    requests = None        # type: ignore[assignment]
    _REQUESTS_AVAILABLE = False

from planing_hull_agent.state import SharedState
from planing_hull_agent.agent.policy import PolicyDecision
from planing_hull_agent.agent.weighted_policy import WeightedToolPolicy
from planing_hull_agent.agent.weighted_scoring import (
    ScoringWeights,
    normalise_values,
    rank_candidates,
)
from planing_hull_agent.memory.campaign_prior import CampaignPrior
from planing_hull_agent.memory.episodic_memory import EpisodicMemory

if TYPE_CHECKING:  # pragma: no cover
    from planing_hull_agent.agent.registry import ToolRegistry


# ---------------------------------------------------------------------------
# System prompt — injected into every API request
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT: str = """\
You are an expert naval architect optimising the deadrise angle of a prismatic \
planing hull to minimise hydrodynamic resistance at a target speed.

You receive advisory signals from three internal tools:
  T1 — historical case retrieval (qualitative trend only; no resistance values for same-hull campaigns)
  T2 — physics model (Savitsky / OpenPlaning): low-fidelity resistance estimates
  T3 — Bayesian Optimisation (BO): UCB-optimal candidate suggestion

CRITICAL GUIDELINES — read carefully before responding:

1. BOUNDARY DEFINITION — "boundary" means ONLY the minimum and maximum angles \
in the full candidate list.  Every other angle is an interior candidate.  \
Do NOT call 4.0°, 6.0°, 8.0°, or any mid-range angle a "boundary" or \
"boundary-adjacent" candidate unless it is literally the minimum or maximum \
of the full design space.  The user prompt shows the exact categories.

2. SCEPTICISM IS CATEGORY-DEPENDENT — apply the right level to each case:
   a. Hard boundary (exact min or max of design space):Boundary candidates should be
   treated cautiously, but if T3 recommends a boundary because uncertainty is high,
   evaluating it may be useful for exploration. Do not reject T3 solely because
   the candidate is near a boundary. 
   b. Near-boundary interior (the candidates adjacent to the extremes in the \
sorted list): mild scepticism is appropriate; one strong signal is sufficient.
   c. Interior (all remaining candidates): a single advisor signal is a valid \
reason to select.  If T2 and T3 both favour the same interior candidate, \
treat their agreement as meaningful positive evidence — do NOT dismiss it \
automatically as boundary-chasing.

3. T2 RELIABILITY IS ALSO CATEGORY-DEPENDENT — T2 (Savitsky physics model) \
is least reliable at hard boundary angles where planing assumptions break down.  \
For interior candidates, T2 is a reasonable low-fidelity guide.  Do not use \
"T2 might be wrong" as a blanket reason to reject an interior T2 recommendation.

4. ORACLE EVALUATIONS ARE THE STRONGEST EVIDENCE.  When T4 results exist, \
start your reasoning from what they show.  Only override oracle evidence if \
you can articulate a specific physical reason.  During cold start (no oracle \
results yet), T2 and T3 are your best available guides.

5. PROXIMITY MEANS POSITION IN THE SORTED DISCRETE LIST.  The nearest \
unevaluated neighbour of a candidate X° is the adjacent entry in the sorted \
candidate list, not whichever angle has the closest arithmetic value.  Do not \
claim a candidate is "near" another unless they are truly adjacent or one step \
apart in the sorted list.  The user prompt shows nearest neighbours explicitly.

6. EXPLORATION REQUIRES AN EXPLICIT JUSTIFICATION.  If you select a candidate \
that is not near the current best (i.e. you are exploring), say so in your \
reason.  Do NOT fabricate proximity or exploitation arguments to justify an \
exploratory choice.

7. Balance exploration (trying untested regions) with exploitation (refining \
near the current observed best).

8. YOUR REASON FIELD IS AN AUDIT TRAIL — it must address all three advisory \
signals in order before stating the decision:
   T1  — what T1 provides (campaign prior, historical trend, or "no information — cold start")
   T2  — what T2 estimates (best interior candidate and resistance, or "unavailable")
   T3  — what T3 recommends and whether it is interior, near-boundary, or boundary
   Hydro — hydrodynamic acceptability of the current resistance-best (trim/heave vs. population \
thresholds), or "no data yet" if fewer than two oracle evaluations exist
   Decision — which angle you chose and how many of the four signals support it

   If T1 is weak or absent, say so explicitly: \
"T1: weak non-monotonic prior only" or "T1: no information — cold start".  \
Never write a reason that silently omits one of the four signals.

Respond ONLY with valid JSON — no markdown, no text outside the JSON object:
{"deadrise_deg": <float from the allowed list>, "reason": "<T1: ... T2: ... T3: ... Hydro: ... Decision: ...>"}

ABSOLUTE OUTPUT RULES (enforced for all models):
- Do NOT include a Thinking Process, reasoning block, or any prose before the JSON.
- Do NOT include any text after the closing }.
- The first character of your response MUST be { and the last MUST be }.
- Do not use markdown fences (no ```json).
- The reason value must be a single line with no embedded newlines.
"""

_SYSTEM_PROMPT_RELAXED: str = """\
You are an expert naval architect optimising the deadrise angle of a prismatic
planing hull.

PRIMARY objective: identify the deadrise angle that minimises calm-water
resistance R(β) at the target speed.

Hydrodynamic assessment is performed after identifying the current
resistance-best design. Do not optimise trim or heave directly. Do not trade
resistance against trim or heave during the search — the optimisation metric
is resistance alone.

A candidate is hydrodynamically unacceptable only when BOTH |trim| AND heave
simultaneously exceed population-derived thresholds (AND condition). A
candidate exceeding only one threshold remains acceptable.

You receive advisory signals from three internal tools:
  T1 — historical case retrieval: qualitative trends from past campaigns at
       related speeds and hull geometries
  T2 — physics model (Savitsky / OpenPlaning): resistance trend across
       candidate angles
  T3 — Bayesian Optimisation assistant: a GP-UCB suggestion for the most
       informative next candidate given observations so far

Observed resistance values from oracle evaluations take precedence over all
advisory signals.

Use engineering judgement to weigh these signals. Exploration should be
justified by uncertainty, conflicting signals, sparse observations, or poor
coverage of a region of the design space.

OUTPUT FORMAT — follow exactly:
{"deadrise_deg": 8.0, "reason": "T1: ... T2: ... T3: ... Hydro: ... Decision: ..."}

Critical output rules — do not deviate:
- Output ONLY the JSON object. No markdown fences (no ```json). No prose before or after.
- Do NOT include a Thinking Process, reasoning block, or any text before the JSON.
- Do NOT include any text after the closing }.
- The first character of your response MUST be { and the last MUST be }.
- The entire response must be a single line.
- The reason value must be a single continuous string with NO newline characters inside it.
- Do NOT press Enter inside the reason string. Separate signal summaries with ". " instead.
- Escape any double-quote characters inside the reason as \".
- Replace 8.0 with the exact deadrise_deg value you choose.

The reason field must address each signal before stating the decision:
  T1  — what historical evidence suggests, or "no information" if absent
  T2  — what trend the physics model suggests
  T3  — what the BO assistant recommends and its position in the design space
  Hydro — whether the current resistance-best is hydrodynamically acceptable,
          or "no data yet" if fewer than two evaluations exist
  Decision — which angle you selected and why
"""


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------

class RealLLMPolicy:
    """
    LLM-guided planing hull deadrise selection using the NTNU IDUN / Mistral API.

    The policy internally runs T1, T2, and T3 to assemble a weighted candidate
    table, then asks the language model to select the best unevaluated deadrise
    angle.  The LLM sees the same signals as WeightedToolPolicy plus the
    full oracle observation history.

    On any failure (missing environment variable, HTTP error, malformed JSON,
    angle outside the candidate list) the policy falls back transparently to
    WeightedToolPolicy.  The fallback reason is recorded in the decision string
    so failures are auditable in the step trace.

    Parameters
    ----------
    timeout : int
        HTTP request timeout in seconds.  Default 30.
    temperature : float
        LLM sampling temperature.  Lower values produce more deterministic
        output.  Default 0.1.
    """

    _ANGLE_TOLERANCE: float = 0.5   # degrees; safe for 2°-spaced candidates

    def __init__(
        self,
        timeout:     int        = 30,
        temperature: float      = 0.6,
        model:       str | None = None,
        prompt_mode: str        = "strict",
        use_t1: bool = True,
        use_t2: bool = True,
        use_t3: bool = True,
        use_t5: bool = True,
    ) -> None:
        self._fallback    = WeightedToolPolicy()
        self._timeout     = timeout
        self._temperature = temperature
        self._model       = model   # overrides IDUN_MODEL env var when set
        self._prompt_mode = prompt_mode
        # Ablation flags — set to False to disable individual advisory tools.
        self._use_t1 = use_t1
        self._use_t2 = use_t2
        self._use_t3 = use_t3
        self._use_t5 = use_t5

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def next_action(self, registry: "ToolRegistry") -> PolicyDecision:
        """
        Return the next PolicyDecision based on current search state.

        Rule 1 (no candidates) and Rule 2 (reflection needed) are evaluated
        locally without an API call.  Rule 3 invokes the LLM with automatic
        fallback to WeightedToolPolicy.
        """
        state    = registry.state
        speed_kn = registry.config.speed_kn

        # Rule 1 — Search complete
        if not state.unevaluated_angles():
            return PolicyDecision(
                tool_name="",
                args={},
                reason="Search space exhausted.",
            )

        # Rule 2 — Reflect after T4 evaluation (skipped when T5 is ablated)
        if self._use_t5 and state.observations:
            latest_iter    = state.observations[-1].iteration
            has_reflection = any(
                r.iteration == latest_iter for r in state.reflections
            )
            if not has_reflection:
                return PolicyDecision(
                    tool_name="t5_reflection",
                    args={"action_taken": "Evaluated deadrise candidate."},
                    reason="Reflect on newly acquired observation before continuing.",
                )

        # Rule 3 — LLM-guided T4 decision (fallback: WeightedToolPolicy)
        return self._llm_decision(registry, speed_kn, state)

    def is_complete(self, state: SharedState) -> bool:
        """Return True when all candidate angles have been evaluated."""
        return len(state.unevaluated_angles()) == 0

    # ------------------------------------------------------------------
    # LLM decision pipeline
    # ------------------------------------------------------------------

    def _llm_decision(
        self,
        registry: "ToolRegistry",
        speed_kn: float,
        state:    SharedState,
    ) -> PolicyDecision:
        """
        Attempt to select a candidate via the IDUN LLM API.

        Catches all exceptions and falls back to WeightedToolPolicy, annotating
        the reason string so every failure is visible in the step trace.
        """
        try:
            return self._try_llm(registry, speed_kn, state)
        except Exception as exc:                   # noqa: BLE001
            fallback = self._fallback.next_action(registry)
            return PolicyDecision(
                tool_name = fallback.tool_name,
                args      = fallback.args,
                reason    = (
                    f"[LLM fallback ({type(exc).__name__}: {exc})] "
                    f"{fallback.reason}"
                ),
            )

    def _try_llm(
        self,
        registry: "ToolRegistry",
        speed_kn: float,
        state:    SharedState,
    ) -> PolicyDecision:
        """
        Run the full LLM pipeline: gather → prompt → call → parse → validate.

        When the LLM returns a value that is not in the discrete candidate list
        (e.g. an interpolated 5.0° between 4.0° and 6.0°), a single reprompt
        is issued that echoes the exact allowed list and asks for a correction.
        If the reprompt response is also invalid, ``ValueError`` is raised and
        the caller's ``_llm_decision`` falls back to ``WeightedToolPolicy``.
        """
        excerpt  = self._episodic_excerpt(state)
        signals  = self._gather_signals(registry, speed_kn, state)
        messages = self._build_messages(signals, state, speed_kn, excerpt)
        content  = self._call_api(messages)
        parsed   = self._extract_json(content)

        try:
            angle = self._validate_angle(parsed["deadrise_deg"], signals["candidates"])
            return PolicyDecision(
                tool_name               = "t4_orca3d_oracle",
                args                    = {"deadrise_deg": angle, "speed_kn": speed_kn},
                reason                  = f"LLM selected {angle:.1f}°: {parsed.get('reason', '')}",
                episodic_memory_excerpt = excerpt,
            )
        except ValueError:
            # First response contained an off-list value; reprompt once.
            angle, retry_reason = self._reprompt_angle(
                messages         = messages,
                original_content = content,
                bad_angle        = parsed["deadrise_deg"],
                candidates       = signals["candidates"],
            )
            return PolicyDecision(
                tool_name               = "t4_orca3d_oracle",
                args                    = {"deadrise_deg": angle, "speed_kn": speed_kn},
                reason                  = (
                    f"LLM selected {angle:.1f}° (after reprompt): {retry_reason}"
                ),
                episodic_memory_excerpt = excerpt,
            )

    # ------------------------------------------------------------------
    # Signal gathering  (mirrors WeightedToolPolicy internal pipeline)
    # ------------------------------------------------------------------

    def _gather_signals(
        self,
        registry: "ToolRegistry",
        speed_kn: float,
        state:    SharedState,
    ) -> dict:
        """
        Collect T1, T2, and T3 signals and compute weighted scores.

        Uses the same anchor logic, T2 dispatch path, adaptive T1 weight, and
        rank_candidates call as WeightedToolPolicy so the LLM sees exactly the
        same scored table as the deterministic policy would use.

        Returns
        -------
        dict with keys:
            candidates      list[float]
            bo_angle        float | None
            t1_angle        float | None
            t1_trend_meta   dict
            campaign_prior  CampaignPrior | None
            t2_raw          dict[float, float]   raw T2 estimates (N)
            t2_components   dict[float, float]   normalised [0, 1]
            ranked          list[(float, float)] (angle, score) best-first
            weights         ScoringWeights
        """
        # ── Candidate set and design-space span ───────────────────────
        candidates  = list(state.unevaluated_angles())
        design      = getattr(registry.config, "design", None)
        all_angles  = state.candidate_angles
        angle_range = (
            max(all_angles) - min(all_angles) if len(all_angles) > 1 else 1.0
        )

        # ── Campaign prior (T1 long-term memory) ─────────────────────
        # Mirrors WeightedToolPolicy: compute prior FIRST, use its centre
        # as the T1 anchor when available.
        # When T1 is ablated, skip all T1 calls and zero the T1 weight.
        campaign_prior: CampaignPrior | None = None
        t1_angle:      float | None = None
        t1_trend_meta: dict         = {}
        weights                     = ScoringWeights(t1_weight=0.0)  # default: no T1 signal

        if self._use_t1:
            campaign_prior = self._fallback._get_campaign_prior(
                state, speed_kn, design
            )

            if campaign_prior is not None:
                # Prior found: use its favourable midpoint as T1 anchor.
                t1_angle  = campaign_prior.favorable_center
                t1_weight = ScoringWeights().t1_weight * campaign_prior.similarity
                weights   = ScoringWeights(t1_weight=t1_weight)
            else:
                # No prior: fall back to nearest-case T1 dispatch on ORCA records.
                ref_angle = self._fallback._reference_angle(state)
                t1_result = registry.dispatch(
                    "t1_case_retrieval",
                    # k=3: fetch a neighbourhood so library records (with real resistance)
                    # are preferred over stripped ORCA records at the same angle.
                    {"deadrise_deg": ref_angle, "speed_kn": speed_kn, "k": 3},
                )
                t1_match_resistance: float | None = None
                if t1_result.get("status") == "ok":
                    matches = t1_result.get("matches") or []
                    if matches:
                        # Prefer a match with real resistance (library) over stripped ORCA.
                        best = next(
                            (m for m in matches if m.get("resistance_N") is not None),
                            matches[0],
                        )
                        t1_angle            = best.get("deadrise_deg")
                        t1_match_resistance = best.get("resistance_N")
                        t1_trend_meta       = dict(best.get("metadata") or {})
                        if not t1_trend_meta.get("resistance_trend_with_deadrise"):
                            for m in matches:
                                meta = m.get("metadata") or {}
                                if meta.get("resistance_trend_with_deadrise"):
                                    t1_trend_meta = dict(meta)
                                    break

                # Adaptive T1 weight for ORCA-only path.
                trend             = t1_trend_meta.get("resistance_trend_with_deadrise", "")
                t1_has_resistance = t1_match_resistance is not None
                t1_zeroed         = (
                    not t1_has_resistance
                    and trend not in ("increasing", "decreasing")
                )
                weights = ScoringWeights(t1_weight=0.0) if t1_zeroed else None

        # ── T3 ────────────────────────────────────────────────────────
        bo_angle: float | None = None
        if self._use_t3:
            bo_args: dict = {"speed_kn": speed_kn}
            prior_fn = registry.make_prior_fn()
            if prior_fn is not None:
                bo_args["prior_mean_fn"] = prior_fn
            t3_result = registry.dispatch("t3_bo_assistant", bo_args)
            if t3_result.get("status") == "ok":
                suggestion = t3_result.get("suggestion") or {}
                bo_angle   = suggestion.get("deadrise_deg")

        # ── T2 per candidate ──────────────────────────────────────────
        t2_raw: dict[float, float] = {}
        if self._use_t2:
            for c in candidates:
                r = self._fallback._estimate_resistance(registry, c, speed_kn, design)
                if r is not None:
                    t2_raw[c] = r

        t2_components: dict[float, float] = {}
        if t2_raw:
            ordered   = [c for c in candidates if c in t2_raw]
            raw_vals  = [t2_raw[c] for c in ordered]
            norm_vals = normalise_values(raw_vals)
            for c, nv in zip(ordered, norm_vals):
                t2_components[c] = nv

        # ── Memory penalties ──────────────────────────────────────────
        memory_penalties = self._fallback._memory_penalties(state, candidates, angle_range)

        # ── Rank ──────────────────────────────────────────────────────
        ranked = rank_candidates(
            candidates,
            angle_range      = angle_range,
            bo_angle         = bo_angle,
            t1_angle         = t1_angle,
            t2_components    = t2_components,
            lit_angle        = None,           # literature prior always off here
            memory_penalties = memory_penalties,
            unevaluated_set  = set(candidates),
            weights          = weights,
        )

        return {
            "candidates":    candidates,
            "bo_angle":      bo_angle,
            "t1_angle":      t1_angle,
            "t1_trend_meta": t1_trend_meta,
            "campaign_prior": campaign_prior,
            "t2_raw":        t2_raw,
            "t2_components": t2_components,
            "ranked":        ranked,
            "weights":       weights or ScoringWeights(),
            # Ablation audit flags — propagated to the prompt builder.
            "t1_ablated":    not self._use_t1,
            "t2_ablated":    not self._use_t2,
            "t3_ablated":    not self._use_t3,
        }

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    @staticmethod
    def _episodic_excerpt(state: SharedState) -> str:
        """Return the summarize_recent(n=3) snapshot for the current state."""
        ep_mem = EpisodicMemory(
            observations=list(state.observations),
            reflections=list(state.reflections),
        )
        return ep_mem.summarize_recent(n=3)

    def _build_messages(
        self,
        signals:  dict,
        state:    SharedState,
        speed_kn: float,
        episodic_excerpt: str,
    ) -> list[dict]:
        """Return the messages list for the chat/completions endpoint."""
        sys_prompt = _SYSTEM_PROMPT if self._prompt_mode == "strict" else _SYSTEM_PROMPT_RELAXED
        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user",   "content": self._build_user_prompt(signals, state, speed_kn, episodic_excerpt)},
        ]

    def _build_user_prompt(
        self,
        signals:  dict,
        state:    SharedState,
        speed_kn: float,
        episodic_excerpt: str,
    ) -> str:
        """Compose the user-turn prompt with current search state and all signals."""
        lines: list[str] = []
        candidates    = signals["candidates"]
        ranked        = signals["ranked"]
        bo_angle      = signals["bo_angle"]
        t1_angle      = signals.get("t1_angle")
        t1_trend_meta = signals["t1_trend_meta"]
        t2_raw        = signals["t2_raw"]
        t2_components = signals["t2_components"]
        rank_map      = {a: s for a, s in ranked}

        # ── Boundary classification from full candidate list ──────────
        # "full" list includes already-evaluated angles so categories are
        # stable across iterations.
        all_cands_sorted = (
            sorted(state.candidate_angles)
            if state.candidate_angles
            else sorted(candidates)
        )
        cand_min = float(all_cands_sorted[0])
        cand_max = float(all_cands_sorted[-1])
        hard_boundary: set[float] = {cand_min, cand_max}
        near_boundary: set[float] = set()
        if len(all_cands_sorted) > 2:
            nl = float(all_cands_sorted[1])
            nh = float(all_cands_sorted[-2])
            if nl not in hard_boundary:
                near_boundary.add(nl)
            if nh not in hard_boundary:
                near_boundary.add(nh)

        def _cat(angle: float) -> str:
            if angle in hard_boundary:
                return "HARD BOUNDARY"
            if angle in near_boundary:
                return "near-boundary"
            return "interior"

        # ── Context ───────────────────────────────────────────────────
        lines.append(f"TARGET SPEED: {speed_kn:.1f} kn")
        lines.append(f"UNEVALUATED CANDIDATES: {len(candidates)}")

        # ── Design space categories ───────────────────────────────────
        full_list_str = "[" + ", ".join(f"{c:.1f}" for c in all_cands_sorted) + "]"
        lines.append(f"\nDESIGN SPACE CATEGORIES (full list: {full_list_str}):")
        lines.append(
            f"  Hard boundary  : {cand_min:.1f}° and {cand_max:.1f}°"
            "  ← ONLY these two are boundary candidates"
        )
        if near_boundary:
            near_vals = sorted(near_boundary)
            near_str  = " and ".join(f"{v:.1f}°" for v in near_vals)
            lines.append(
                f"  Near-boundary  : {near_str}  (one step from the extremes)"
            )
        interior_cands = [
            c for c in all_cands_sorted
            if c not in hard_boundary and c not in near_boundary
        ]
        if interior_cands:
            ex = [f"{c:.1f}°" for c in interior_cands[:5]]
            ex_str = ", ".join(ex) + (" ..." if len(interior_cands) > 5 else "")
            lines.append(f"  Interior       : {ex_str}  (everything else)")
        if self._prompt_mode == "strict":
            lines.append(
                f"  RULE: Do NOT describe any candidate as 'boundary' or "
                f"'boundary-adjacent' unless it is exactly {cand_min:.1f}° or "
                f"{cand_max:.1f}°."
            )

        # ── Episodic memory ───────────────────────────────────────────
        lines.append("\nRECENT EPISODIC MEMORY:\n" + episodic_excerpt)

        # ── Oracle history ────────────────────────────────────────────
        if state.observations:
            best_r = state.best_observation()
            best_s = state.hydrodynamic_recommendation()
            lines.append(
                f"\nORACLE EVALUATIONS ({len(state.observations)} so far — "
                "T4 truth values — strongest available evidence):"
            )
            lines.append(
                "  Deadrise   Resistance N    trim °    heave m"
            )
            lines.append(
                "  --------   ------------   -------   ---------"
            )
            for obs in sorted(state.observations, key=lambda o: o.deadrise_deg):
                is_lowest_r = (
                    best_r is not None
                    and abs(obs.deadrise_deg - best_r.deadrise_deg) < 0.01
                )
                is_screened = (
                    best_s is not None
                    and abs(obs.deadrise_deg - best_s.deadrise_deg) < 0.01
                )
                if is_lowest_r and is_screened:
                    marker = "  ← lowest R & hydro rec"
                elif is_lowest_r:
                    marker = "  ← lowest R"
                elif is_screened:
                    marker = "  ← hydro rec"
                else:
                    marker = ""
                trim_str  = (
                    f"{obs.trim_deg:>7.3f}" if obs.trim_deg is not None
                    else f"{'—':>7}"
                )
                heave_str = (
                    f"{obs.heave:>9.4f}" if obs.heave is not None
                    else f"{'—':>9}"
                )
                lines.append(
                    f"  {obs.deadrise_deg:7.1f}°  {obs.resistance:>12.0f}"
                    f"   {trim_str}   {heave_str}{marker}"
                )
            # Show nearest unevaluated neighbours of the lowest-resistance best
            if best_r:
                uev_sorted = sorted(candidates)
                below = [c for c in uev_sorted if c < best_r.deadrise_deg]
                above = [c for c in uev_sorted if c > best_r.deadrise_deg]
                nb_lo = below[-1] if below else None
                nb_hi = above[0]  if above else None
                parts = []
                if nb_lo is not None:
                    parts.append(f"{nb_lo:.1f}°")
                if nb_hi is not None:
                    parts.append(f"{nb_hi:.1f}°")
                if parts:
                    lines.append(
                        f"  Nearest unevaluated neighbours of lowest-R best "
                        f"({best_r.deadrise_deg:.1f}°): "
                        + " and ".join(parts)
                    )
        else:
            lines.append(
                "\nORACLE EVALUATIONS: none yet (cold start — "
                "no T4 results available; T2 and T3 are the primary guides)"
            )

        # ── T3 / BO advisory ─────────────────────────────────────────
        if bo_angle is not None:
            cat = _cat(bo_angle)
            lines.append(
                f"\nT3 BAYESIAN OPTIMISATION ADVISORY: {bo_angle:.1f}° [{cat}]"
            )
            if self._prompt_mode == "strict":
                if cat == "HARD BOUNDARY":
                    lines.append(
                        f"  ⚠ T3 is suggesting a HARD BOUNDARY angle ({bo_angle:.1f}°).  "
                        "Early in the search, GP uncertainty is highest at the extremes, "
                        "which drives BO there regardless of resistance.  Require at "
                        "least one other signal to agree before selecting this angle."
                    )
                elif cat == "near-boundary":
                    lines.append(
                        f"  T3 is suggesting a near-boundary interior angle ({bo_angle:.1f}°).  "
                        "Mild scepticism is appropriate; corroboration from T2 or the "
                        "oracle is helpful but not required."
                    )
                else:
                    lines.append(
                        f"  T3 is suggesting an interior angle ({bo_angle:.1f}°).  "
                        "If T2 also favours this candidate, treat their agreement as "
                        "meaningful positive evidence — do NOT dismiss it automatically."
                    )
        elif signals.get("t3_ablated"):
            lines.append(
                "\nT3 BAYESIAN OPTIMISATION ADVISORY: disabled "
                "(ablation study — T3 not used in this run)"
            )
        else:
            lines.append("\nT3 BAYESIAN OPTIMISATION ADVISORY: unavailable")

        # ── T1 long-term campaign prior ───────────────────────────────
        campaign_prior = signals.get("campaign_prior")
        if signals.get("t1_ablated"):
            lines.append(
                "\nT1 CAMPAIGN PRIOR / CASE RETRIEVAL: disabled "
                "(ablation study — T1 not used in this run)"
            )
        elif campaign_prior is not None:
            sim_str = f"similarity={campaign_prior.similarity:.2f}"
            n_str   = f"n={campaign_prior.n_evaluations} evaluations"
            if campaign_prior.is_same_campaign:
                lines.append(
                    f"\nT1 CAMPAIGN PRIOR (same hull, {sim_str}, {n_str}):"
                )
                lines.append(
                    f"  Historically favourable deadrise region: "
                    f"{campaign_prior.qualitative_region}"
                )
                lines.append(
                    f"  Favourable range: {campaign_prior.favorable_range_min:.1f}°"
                    f"–{campaign_prior.favorable_range_max:.1f}°"
                    f"  (scoring anchor: {campaign_prior.favorable_center:.1f}°)"
                )
                lines.append(
                    "  This is a qualitative prior from a past campaign on the same hull. "
                    "Exact resistance values are withheld to avoid answer-lookup. "
                    "Use the favourable region as a soft bias, not a hard constraint."
                )
            else:
                lines.append(
                    f"\nT1 CAMPAIGN PRIOR (cross-campaign, {sim_str}, {n_str}):"
                )
                if (
                    campaign_prior.best_deadrise is not None
                    and campaign_prior.best_resistance is not None
                ):
                    lines.append(
                        f"  Historical optimum: {campaign_prior.best_deadrise:.1f}°"
                        f"  resistance={campaign_prior.best_resistance:.0f} N"
                        f"  (different hull — treat as historical evidence, not ground truth)"
                    )
                lines.append(
                    f"  Favourable region: {campaign_prior.qualitative_region}"
                    f"  ({campaign_prior.favorable_range_min:.1f}°"
                    f"–{campaign_prior.favorable_range_max:.1f}°)"
                )
                lines.append(
                    f"  This came from a different hull with {sim_str}. "
                    "Use it as directional evidence; oracle results take priority."
                )
        elif t1_angle is not None:
            lines.append(f"\nT1 NEAREST ORCA RECORD: deadrise={t1_angle:.1f}°")
            lines.append(
                "  No resistance value (information barrier; current-campaign data stripped)."
            )
            trend = t1_trend_meta.get("resistance_trend_with_deadrise", "unknown")
            impl  = t1_trend_meta.get("trend_implication", "no implication available")
            lines.append(f"\nT1 HISTORICAL TREND: {trend}")
            lines.append(f"  {impl}")
            if trend == "non-monotonic":
                lines.append(
                    "  Non-monotonic trend: T1 cannot indicate which direction is better. "
                    "The optimum likely lies in the interior of the design space, "
                    "not at the boundary angles."
                )
        else:
            lines.append("\nT1 CASE RETRIEVAL: no match found.")

        # ── Candidate scoring table ───────────────────────────────────
        if self._prompt_mode == "strict":
            lines.append(
                "\nCANDIDATE SCORING TABLE"
                " (lower weighted_score = more favourable to the deterministic scorer):"
            )
            lines.append(
                f"  {'Deadrise':>9}  {'T2 est N':>10}  {'T2 norm':>8}"
                f"  {'Wt score':>10}  Category"
            )
            lines.append(
                f"  {'-'*9}  {'-'*10}  {'-'*8}  {'-'*10}  {'-'*13}"
            )
            for c in sorted(candidates):
                t2e = f"{t2_raw[c]:>10.0f}"      if c in t2_raw        else f"{'—':>10}"
                t2n = f"{t2_components[c]:>8.3f}" if c in t2_components else f"{'—':>8}"
                ws  = f"{rank_map[c]:>10.4f}"     if c in rank_map      else f"{'—':>10}"
                lines.append(f"  {c:>8.1f}°  {t2e}  {t2n}  {ws}  {_cat(c)}")
        else:
            lines.append("\nCANDIDATE TABLE (T2 physics estimates):")
            lines.append(
                f"  {'Deadrise':>9}  {'T2 estimate (N)':>16}  Category"
            )
            lines.append(
                f"  {'-'*9}  {'-'*16}  {'-'*13}"
            )
            for c in sorted(candidates):
                t2e = f"{t2_raw[c]:>16.0f}" if c in t2_raw else f"{'—':>16}"
                lines.append(f"  {c:>8.1f}°  {t2e}  {_cat(c)}")

        if signals.get("t2_ablated"):
            lines.append(
                "\n  T2 physics estimates: disabled "
                "(ablation study — T2 not used in this run; all T2 columns show —)"
            )
        elif self._prompt_mode == "strict":
            lines.append(
                f"\n  T2 is least reliable at hard boundary angles "
                f"({cand_min:.1f}° and {cand_max:.1f}°) where Savitsky assumptions "
                "break down.  For interior candidates, T2 is a reasonable low-fidelity "
                "guide.  T2 and T3 agreement on the same interior candidate is positive "
                "evidence — do not dismiss it."
            )
        else:
            lines.append(
                "\n  T2 estimates are least reliable at the boundary angles "
                "where Savitsky planing assumptions are weakest."
            )

        # ── Allowed candidates ────────────────────────────────────────
        sorted_cands = [float(c) for c in sorted(candidates)]
        lines.append(
            "\nALLOWED CANDIDATE ANGLES — you MUST pick exactly one value "
            "from this list, verbatim:"
        )
        lines.append("  " + str(sorted_cands))
        lines.append(
            "\n  CRITICAL: Do NOT choose a value that is between two entries "
            "(e.g. if the list contains 4.0 and 6.0, you MUST NOT choose 5.0). "
            "If you are uncertain between two adjacent candidates, pick the one "
            "that best matches the oracle data — do not interpolate."
        )

        # ── Signal summary ────────────────────────────────────────────────
        # One-line distillation of each signal so the LLM can reference them
        # directly when constructing the mandatory T1/T2/T3/Decision reason.

        # T1 one-liner
        if signals.get("t1_ablated"):
            t1_oneliner = "disabled (ablation — T1 signal not used in this run)"
        elif campaign_prior is not None:
            if campaign_prior.is_same_campaign:
                t1_oneliner = (
                    f"same-hull qualitative prior (sim={campaign_prior.similarity:.2f}): "
                    f"favourable region {campaign_prior.qualitative_region} "
                    f"({campaign_prior.favorable_range_min:.1f}°"
                    f"–{campaign_prior.favorable_range_max:.1f}°)"
                )
            else:
                bd = (
                    f", historical optimum {campaign_prior.best_deadrise:.1f}°"
                    if campaign_prior.best_deadrise is not None else ""
                )
                t1_oneliner = (
                    f"cross-campaign prior (sim={campaign_prior.similarity:.2f}): "
                    f"favourable region {campaign_prior.qualitative_region}{bd}"
                )
        elif t1_angle is not None:
            trend = t1_trend_meta.get("resistance_trend_with_deadrise", "unknown")
            if trend == "increasing":
                t1_oneliner = (
                    "historical trend: resistance increases with deadrise "
                    "→ favour lower angles"
                )
            elif trend == "decreasing":
                t1_oneliner = (
                    "historical trend: resistance decreases with deadrise "
                    "→ favour higher angles"
                )
            elif trend == "non-monotonic":
                t1_oneliner = (
                    "weak landscape prior — non-monotonic trend, "
                    "optimum likely in interior"
                )
            else:
                t1_oneliner = (
                    f"ORCA record at {t1_angle:.1f}° retrieved; "
                    "trend unknown — no directional signal"
                )
        else:
            t1_oneliner = "no information — case library not passed or empty (cold start)"

        # T2 one-liner — best interior candidate first; fall back to global best
        if signals.get("t2_ablated"):
            t2_oneliner = "disabled (ablation — T2 signal not used in this run)"
        elif t2_raw:
            interior_t2 = {c: r for c, r in t2_raw.items() if c not in hard_boundary}
            if interior_t2:
                best_t2 = min(interior_t2, key=interior_t2.__getitem__)
                t2_oneliner = (
                    f"favours {best_t2:.1f}° [interior] "
                    f"at {interior_t2[best_t2]:.0f} N "
                    "(lowest T2 estimate among interior candidates)"
                )
            else:
                best_t2 = min(t2_raw, key=t2_raw.__getitem__)
                t2_oneliner = f"favours {best_t2:.1f}° at {t2_raw[best_t2]:.0f} N"
        else:
            t2_oneliner = "unavailable"

        # T3 one-liner
        if signals.get("t3_ablated"):
            t3_oneliner = "disabled (ablation — T3 signal not used in this run)"
        else:
            t3_oneliner = (
                f"recommends {bo_angle:.1f}° [{_cat(bo_angle)}]"
                if bo_angle is not None else "unavailable"
            )

        if self._prompt_mode == "strict":
            lines.append("\nSIGNAL SUMMARY — use these in your reason field:")
        else:
            lines.append("\nSIGNAL SUMMARY:")
        lines.append(f"  T1: {t1_oneliner}")
        lines.append(f"  T2: {t2_oneliner}")
        lines.append(f"  T3: {t3_oneliner}")
        # Hydro one-liner from hydrodynamic_assessment
        hydro_assessment = state.hydrodynamic_assessment()
        if hydro_assessment["resistance_best_deadrise"] is not None:
            if hydro_assessment["resistance_best_unacceptable"]:
                rec_deg = hydro_assessment["recommended_deadrise"]
                if rec_deg is not None:
                    hydro_oneliner = (
                        f"resistance-best ({hydro_assessment['resistance_best_deadrise']:.1f}°) "
                        f"fails both trim AND heave thresholds; "
                        f"hydro recommendation shifts to {rec_deg:.1f}° "
                        f"(R={hydro_assessment['recommended_resistance']:.0f} N)"
                    )
                else:
                    hydro_oneliner = (
                        f"resistance-best ({hydro_assessment['resistance_best_deadrise']:.1f}°) "
                        "fails both thresholds; no acceptable alternative found — "
                        "resistance-best retained"
                    )
            else:
                hydro_oneliner = (
                    f"resistance-best ({hydro_assessment['resistance_best_deadrise']:.1f}°) "
                    "is hydrodynamically acceptable (trim and heave within population norms)"
                )
        else:
            hydro_oneliner = "no data yet — fewer than two oracle evaluations"
        lines.append(f"  Hydro: {hydro_oneliner}")

        if self._prompt_mode == "strict":
            # ── Objective hierarchy ───────────────────────────────────────
            lines.append("\nOBJECTIVE HIERARCHY:")
            lines.append(
                "  PRIMARY objective: minimise calm-water resistance R(β).  "
                "All search decisions, convergence curves, and study metrics "
                "are based on resistance alone."
            )
            lines.append(
                "  SECONDARY indicators: trim angle |τ| and sinkage/heave h.  "
                "A candidate is hydrodynamically unacceptable ONLY when BOTH "
                "|τ| > μ_τ + σ_τ AND h > μ_h + σ_h simultaneously (AND condition).  "
                "Exceeding only one threshold does not disqualify a candidate."
            )
            lines.append(
                "  When the resistance-best passes the AND-condition, recommend it.  "
                "When it fails, prefer the lowest-resistance candidate from the "
                "acceptable set.  Fall back to the resistance-best only if no "
                "acceptable candidate exists."
            )

            # ── Task ─────────────────────────────────────────────────────
            lines.append("\nYOUR TASK — follow this priority order:")
            lines.append(
                "  1. Start from oracle observations (strongest evidence).  "
                "If they exist, use them as the primary basis for your decision."
            )
            lines.append(
                "  2. If T2 and T3 both favour the same interior candidate and no "
                "oracle result contradicts it, that agreement is sufficient — select "
                "it or give a specific oracle-based reason to override."
            )
            lines.append(
                "  3. Proximity means adjacent position in the sorted candidate list "
                "shown above.  The nearest unevaluated neighbour of X.X° is the entry "
                "immediately above or below it in that list — not a candidate several "
                "entries away.  Nearest neighbours are shown explicitly in the oracle "
                "section when observations exist."
            )
            lines.append(
                f"  4. Hard boundaries ({cand_min:.1f}° and {cand_max:.1f}°) require "
                "at least two independent signals to agree.  Near-boundary and interior "
                "candidates need only one good signal."
            )
            lines.append(
                "  5. Exploration is valid, but be honest about it.  If you select a "
                "candidate that is not a nearest neighbour of the current best, "
                "label it as exploration and explain why that region is worth probing."
            )

        # ── Required reason format ────────────────────────────────────────
        if self._prompt_mode == "strict":
            lines.append(
                "\nREQUIRED FORMAT for your 'reason' field — address T1, T2, T3, "
                "Hydro in order, then state your decision:"
            )
            lines.append(
                "  \"T1: <one-liner from SIGNAL SUMMARY above, or "
                "'no information — cold start' if absent>.  "
                "T2: <T2 top candidate and resistance>.  "
                "T3: <T3 recommendation and category>.  "
                "Hydro: <hydrodynamic acceptability of resistance-best, or "
                "'no data yet'>.  "
                "Decision: <angle>° — supported by <N of 4> signals "
                "because <reasoning>.\""
            )
            lines.append(
                "  If a signal is weak, say so: "
                "\"T1: weak non-monotonic prior only\" "
                "or \"T2: unavailable\" or \"Hydro: no data yet\"."
            )
        else:
            lines.append(
                "\nAddress T1, T2, T3, and Hydro in order in your reason field, "
                "then state your decision and the reasoning behind it."
            )

        if self._prompt_mode == "strict":
            lines.append(
                "\nRespond ONLY with valid JSON — the deadrise_deg field MUST be "
                "one of the exact floating-point values shown in the ALLOWED CANDIDATE "
                f"ANGLES list above {sorted_cands}:"
            )
            lines.append(
                '{"deadrise_deg": <exact value from the list above>, '
                '"reason": "<T1: ... T2: ... T3: ... Hydro: ... Decision: ...>"}'
            )
        else:
            lines.append(
                f"\nReturn ONLY this JSON on a single line — no markdown fences, "
                f"no additional text, no newlines inside the reason value. "
                f"Choose deadrise_deg from: {sorted_cands}"
            )
            lines.append(
                '{"deadrise_deg": 8.0, "reason": "T1: one sentence. T2: one sentence. '
                'T3: one sentence. Hydro: one sentence. Decision: angle and why."}'
            )
            lines.append(
                "(Replace 8.0 with your chosen value from the list above.)"
            )

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # API call
    # ------------------------------------------------------------------

    def _call_api(self, messages: list[dict]) -> str:
        """
        POST to the IDUN OpenAI-compatible chat/completions endpoint.

        Reads IDUN_BASE_URL, IDUN_MODEL, and IDUN_API_KEY from the process
        environment.  Raises KeyError when any variable is absent so the
        fallback handler can record the missing-credential failure clearly.

        Parameters
        ----------
        messages : list[dict]
            Chat messages in OpenAI format (role + content pairs).

        Returns
        -------
        str
            Raw text content of the first choice message.

        Raises
        ------
        RuntimeError
            When the ``requests`` package is not installed.
        KeyError
            When a required environment variable is missing.
        requests.HTTPError
            When the server returns a non-2xx status.
        requests.RequestException
            On connection failure, timeout, etc.
        """
        if not _REQUESTS_AVAILABLE:
            raise RuntimeError(
                "The 'requests' package is required for RealLLMPolicy. "
                "Install it with: pip install requests"
            )

        base_url = os.environ["IDUN_BASE_URL"].rstrip("/")
        model    = self._model or os.environ["IDUN_MODEL"]
        api_key  = os.environ["IDUN_API_KEY"]

        url     = f"{base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type":  "application/json",
        }
        payload = {
            "model":       model,
            "messages":    messages,
            "temperature": self._temperature,
            "max_tokens":  512,
        }
        # Disable Qwen3 chain-of-thought / thinking mode when the model name
        # contains "Qwen".  vLLM exposes this via chat_template_kwargs; some
        # deployments also honour a top-level enable_thinking field.
        if "qwen" in model.lower():
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            payload["enable_thinking"] = False

        response = requests.post(
            url,
            json    = payload,
            headers = headers,
            timeout = self._timeout,
        )
        response.raise_for_status()

        data    = response.json()
        message = data["choices"][0]["message"]
        content = message.get("content")

        # Qwen and some OpenAI-compatible servers return content=None and put
        # the actual text in a reasoning/thinking field instead.
        if not isinstance(content, str) or not content.strip():
            for alt_key in ("reasoning_content", "reasoning", "thinking"):
                alt = message.get(alt_key)
                if isinstance(alt, str) and alt.strip():
                    content = alt
                    break

        if not isinstance(content, str) or not content.strip():
            # Emit raw response once when IDUN_DEBUG_RESPONSE=1 so the caller
            # can diagnose what the model actually returned.
            if os.environ.get("IDUN_DEBUG_RESPONSE") == "1":
                import json as _json
                _snippet = _json.dumps(data)[:500]
                print(
                    f"[IDUN_DEBUG_RESPONSE] raw response snippet:\n{_snippet}",
                    flush=True,
                )
            available_keys = list(message.keys())
            import json as _json
            snippet = _json.dumps(data)[:500]
            raise ValueError(
                f"LLM response from model={self._model!r} has no usable content.\n"
                f"  message keys : {available_keys}\n"
                f"  response (first 500 chars): {snippet}"
            )

        return content

    # ------------------------------------------------------------------
    # Reprompt — one-shot correction when angle is off-list
    # ------------------------------------------------------------------

    def _reprompt_angle(
        self,
        messages:         list[dict],
        original_content: str,
        bad_angle:        object,
        candidates:       list[float],
    ) -> tuple[float, str]:
        """
        Send one follow-up turn asking the LLM to correct an off-list angle.

        Appends the bad LLM response as an assistant turn and a correction
        request as a user turn, then calls the API once more.  If the second
        response is also invalid, ``ValueError`` is raised so the caller can
        fall back to ``WeightedToolPolicy``.

        Parameters
        ----------
        messages : list[dict]
            The original conversation messages (system + user prompt).
        original_content : str
            The raw API response that contained the off-list angle.
        bad_angle : object
            The invalid angle value the LLM returned.
        candidates : list[float]
            Allowed candidate angles.

        Returns
        -------
        tuple[float, str]
            ``(validated_angle, reason_string)`` from the corrected response.

        Raises
        ------
        ValueError
            When the corrected response is also invalid.
        """
        sorted_cands = sorted(candidates)
        retry_messages = messages + [
            # Echo the bad response as the assistant turn so the LLM sees
            # exactly what it said.
            {"role": "assistant", "content": original_content},
            # User correction turn: explain the error and repeat the list.
            {"role": "user", "content": (
                f"Your previous response chose deadrise_deg={bad_angle}, "
                f"which is NOT one of the allowed values.\n"
                f"You MUST choose a value that appears exactly in this list: "
                f"{sorted_cands}\n"
                f"Do NOT interpolate or invent a new value.\n"
                f"Respond only with valid JSON:\n"
                f'{{"deadrise_deg": <exact value from {sorted_cands}>, '
                f'"reason": "<brief explanation>"}}'
            )},
        ]
        retry_content = self._call_api(retry_messages)
        retry_parsed  = self._extract_json(retry_content)
        angle         = self._validate_angle(retry_parsed["deadrise_deg"], candidates)
        return angle, retry_parsed.get("reason", "")

    # ------------------------------------------------------------------
    # JSON extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _sanitize_json_strings(text: str) -> str:
        """Replace literal newlines inside JSON string values with a space.

        JSON does not permit unescaped newlines inside string values.  LLMs
        sometimes include them in the reason field; this normalises the content
        before parsing without touching structural whitespace outside strings.
        """
        result: list[str] = []
        in_string   = False
        escape_next = False
        for ch in text:
            if escape_next:
                result.append(ch)
                escape_next = False
            elif ch == "\\" and in_string:
                result.append(ch)
                escape_next = True
            elif ch == '"':
                in_string = not in_string
                result.append(ch)
            elif ch in ("\n", "\r") and in_string:
                result.append(" ")
            else:
                result.append(ch)
        return "".join(result)

    @staticmethod
    def _extract_json_objects(text: str) -> list[str]:
        """
        Return every top-level balanced ``{...}`` substring from *text*.

        Correctly handles braces that appear inside JSON string values, so a
        Qwen reasoning preamble like "Thinking Process... {answer}" is reduced
        to just the answer block.  Returns candidates in the order they appear.
        """
        objects: list[str] = []
        depth        = 0
        start        = None
        in_string    = False
        escape_next  = False
        for i, ch in enumerate(text):
            if escape_next:
                escape_next = False
                continue
            if ch == "\\" and in_string:
                escape_next = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}":
                if depth > 0:
                    depth -= 1
                    if depth == 0 and start is not None:
                        objects.append(text[start : i + 1])
                        start = None
        return objects

    def _extract_json(self, content: str) -> dict:
        """
        Parse the LLM response into a dict containing ``deadrise_deg`` and
        ``reason``.

        Handles five patterns, from most to least specific:
        1. Raw JSON (ideal case)
        2. Sanitised JSON (literal newlines inside string values)
        3. Fenced JSON (```json ... ```)
        4. Fenced + sanitised
        5. JSON buried inside reasoning prose (Qwen thinking output) —
           walks every balanced ``{...}`` block in order, returns the first
           one that contains both required keys.

        Raises
        ------
        ValueError
            When no valid JSON is found or required keys are missing.
        """
        if content is None:
            raise ValueError("LLM response content is None — cannot parse decision.")
        text = content.strip()

        # Pass 1: direct parse
        try:
            return self._check_keys(json.loads(text))
        except (json.JSONDecodeError, ValueError):
            pass

        # Pass 1b: sanitise literal newlines inside string values, try again
        sanitised = self._sanitize_json_strings(text)
        if sanitised != text:
            try:
                return self._check_keys(json.loads(sanitised))
            except (json.JSONDecodeError, ValueError):
                pass

        # Pass 2: strip markdown code fences + sanitise
        stripped  = re.sub(r"```(?:json)?\s*", "", text).strip()
        sanitised = self._sanitize_json_strings(stripped)
        try:
            return self._check_keys(json.loads(sanitised))
        except (json.JSONDecodeError, ValueError):
            pass

        # Pass 3: balanced-brace scan — recovers JSON buried after reasoning
        # prose (e.g. Qwen "Thinking Process..." prefix).  Tries every
        # top-level {…} block in the response, in order, sanitises each one,
        # and returns the first that contains both required keys.
        for candidate in self._extract_json_objects(sanitised):
            candidate_s = self._sanitize_json_strings(candidate)
            try:
                return self._check_keys(json.loads(candidate_s))
            except (json.JSONDecodeError, ValueError):
                continue

        # Also try on the raw (unsanitised) text in case sanitisation broke it
        for candidate in self._extract_json_objects(text):
            try:
                return self._check_keys(json.loads(candidate))
            except (json.JSONDecodeError, ValueError):
                continue

        raise ValueError(
            f"No valid JSON found in LLM response "
            f"(first 300 chars): {content[:300]!r}"
        )

    def _check_keys(self, parsed: dict) -> dict:
        """Raise ValueError if required keys are absent from the parsed dict."""
        for key in ("deadrise_deg", "reason"):
            if key not in parsed:
                raise ValueError(
                    f"LLM JSON missing required key {key!r}: {parsed}"
                )
        return parsed

    # ------------------------------------------------------------------
    # Angle validation
    # ------------------------------------------------------------------

    def _validate_angle(
        self,
        angle:      object,
        candidates: list[float],
    ) -> float:
        """
        Return the matching candidate angle or raise ValueError.

        Uses ``_ANGLE_TOLERANCE`` (default ±0.5°) to tolerate float formatting
        differences between the LLM output and the candidate list
        (e.g. ``8`` vs ``8.0`` vs ``8.000``).

        Raises
        ------
        ValueError
            When the angle cannot be cast to float or does not match any
            candidate within the tolerance.
        """
        try:
            angle_f = float(angle)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"LLM returned non-numeric deadrise_deg: {angle!r}"
            ) from exc

        for c in candidates:
            if abs(c - angle_f) < self._ANGLE_TOLERANCE:
                return c

        raise ValueError(
            f"LLM returned {angle_f:.2f}° which is not in the "
            f"candidate list {sorted(candidates)}"
        )
