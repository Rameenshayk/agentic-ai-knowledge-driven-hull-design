# planing_hull_agent

An LLM-guided agentic framework for optimising the deadrise angle of a
high-speed planing hull to minimise hydrodynamic resistance, using
ORCA3D simulation data as the evaluation oracle.

Accompanies the paper:
> **Agentic AI for Knowledge-Driven Hull-Form Design in High-Speed
> Autonomous Surface Vessels**
> Rameen Sheikh, Ashok Kumar, Pavlos Loizou, Agus Hasan, Dong Trong Nguyen

---

## Overview

The agent runs an iterative search loop over a discrete set of candidate
deadrise angles `B = {0°, 2°, 4°, ..., 18°}`. At each step, the
LLM-guided policy synthesises advisory signals from three tools (T1, T2,
T3) and a hydrodynamic attitude check before selecting the next angle to
evaluate. The ORCA3D oracle (T4) returns resistance, trim, and sinkage
for the queried angle. A reflection tool (T5) updates episodic memory
after each evaluation. The loop terminates when a local minimum is
confidently bracketed under the local-confidence stopping rule, or when
the step budget is exhausted.

Four policies are available:

| Policy | Description |
|---|---|
| `weighted` | Scores every unevaluated candidate with a weighted combination of T1, T2, and T3; selects the top-ranked angle deterministically |
| `real-llm` | Sends the advisory signals to Qwen3 via the NTNU IDUN API and lets the LLM choose; falls back to `weighted` on any API failure |
| `deterministic` | Rule-based cold-start: initialises with T3 BO then alternates T3→T4→T5 |
| `llm-style` | Deterministic scaffold that internally consults T1/T2/T3 before each T4 decision |

The `pure-bo` baseline (T3 BO only, no memory or physics) used in the
evaluation studies is not a CLI policy — it is run via
`evaluation/rq1_agent_vs_baselines.py`.

---

## Tool pipeline

| Tool | Role |
|---|---|
| T1 `t1_case_retrieval` | Retrieves similar prior hull designs from the case library (semantic memory); returns a campaign prior identifying the historically favourable deadrise region |
| T2 `t2_openplaning` | Physics-based resistance estimate via the Savitsky–OpenPlaning solver; operates independently of oracle data |
| T3 `t3_bo_assistant` | Gaussian Process surrogate with GP-LCB acquisition function; provides a model-based optimisation suggestion over unevaluated candidates |
| T4 `t4_orca3d_oracle` | Queries the ORCA3D resistance lookup table; returns resistance R(β), trim τ(β), and sinkage h(β) — the ground-truth evaluation oracle |
| T5 `t5_reflection` | Generates a structured reflection after each oracle evaluation; updates episodic memory with trend and hypothesis |

---

## Installation

```bash
pip install -e ".[dev]"
```

Requires Python ≥ 3.11.

---

## Quick start

Basic run with the LLM-guided agent:

```bash
python scripts/run_agent.py \
    --deadrise-csv       data/processed/deadrise_study_clean_new.csv \
    --speed-kn           30.0 \
    --displacement-kg    3000.0 \
    --beam-m             3.5 \
    --policy             real-llm
```

With the weighted policy and early stopping:

```bash
python scripts/run_agent.py \
    --deadrise-csv       data/processed/deadrise_study_clean_new.csv \
    --speed-kn           30.0 \
    --displacement-kg    3000.0 \
    --beam-m             3.5 \
    --policy             weighted \
    --early-stop-patience 2
```

### Key CLI flags

| Flag | Default | Description |
|---|---|---|
| `--deadrise-csv` | required | ORCA3D resistance CSV |
| `--speed-kn` | required | Target speed (knots) |
| `--displacement-kg` | required | Vessel displacement (kg) |
| `--beam-m` | required | Hull beam (m) |
| `--policy` | `deterministic` | `weighted`, `real-llm`, `deterministic`, `llm-style` |
| `--max-steps` | 50 | Step budget |
| `--early-stop-patience` | off | Stop after N non-improving T4 evaluations |
| `--kappa` | 2.0 | UCB exploration weight for T3 |
| `--case-library` | — | Path to case library CSV (enables T1 memory) |
| `--lcg-m / --vcg-m / --loa-m` | — | Hull geometry parameters for T2 solver |

---

## Memory system

Passing `--case-library path/to/library.csv` enables the three-layer
memory system:

- **Semantic memory** — historical CFD campaigns loaded at startup; T1
  retrieves similar cases and constructs a campaign prior identifying the
  historically favourable deadrise region.
- **Episodic memory** — observations O_k and reflections R_k accumulated
  during the current run; compressed into a fixed-length summary injected
  into each prompt.
- **Working memory** — dynamically assembled at each step from the
  episodic summary and advisory signals; provides immediate context
  within the LLM's context window.

After each successful run, new observations are appended to the case
library automatically for use in future campaigns.

---

## Local-confidence stopping rule

The `--early-stop-patience N` flag activates a four-guard stopping rule.
All four guards must pass before the run terminates early:

1. **(G1)** At least 3 successful T4 evaluations completed.
2. **(G2)** Both immediate neighbours of the current best angle have been
   evaluated and both have strictly higher resistance (local minimum
   bracketed within the feasible set).
3. **(G3)** No improvement for N consecutive T4 evaluations.
4. **(G4)** The most-recent T3 (BO) suggestion does not point to any
   remaining unevaluated candidate.

---

## Two-stage hydrodynamic criterion

After identifying the resistance-optimal candidate β_R*, the framework
applies a two-stage criterion:

1. **Stage 1** — identify β_R* = argmin R(β).
2. **Stage 2** — check whether β_R* satisfies trim and sinkage
   tolerances (|τ| ≤ μ_τ + σ_τ and h ≤ μ_h + σ_h). If yes, recommend
   β* = β_R*. Otherwise, recommend the best feasible candidate from the
   evaluated set.

---

## Evaluation

Six research questions are evaluated in `evaluation/`:

| Script | Study |
|---|---|
| `rq1_agent_vs_baselines.py` | Agent vs. exhaustive sweep and pure BO on reference run |
| `rq2_robustness.py` | Multi-seed robustness (N=5 seeds) |
| `rq3_ablation.py` | Tool ablation — remove T1 / T2 / T3 / T5 individually |
| `rq4_prior_sensitivity.py` | Prior strength sensitivity (strong / weak / none) |
| `rq5_llm_robustness.py` | LLM temperature and prompt mode sensitivity |
| `rq6_hydrodynamic_assessment.py` | Two-stage hydrodynamic validation of final recommendation |

Shared utilities live in `evaluation/eval_utils.py`. Results are written
to `experiments/metrics/` and figures to `figs/`.

---

## Project structure

```
src/planing_hull_agent/
├── agent/          # Policies, runtime, tool registry
├── memory/         # Case library, campaign prior, campaign similarity
├── tools/          # T1–T5 tool implementations
├── data_loader.py  # CSV ingestion → SharedState
└── state.py        # SharedState, Observation, DesignConfig
evaluation/         # RQ1–RQ6 evaluation scripts
scripts/            # run_agent.py, run_benchmark.py
experiments/        # Traces (JSON) and metrics (CSV) from evaluation runs
figs/               # Output figures
data/raw/           # Raw ORCA3D and literature data
data/processed/     # Cleaned CSVs ready for ingestion
tests/              # pytest test suite
```

---

## Tests

```bash
pytest
```

---

## Environment variables (real-llm policy)

Copy `.env.example` to `.env` and fill in:

```
IDUN_BASE_URL=https://idun.hpc.ntnu.no/openai/v1
IDUN_MODEL=Qwen3-32B
IDUN_API_KEY=your-api-key-here
```

Never commit `.env` — it is gitignored.

