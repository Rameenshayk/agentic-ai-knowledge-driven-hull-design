"""
tools/schemas.py — JSON Schema–style input/output schemas for all five tools.

Each schema follows the JSON Schema `object` pattern:
  {
      "type": "object",
      "properties": { field: {"type": ...} },
      "required": [...],
  }

Standard library only; fully JSON serialisable.

Usage
-----
from planing_hull_agent.tools.schemas import TOOL_SCHEMAS
schema = TOOL_SCHEMAS["t2_savitsky"]["input"]
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# T1 — case retrieval
# ---------------------------------------------------------------------------

T1_INPUT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "deadrise_deg":  {"type": "number",           "description": "Query deadrise angle in degrees."},
        "speed_kn":      {"type": ["number", "null"], "description": "Optional target speed in knots."},
        "k":             {"type": "integer",          "description": "Number of nearest cases to return."},
        "speed_weight":  {"type": "number",           "description": "Weight for speed dimension in distance metric."},
    },
    "required": ["deadrise_deg"],
}

T1_OUTPUT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "status":    {"type": "string", "description": "'ok' or 'empty'."},
        "tool_name": {"type": "string", "description": "Always 't1_case_retrieval'."},
        "matches":   {"type": "array",  "description": "List of matching case records."},
        "query":     {"type": "object", "description": "Echo of the query parameters."},
    },
    "required": ["status", "tool_name", "matches", "query"],
}

# ---------------------------------------------------------------------------
# T2 — Savitsky physics prior
# ---------------------------------------------------------------------------

T2_INPUT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "deadrise_deg":    {"type": "number", "description": "Deadrise angle in degrees (0–30)."},
        "speed_kn":        {"type": "number", "description": "Vessel speed in knots (> 0)."},
        "displacement_kg": {"type": "number", "description": "Vessel displacement in kilograms (> 0)."},
        "beam_m":          {"type": "number", "description": "Hull beam in metres (> 0)."},
        "rho_kg_m3":       {"type": "number", "description": "Water density in kg/m³; default 1025."},
    },
    "required": ["deadrise_deg", "speed_kn", "displacement_kg", "beam_m"],
}

T2_OUTPUT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "status":             {"type": "string", "description": "'ok' or 'error'."},
        "tool_name":          {"type": "string", "description": "Always 't2_savitsky'."},
        "resistance_N":       {"type": "number", "description": "Estimated total resistance in Newtons."},
        "trim_deg":           {"type": "number", "description": "Running trim angle in degrees."},
        "beam_froude_number": {"type": "number", "description": "Beam Froude number (Cv)."},
        "wetted_area_m2":     {"type": "number", "description": "Estimated wetted area in m²."},
        "warnings":           {"type": "array",  "description": "List of warning strings."},
    },
    "required": ["status", "tool_name", "warnings"],
}

# ---------------------------------------------------------------------------
# T3 — Bayesian Optimisation assistant
# ---------------------------------------------------------------------------

T3_INPUT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "speed_kn": {"type": "number", "description": "Target speed for GP training data matching."},
        "kappa":    {"type": "number", "description": "UCB exploration-exploitation parameter."},
    },
    "required": ["speed_kn"],
}

T3_OUTPUT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "status":            {"type": "string",  "description": "'ok' or 'complete'."},
        "tool_name":         {"type": "string",  "description": "Always 't3_bo_assistant'."},
        "suggestion":        {"type": "object",  "description": "Recommended next deadrise angle."},
        "predictions":       {"type": "array",   "description": "Per-angle GP predictions sorted by acquisition score."},
        "gp_fitted":         {"type": "boolean", "description": "Whether a GP was successfully fitted."},
        "n_training_points": {"type": "integer", "description": "Number of speed-matched training observations."},
        "warnings":          {"type": "array",   "description": "List of warning strings."},
    },
    "required": ["status", "tool_name", "warnings"],
}

# ---------------------------------------------------------------------------
# T4 — ORCA3D offline simulation oracle
# ---------------------------------------------------------------------------

T4_INPUT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "deadrise_deg":  {"type": "number", "description": "Deadrise angle to query in degrees."},
        "speed_kn":      {"type": "number", "description": "Speed to query in knots."},
        "tolerance_deg": {"type": "number", "description": "Deadrise tolerance in degrees."},
        "tolerance_kn":  {"type": "number", "description": "Speed tolerance in knots."},
    },
    "required": ["deadrise_deg", "speed_kn"],
}

T4_OUTPUT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "status":       {"type": "string",           "description": "'ok' or 'not_found'."},
        "tool_name":    {"type": "string",           "description": "Always 't4_orca3d_oracle'."},
        "case_id":      {"type": "string",           "description": "Matched case identifier."},
        "source":       {"type": "string",           "description": "Data source label."},
        "deadrise_deg": {"type": "number",           "description": "Matched deadrise angle."},
        "speed_kn":     {"type": "number",           "description": "Matched speed."},
        "resistance_N": {"type": "number",           "description": "ORCA3D resistance in Newtons."},
        "trim_deg":     {"type": ["number", "null"], "description": "Running trim angle in degrees."},
        "heave_m":      {"type": ["number", "null"], "description": "Heave in metres."},
    },
    "required": ["status", "tool_name"],
}

# ---------------------------------------------------------------------------
# T5 — reflection
# ---------------------------------------------------------------------------

T5_INPUT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "action_taken": {"type": "string", "description": "Name of the tool or action just completed."},
    },
    "required": [],
}

T5_OUTPUT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "status":     {"type": "string", "description": "'ok', 'empty', or 'error'."},
        "tool_name":  {"type": "string", "description": "Always 't5_reflection'."},
        "reflection": {"type": "object", "description": "Structured reflection record."},
        "best":       {"type": "object", "description": "Best observation so far (deadrise_deg, speed_kn, resistance_N)."},
    },
    "required": ["status", "tool_name"],
}

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: dict[str, dict] = {
    "t1_case_retrieval": {
        "input":  T1_INPUT_SCHEMA,
        "output": T1_OUTPUT_SCHEMA,
    },
    "t2_savitsky": {
        "input":  T2_INPUT_SCHEMA,
        "output": T2_OUTPUT_SCHEMA,
    },
    "t3_bo_assistant": {
        "input":  T3_INPUT_SCHEMA,
        "output": T3_OUTPUT_SCHEMA,
    },
    "t4_orca3d_oracle": {
        "input":  T4_INPUT_SCHEMA,
        "output": T4_OUTPUT_SCHEMA,
    },
    "t5_reflection": {
        "input":  T5_INPUT_SCHEMA,
        "output": T5_OUTPUT_SCHEMA,
    },
}
