"""
tests/test_schemas.py — unit tests for tools/schemas.py.

No LLM or ollama calls; no CSV files; standard library only.
"""

import json

import pytest

from planing_hull_agent.tools.schemas import (
    TOOL_SCHEMAS,
    T1_INPUT_SCHEMA,
    T1_OUTPUT_SCHEMA,
    T2_INPUT_SCHEMA,
    T2_OUTPUT_SCHEMA,
    T3_INPUT_SCHEMA,
    T3_OUTPUT_SCHEMA,
    T4_INPUT_SCHEMA,
    T4_OUTPUT_SCHEMA,
    T5_INPUT_SCHEMA,
    T5_OUTPUT_SCHEMA,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_ALL_SCHEMAS = [
    ("T1_INPUT",  T1_INPUT_SCHEMA),
    ("T1_OUTPUT", T1_OUTPUT_SCHEMA),
    ("T2_INPUT",  T2_INPUT_SCHEMA),
    ("T2_OUTPUT", T2_OUTPUT_SCHEMA),
    ("T3_INPUT",  T3_INPUT_SCHEMA),
    ("T3_OUTPUT", T3_OUTPUT_SCHEMA),
    ("T4_INPUT",  T4_INPUT_SCHEMA),
    ("T4_OUTPUT", T4_OUTPUT_SCHEMA),
    ("T5_INPUT",  T5_INPUT_SCHEMA),
    ("T5_OUTPUT", T5_OUTPUT_SCHEMA),
]

_ALL_TOOL_NAMES = [
    "t1_case_retrieval",
    "t2_savitsky",
    "t3_bo_assistant",
    "t4_orca3d_oracle",
    "t5_reflection",
]


# ---------------------------------------------------------------------------
# Basic structure — every schema
# ---------------------------------------------------------------------------

class TestSchemaStructure:
    @pytest.mark.parametrize("name,schema", _ALL_SCHEMAS)
    def test_is_dict(self, name, schema):
        assert isinstance(schema, dict), f"{name} must be a dict"

    @pytest.mark.parametrize("name,schema", _ALL_SCHEMAS)
    def test_type_is_object(self, name, schema):
        assert schema.get("type") == "object", f"{name} must have type='object'"

    @pytest.mark.parametrize("name,schema", _ALL_SCHEMAS)
    def test_has_properties(self, name, schema):
        assert "properties" in schema, f"{name} must have 'properties'"
        assert isinstance(schema["properties"], dict)

    @pytest.mark.parametrize("name,schema", _ALL_SCHEMAS)
    def test_has_required(self, name, schema):
        assert "required" in schema, f"{name} must have 'required'"
        assert isinstance(schema["required"], list)

    @pytest.mark.parametrize("name,schema", _ALL_SCHEMAS)
    def test_required_fields_exist_in_properties(self, name, schema):
        props = schema["properties"]
        for field in schema["required"]:
            assert field in props, (
                f"{name}: required field '{field}' not in properties"
            )

    @pytest.mark.parametrize("name,schema", _ALL_SCHEMAS)
    def test_no_duplicate_required_fields(self, name, schema):
        required = schema["required"]
        assert len(required) == len(set(required)), (
            f"{name}: duplicate entries in 'required'"
        )

    @pytest.mark.parametrize("name,schema", _ALL_SCHEMAS)
    def test_json_serialisable(self, name, schema):
        serialised = json.dumps(schema)
        assert isinstance(serialised, str)

    @pytest.mark.parametrize("name,schema", _ALL_SCHEMAS)
    def test_properties_each_have_type(self, name, schema):
        for field, spec in schema["properties"].items():
            assert "type" in spec, (
                f"{name}: property '{field}' has no 'type'"
            )


# ---------------------------------------------------------------------------
# TOOL_SCHEMAS registry
# ---------------------------------------------------------------------------

class TestToolSchemasRegistry:
    def test_is_dict(self):
        assert isinstance(TOOL_SCHEMAS, dict)

    def test_contains_exactly_five_tools(self):
        assert len(TOOL_SCHEMAS) == 5

    @pytest.mark.parametrize("tool_name", _ALL_TOOL_NAMES)
    def test_tool_name_present(self, tool_name):
        assert tool_name in TOOL_SCHEMAS

    @pytest.mark.parametrize("tool_name", _ALL_TOOL_NAMES)
    def test_each_entry_has_input_key(self, tool_name):
        assert "input" in TOOL_SCHEMAS[tool_name]

    @pytest.mark.parametrize("tool_name", _ALL_TOOL_NAMES)
    def test_each_entry_has_output_key(self, tool_name):
        assert "output" in TOOL_SCHEMAS[tool_name]

    @pytest.mark.parametrize("tool_name", _ALL_TOOL_NAMES)
    def test_input_is_dict(self, tool_name):
        assert isinstance(TOOL_SCHEMAS[tool_name]["input"], dict)

    @pytest.mark.parametrize("tool_name", _ALL_TOOL_NAMES)
    def test_output_is_dict(self, tool_name):
        assert isinstance(TOOL_SCHEMAS[tool_name]["output"], dict)

    def test_registry_is_json_serialisable(self):
        serialised = json.dumps(TOOL_SCHEMAS)
        assert isinstance(serialised, str)


# ---------------------------------------------------------------------------
# Registry references correct schema objects
# ---------------------------------------------------------------------------

class TestRegistryReferences:
    def test_t1_input_reference(self):
        assert TOOL_SCHEMAS["t1_case_retrieval"]["input"] is T1_INPUT_SCHEMA

    def test_t1_output_reference(self):
        assert TOOL_SCHEMAS["t1_case_retrieval"]["output"] is T1_OUTPUT_SCHEMA

    def test_t2_input_reference(self):
        assert TOOL_SCHEMAS["t2_savitsky"]["input"] is T2_INPUT_SCHEMA

    def test_t2_output_reference(self):
        assert TOOL_SCHEMAS["t2_savitsky"]["output"] is T2_OUTPUT_SCHEMA

    def test_t3_input_reference(self):
        assert TOOL_SCHEMAS["t3_bo_assistant"]["input"] is T3_INPUT_SCHEMA

    def test_t3_output_reference(self):
        assert TOOL_SCHEMAS["t3_bo_assistant"]["output"] is T3_OUTPUT_SCHEMA

    def test_t4_input_reference(self):
        assert TOOL_SCHEMAS["t4_orca3d_oracle"]["input"] is T4_INPUT_SCHEMA

    def test_t4_output_reference(self):
        assert TOOL_SCHEMAS["t4_orca3d_oracle"]["output"] is T4_OUTPUT_SCHEMA

    def test_t5_input_reference(self):
        assert TOOL_SCHEMAS["t5_reflection"]["input"] is T5_INPUT_SCHEMA

    def test_t5_output_reference(self):
        assert TOOL_SCHEMAS["t5_reflection"]["output"] is T5_OUTPUT_SCHEMA


# ---------------------------------------------------------------------------
# Per-tool required fields spot-checks
# ---------------------------------------------------------------------------

class TestT1Schema:
    def test_input_required_contains_deadrise_deg(self):
        assert "deadrise_deg" in T1_INPUT_SCHEMA["required"]

    def test_output_required_contains_status(self):
        assert "status" in T1_OUTPUT_SCHEMA["required"]

    def test_output_required_contains_tool_name(self):
        assert "tool_name" in T1_OUTPUT_SCHEMA["required"]

    def test_output_required_contains_matches(self):
        assert "matches" in T1_OUTPUT_SCHEMA["required"]

    def test_output_required_contains_query(self):
        assert "query" in T1_OUTPUT_SCHEMA["required"]

    def test_output_properties_has_matches_as_array(self):
        assert T1_OUTPUT_SCHEMA["properties"]["matches"]["type"] == "array"


class TestT2Schema:
    def test_input_required_contains_four_fields(self):
        required = T2_INPUT_SCHEMA["required"]
        for field in ["deadrise_deg", "speed_kn", "displacement_kg", "beam_m"]:
            assert field in required

    def test_input_rho_not_required(self):
        assert "rho_kg_m3" not in T2_INPUT_SCHEMA["required"]

    def test_output_properties_has_resistance_N(self):
        assert "resistance_N" in T2_OUTPUT_SCHEMA["properties"]

    def test_output_properties_has_warnings_as_array(self):
        assert T2_OUTPUT_SCHEMA["properties"]["warnings"]["type"] == "array"

    def test_output_required_contains_warnings(self):
        assert "warnings" in T2_OUTPUT_SCHEMA["required"]


class TestT3Schema:
    def test_input_required_contains_speed_kn(self):
        assert "speed_kn" in T3_INPUT_SCHEMA["required"]

    def test_input_kappa_not_required(self):
        assert "kappa" not in T3_INPUT_SCHEMA["required"]

    def test_output_properties_has_gp_fitted_boolean(self):
        assert T3_OUTPUT_SCHEMA["properties"]["gp_fitted"]["type"] == "boolean"

    def test_output_properties_has_predictions_as_array(self):
        assert T3_OUTPUT_SCHEMA["properties"]["predictions"]["type"] == "array"

    def test_output_properties_has_n_training_points_integer(self):
        assert T3_OUTPUT_SCHEMA["properties"]["n_training_points"]["type"] == "integer"


class TestT4Schema:
    def test_input_required_contains_deadrise_and_speed(self):
        assert "deadrise_deg" in T4_INPUT_SCHEMA["required"]
        assert "speed_kn" in T4_INPUT_SCHEMA["required"]

    def test_input_tolerances_not_required(self):
        assert "tolerance_deg" not in T4_INPUT_SCHEMA["required"]
        assert "tolerance_kn" not in T4_INPUT_SCHEMA["required"]

    def test_output_properties_has_resistance_N(self):
        assert "resistance_N" in T4_OUTPUT_SCHEMA["properties"]

    def test_output_properties_has_heave_m(self):
        assert "heave_m" in T4_OUTPUT_SCHEMA["properties"]

    def test_output_properties_no_raw_heave(self):
        assert "heave" not in T4_OUTPUT_SCHEMA["properties"]

    def test_output_properties_no_raw_resistance(self):
        assert "resistance" not in T4_OUTPUT_SCHEMA["properties"]


class TestT5Schema:
    def test_input_required_is_empty(self):
        assert T5_INPUT_SCHEMA["required"] == []

    def test_output_properties_has_best_not_best_observation(self):
        props = T5_OUTPUT_SCHEMA["properties"]
        assert "best" in props
        assert "best_observation" not in props

    def test_output_required_contains_status(self):
        assert "status" in T5_OUTPUT_SCHEMA["required"]

    def test_output_required_contains_tool_name(self):
        assert "tool_name" in T5_OUTPUT_SCHEMA["required"]
