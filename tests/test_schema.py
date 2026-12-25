"""Tests for JSON Schema compilation, DFA transitions, and validator."""

from __future__ import annotations

import json

from llm_constrained.schema import (
    BENCHMARK_SCHEMAS,
    SAMPLE_INSTANCES,
    compile_json_schema,
    validate_instance,
)


def _accepts_text(schema: dict[str, object], text: str) -> bool:
    grammar = compile_json_schema(schema)
    state = grammar.advance_bytes(grammar.start_state, text.encode("utf-8"))
    return grammar.is_accepting(state)


def test_all_benchmark_schemas_accept_canonical_instances() -> None:
    for name, schema in BENCHMARK_SCHEMAS.items():
        instance = SAMPLE_INSTANCES[name]
        ok, err = validate_instance(instance, schema)
        assert ok, f"{name} validator rejected sample: {err}"
        payload = json.dumps(instance, ensure_ascii=True, separators=(", ", ": "))
        assert _accepts_text(schema, payload), f"{name} DFA rejected canonical JSON: {payload}"


def test_scalar_and_nullable_schemas() -> None:
    assert _accepts_text({"type": "boolean"}, "true")
    assert _accepts_text({"type": "boolean"}, "false")
    assert not _accepts_text({"type": "boolean"}, "null")

    assert _accepts_text({"type": "null"}, "null")
    assert _accepts_text({"type": "integer"}, "0")
    assert _accepts_text({"type": "integer"}, "-42")
    assert not _accepts_text({"type": "integer"}, "01")
    assert not _accepts_text({"type": "integer"}, "1.5")

    assert _accepts_text({"type": "number"}, "3.14")
    assert _accepts_text({"type": "number"}, "-0.5")
    assert _accepts_text({"type": "number"}, "7")

    nullable = {"anyOf": [{"type": "string", "minLength": 1, "maxLength": 5}, {"type": "null"}]}
    assert _accepts_text(nullable, '"hi"')
    assert _accepts_text(nullable, "null")
    assert not _accepts_text(nullable, '""')
    assert not _accepts_text(nullable, '"abcdef"')


def test_optional_properties_and_arrays() -> None:
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["id"],
        "properties": {
            "id": {"type": "integer", "minimum": 0},
            "tag": {"type": "string", "maxLength": 6},
        },
    }
    assert _accepts_text(schema, '{"id": 1}')
    assert _accepts_text(schema, '{"id": 1, "tag": "ok"}')
    assert not _accepts_text(schema, '{"tag": "ok"}')

    arr_schema = {
        "type": "array",
        "items": {"type": "integer", "minimum": 0},
        "minItems": 0,
        "maxItems": 2,
    }
    assert _accepts_text(arr_schema, "[]")
    assert _accepts_text(arr_schema, "[1]")
    assert _accepts_text(arr_schema, "[1, 2]")
    assert not _accepts_text(arr_schema, "[1, 2, 3]")


def test_deterministic_prefix_extraction() -> None:
    grammar = compile_json_schema(BENCHMARK_SCHEMAS["refund_tool_call"], name="refund")
    prefix = grammar.deterministic_prefix(grammar.start_state)
    assert prefix == b'{"tool": "refund_invoice", "args": {"invoice_id": "'


def test_validator_rejects_bad_types() -> None:
    schema = BENCHMARK_SCHEMAS["sql_query_tool"]
    ok, err = validate_instance({"tool": "drop_db"}, schema)
    assert not ok
    assert err is not None
    # bool must not pass as integer
    bad_bool = {
        "tool": "execute_sql",
        "database": "analytics",
        "read_only": True,
        "limit": True,
        "query": "SELECT 1",
        "timeout_ms": 100,
    }
    ok2, _ = validate_instance(bad_bool, schema)
    assert not ok2
