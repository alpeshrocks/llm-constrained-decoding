"""JSON Schema to byte-level DFA compiler, validator, and benchmark schemas."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from llm_constrained.tokenizer_vocab import DIGIT_BYTES, SAFE_STRING_BYTES

# ---------------------------------------------------------------------------
# Minimal Regex AST -> Thompson NFA -> Equivalence-Class DFA
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Node:
    pass


@dataclass(frozen=True)
class _Eps(_Node):
    pass


@dataclass(frozen=True)
class _Bytes(_Node):
    allowed: frozenset[int]


@dataclass(frozen=True)
class _Seq(_Node):
    parts: tuple[_Node, ...]


@dataclass(frozen=True)
class _Alt(_Node):
    choices: tuple[_Node, ...]


@dataclass(frozen=True)
class _Opt(_Node):
    inner: _Node


@dataclass(frozen=True)
class _Star(_Node):
    inner: _Node


@dataclass(frozen=True)
class _Plus(_Node):
    inner: _Node


def _lit(text: str) -> _Node:
    raw = text.encode("utf-8")
    if not raw:
        return _Eps()
    return _Seq(tuple(_Bytes(frozenset((b,))) for b in raw))


def _repeat(node: _Node, lo: int, hi: int | None) -> _Node:
    parts: list[_Node] = [node] * lo
    if hi is None:
        parts.append(_Star(node))
    else:
        for _ in range(hi - lo):
            parts.append(_Opt(node))
    if not parts:
        return _Eps()
    if len(parts) == 1:
        return parts[0]
    return _Seq(tuple(parts))


def _json_scalar_literal(value: Any) -> _Node:
    return _lit(json.dumps(value, ensure_ascii=True, separators=(",", ":")))


def _schema_to_node(schema: dict[str, Any]) -> _Node:
    if "const" in schema:
        return _json_scalar_literal(schema["const"])

    if "enum" in schema:
        choices = tuple(_json_scalar_literal(v) for v in schema["enum"])
        if not choices:
            raise ValueError("enum schema must be non-empty")
        return choices[0] if len(choices) == 1 else _Alt(choices)

    if "anyOf" in schema:
        variants = tuple(_schema_to_node(sub) for sub in schema["anyOf"])
        if not variants:
            raise ValueError("anyOf schema must be non-empty")
        return variants[0] if len(variants) == 1 else _Alt(variants)

    stype = schema.get("type")
    if stype == "string":
        safe = _Bytes(SAFE_STRING_BYTES)
        min_len = int(schema.get("minLength", 0))
        max_len_raw = schema.get("maxLength")
        max_len = int(max_len_raw) if max_len_raw is not None else None
        if max_len is not None and max_len < min_len:
            raise ValueError("maxLength must be >= minLength")
        body = _repeat(safe, min_len, max_len)
        return _Seq((_lit('"'), body, _lit('"')))

    if stype == "integer":
        digits = _Bytes(DIGIT_BYTES)
        nonzero = _Bytes(DIGIT_BYTES - {ord("0")})
        positive = _Seq((nonzero, _Star(digits)))
        unsigned = _Alt((_lit("0"), positive))
        allow_neg = schema.get("minimum") is None or float(schema["minimum"]) < 0
        if allow_neg:
            return _Seq((_Opt(_lit("-")), unsigned))
        return unsigned

    if stype == "number":
        digits = _Bytes(DIGIT_BYTES)
        nonzero = _Bytes(DIGIT_BYTES - {ord("0")})
        positive = _Seq((nonzero, _Star(digits)))
        unsigned = _Alt((_lit("0"), positive))
        frac = _Opt(_Seq((_lit("."), _Plus(digits))))
        allow_neg = schema.get("minimum") is None or float(schema["minimum"]) < 0
        if allow_neg:
            return _Seq((_Opt(_lit("-")), unsigned, frac))
        return _Seq((unsigned, frac))

    if stype == "boolean":
        return _Alt((_lit("true"), _lit("false")))

    if stype == "null":
        return _lit("null")

    if stype == "array":
        items_schema = schema.get("items")
        if not isinstance(items_schema, dict):
            raise ValueError("array schema requires dict 'items'")
        item_node = _schema_to_node(items_schema)
        min_items = int(schema.get("minItems", 0))
        max_items_raw = schema.get("maxItems")
        max_items = int(max_items_raw) if max_items_raw is not None else None
        if max_items is not None and max_items < min_items:
            raise ValueError("maxItems must be >= minItems")
        sep_item = _Seq((_lit(", "), item_node))
        if min_items == 0:
            if max_items == 0:
                return _lit("[]")
            tail_max = None if max_items is None else max_items - 1
            nonempty = _Seq((item_node, _repeat(sep_item, 0, tail_max)))
            return _Seq((_lit("["), _Opt(nonempty), _lit("]")))
        tail_min = min_items - 1
        tail_max = None if max_items is None else max_items - 1
        return _Seq((_lit("["), item_node, _repeat(sep_item, tail_min, tail_max), _lit("]")))

    if stype == "object":
        props = schema.get("properties")
        if not isinstance(props, dict) or not props:
            return _lit("{}")
        required = set(schema.get("required", ()))
        keys = list(props.keys())

        # Canonical property order makes syntax delimiters deterministic.
        # Support optional keys cleanly while keeping exact JSON comma placement.
        all_required = all(k in required for k in keys)
        if all_required:
            parts: list[_Node] = [_lit("{")]
            for idx, key in enumerate(keys):
                if idx > 0:
                    parts.append(_lit(", "))
                key_lit = json.dumps(key, ensure_ascii=True)
                parts.append(_lit(f"{key_lit}: "))
                parts.append(_schema_to_node(props[key]))
            parts.append(_lit("}"))
            return _Seq(tuple(parts))

        # General case with optional keys: track whether a prior key was emitted.
        # Build explicit choices only when optional count is small (<= 6).
        opt_keys = [k for k in keys if k not in required]
        if len(opt_keys) > 6:
            raise ValueError("object schema supports at most 6 optional properties")
        variants_list: list[_Node] = []
        n_opt = len(opt_keys)
        for mask in range(1 << n_opt):
            included_opt = {opt_keys[i] for i in range(n_opt) if (mask >> i) & 1}
            chosen = [k for k in keys if k in required or k in included_opt]
            if not chosen:
                variants_list.append(_lit("{}"))
                continue
            parts = [_lit("{")]
            for idx, key in enumerate(chosen):
                if idx > 0:
                    parts.append(_lit(", "))
                key_lit = json.dumps(key, ensure_ascii=True)
                parts.append(_lit(f"{key_lit}: "))
                parts.append(_schema_to_node(props[key]))
            parts.append(_lit("}"))
            variants_list.append(_Seq(tuple(parts)))
        return variants_list[0] if len(variants_list) == 1 else _Alt(tuple(variants_list))

    raise ValueError(f"Unsupported JSON Schema construct: {schema!r}")


class _NFABuilder:
    def __init__(self) -> None:
        self.eps: list[list[int]] = []
        self.trans: list[list[tuple[frozenset[int], int]]] = []

    def new_state(self) -> int:
        sid = len(self.eps)
        self.eps.append([])
        self.trans.append([])
        return sid

    def build(self, node: _Node) -> tuple[int, int]:
        if isinstance(node, _Eps):
            s = self.new_state()
            return s, s
        if isinstance(node, _Bytes):
            s = self.new_state()
            t = self.new_state()
            self.trans[s].append((node.allowed, t))
            return s, t
        if isinstance(node, _Seq):
            if not node.parts:
                s = self.new_state()
                return s, s
            start, end = self.build(node.parts[0])
            for part in node.parts[1:]:
                p_start, p_end = self.build(part)
                self.eps[end].append(p_start)
                end = p_end
            return start, end
        if isinstance(node, _Alt):
            start = self.new_state()
            end = self.new_state()
            for ch in node.choices:
                c_start, c_end = self.build(ch)
                self.eps[start].append(c_start)
                self.eps[c_end].append(end)
            return start, end
        if isinstance(node, _Opt):
            start = self.new_state()
            end = self.new_state()
            i_start, i_end = self.build(node.inner)
            self.eps[start].append(i_start)
            self.eps[start].append(end)
            self.eps[i_end].append(end)
            return start, end
        if isinstance(node, _Star):
            start = self.new_state()
            end = self.new_state()
            i_start, i_end = self.build(node.inner)
            self.eps[start].append(i_start)
            self.eps[start].append(end)
            self.eps[i_end].append(i_start)
            self.eps[i_end].append(end)
            return start, end
        if isinstance(node, _Plus):
            start = self.new_state()
            end = self.new_state()
            i_start, i_end = self.build(node.inner)
            self.eps[start].append(i_start)
            self.eps[i_end].append(i_start)
            self.eps[i_end].append(end)
            return start, end
        raise TypeError(f"Unknown AST node: {type(node)!r}")


@dataclass(frozen=True)
class CompiledGrammar:
    """Byte-level deterministic finite automaton compiled from a JSON Schema."""

    name: str
    schema: dict[str, Any]
    start_state: int
    accept_states: frozenset[int]
    transitions: tuple[tuple[int, ...], ...]
    allowed_first_bytes: tuple[tuple[int, ...], ...] = field(init=False)
    free_string_states: frozenset[int] = field(init=False)
    free_digit_states: frozenset[int] = field(init=False)
    deterministic_prefixes: tuple[bytes, ...] = field(init=False)
    reachable_first_bytes: frozenset[int] = field(init=False)

    def __post_init__(self) -> None:
        allowed_first: list[tuple[int, ...]] = []
        free_str: set[int] = set()
        free_dig: set[int] = set()
        global_first: set[int] = set()

        for sid, row in enumerate(self.transitions):
            valid = tuple(b for b in range(256) if row[b] >= 0)
            allowed_first.append(valid)
            global_first.update(valid)
            if all(row[b] == sid for b in SAFE_STRING_BYTES):
                free_str.add(sid)
            if all(row[b] == sid for b in DIGIT_BYTES):
                free_dig.add(sid)

        # Precompute exact maximal single-path forced prefix from each state.
        prefixes: list[bytes] = []
        for sid in range(len(self.transitions)):
            if sid in self.accept_states:
                prefixes.append(b"")
                continue
            buf = bytearray()
            cur = sid
            visited: set[int] = {cur}
            while cur not in self.accept_states:
                valid = allowed_first[cur]
                if len(valid) != 1:
                    break
                b = valid[0]
                nxt = self.transitions[cur][b]
                if nxt < 0 or nxt in visited:
                    break
                buf.append(b)
                cur = nxt
                visited.add(cur)
            prefixes.append(bytes(buf))

        object.__setattr__(self, "allowed_first_bytes", tuple(allowed_first))
        object.__setattr__(self, "free_string_states", frozenset(free_str))
        object.__setattr__(self, "free_digit_states", frozenset(free_dig))
        object.__setattr__(self, "deterministic_prefixes", tuple(prefixes))
        object.__setattr__(self, "reachable_first_bytes", frozenset(global_first))

    @property
    def num_states(self) -> int:
        return len(self.transitions)

    def advance_byte(self, state: int, byte_val: int) -> int:
        if state < 0:
            return -1
        return self.transitions[state][byte_val]

    def advance_bytes(self, state: int, data: bytes) -> int:
        cur = state
        trans = self.transitions
        for b in data:
            if cur < 0:
                return -1
            cur = trans[cur][b]
        return cur

    def is_accepting(self, state: int) -> bool:
        return state in self.accept_states

    def deterministic_prefix(self, state: int) -> bytes:
        if state < 0:
            return b""
        return self.deterministic_prefixes[state]


def _epsilon_closure(states: set[int], eps: list[list[int]]) -> frozenset[int]:
    stack = list(states)
    closure = set(states)
    while stack:
        cur = stack.pop()
        for nxt in eps[cur]:
            if nxt not in closure:
                closure.add(nxt)
                stack.append(nxt)
    return frozenset(closure)


def compile_json_schema(schema: dict[str, Any], name: str = "schema") -> CompiledGrammar:
    """Compile a JSON Schema subset into an exact byte-level ``CompiledGrammar``."""
    node = _schema_to_node(schema)
    builder = _NFABuilder()
    nfa_start, nfa_accept = builder.build(node)

    # Partition byte alphabet 0..255 into equivalence classes (minterms).
    byte_to_sig: list[list[int]] = [[] for _ in range(256)]
    class_idx = 0
    for state_trans in builder.trans:
        for charset, _dst in state_trans:
            for b in charset:
                byte_to_sig[b].append(class_idx)
            class_idx += 1

    sig_to_minterm: dict[tuple[int, ...], int] = {}
    minterm_rep: list[int] = []
    byte_to_minterm: list[int] = [0] * 256
    for b in range(256):
        sig = tuple(byte_to_sig[b])
        if not sig:
            byte_to_minterm[b] = -1
            continue
        mid = sig_to_minterm.get(sig)
        if mid is None:
            mid = len(minterm_rep)
            sig_to_minterm[sig] = mid
            minterm_rep.append(b)
        byte_to_minterm[b] = mid

    num_minterms = len(minterm_rep)
    # Precompute NFA transitions indexed by (nfa_state, minterm).
    nfa_by_minterm: list[list[list[int]]] = [
        [[] for _ in range(num_minterms)] for _ in range(len(builder.eps))
    ]
    for s, state_trans in enumerate(builder.trans):
        for charset, dst in state_trans:
            seen_mt: set[int] = set()
            for b in charset:
                mt = byte_to_minterm[b]
                if mt >= 0 and mt not in seen_mt:
                    seen_mt.add(mt)
                    nfa_by_minterm[s][mt].append(dst)

    # Subset construction over minterms.
    start_set = _epsilon_closure({nfa_start}, builder.eps)
    state_map: dict[frozenset[int], int] = {start_set: 0}
    queue: deque[frozenset[int]] = deque([start_set])
    dfa_minterm_trans: list[list[int]] = []
    accept_states: set[int] = set()

    while queue:
        cur_set = queue.popleft()
        cur_id = state_map[cur_set]
        if nfa_accept in cur_set:
            accept_states.add(cur_id)
        row = [-1] * num_minterms
        for mt in range(num_minterms):
            move: set[int] = set()
            for nfa_s in cur_set:
                targets = nfa_by_minterm[nfa_s][mt]
                if targets:
                    move.update(targets)
            if not move:
                continue
            nxt_set = _epsilon_closure(move, builder.eps)
            nxt_id = state_map.get(nxt_set)
            if nxt_id is None:
                nxt_id = len(state_map)
                state_map[nxt_set] = nxt_id
                queue.append(nxt_set)
            row[mt] = nxt_id
        dfa_minterm_trans.append(row)

    # Expand minterm transition table into direct 256-byte lookup tuples.
    byte_transitions: list[tuple[int, ...]] = []
    for row in dfa_minterm_trans:
        expanded = [-1] * 256
        for b in range(256):
            mt = byte_to_minterm[b]
            if mt >= 0:
                expanded[b] = row[mt]
        byte_transitions.append(tuple(expanded))

    return CompiledGrammar(
        name=name,
        schema=schema,
        start_state=0,
        accept_states=frozenset(accept_states),
        transitions=tuple(byte_transitions),
    )


# ---------------------------------------------------------------------------
# Pure-Python JSON Schema Validator (zero extra dependencies)
# ---------------------------------------------------------------------------


def validate_instance(
    instance: Any, schema: dict[str, Any], path: str = "$"
) -> tuple[bool, str | None]:
    """Validate a decoded Python object against the supported JSON Schema subset."""
    if "const" in schema:
        expected = schema["const"]
        if type(instance) is not type(expected) or instance != expected:
            return False, f"{path}: expected const {expected!r}, got {instance!r}"
        return True, None

    if "enum" in schema:
        matched = any(type(instance) is type(v) and instance == v for v in schema["enum"])
        if not matched:
            return False, f"{path}: {instance!r} not in enum {schema['enum']!r}"
        return True, None

    if "anyOf" in schema:
        for sub in schema["anyOf"]:
            ok, _err = validate_instance(instance, sub, path)
            if ok:
                return True, None
        return False, f"{path}: {instance!r} matched no anyOf branch"

    stype = schema.get("type")
    if stype == "string":
        if not isinstance(instance, str):
            return False, f"{path}: expected string, got {type(instance).__name__}"
        min_len = schema.get("minLength")
        if min_len is not None and len(instance) < int(min_len):
            return False, f"{path}: string length {len(instance)} < minLength {min_len}"
        max_len = schema.get("maxLength")
        if max_len is not None and len(instance) > int(max_len):
            return False, f"{path}: string length {len(instance)} > maxLength {max_len}"
        return True, None

    if stype == "integer":
        if isinstance(instance, bool) or not isinstance(instance, int):
            return False, f"{path}: expected integer, got {type(instance).__name__}"
        minimum = schema.get("minimum")
        if minimum is not None and instance < minimum:
            return False, f"{path}: {instance} < minimum {minimum}"
        return True, None

    if stype == "number":
        if isinstance(instance, bool) or not isinstance(instance, (int, float)):
            return False, f"{path}: expected number, got {type(instance).__name__}"
        minimum = schema.get("minimum")
        if minimum is not None and instance < minimum:
            return False, f"{path}: {instance} < minimum {minimum}"
        return True, None

    if stype == "boolean":
        if not isinstance(instance, bool):
            return False, f"{path}: expected boolean, got {type(instance).__name__}"
        return True, None

    if stype == "null":
        if instance is not None:
            return False, f"{path}: expected null, got {type(instance).__name__}"
        return True, None

    if stype == "array":
        if not isinstance(instance, list):
            return False, f"{path}: expected array, got {type(instance).__name__}"
        min_items = schema.get("minItems")
        if min_items is not None and len(instance) < int(min_items):
            return False, f"{path}: array length {len(instance)} < minItems {min_items}"
        max_items = schema.get("maxItems")
        if max_items is not None and len(instance) > int(max_items):
            return False, f"{path}: array length {len(instance)} > maxItems {max_items}"
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for idx, item in enumerate(instance):
                ok, err = validate_instance(item, items_schema, f"{path}[{idx}]")
                if not ok:
                    return False, err
        return True, None

    if stype == "object":
        if not isinstance(instance, dict):
            return False, f"{path}: expected object, got {type(instance).__name__}"
        props = schema.get("properties", {})
        required = schema.get("required", ())
        for key in required:
            if key not in instance:
                return False, f"{path}: missing required key {key!r}"
        if schema.get("additionalProperties") is False:
            extras = [k for k in instance if k not in props]
            if extras:
                return False, f"{path}: unexpected keys {extras!r}"
        for key, val in instance.items():
            if key in props:
                ok, err = validate_instance(val, props[key], f"{path}.{key}")
                if not ok:
                    return False, err
        return True, None

    return False, f"{path}: unsupported schema {schema!r}"


# ---------------------------------------------------------------------------
# Six Realistic Tool-Call & Structured-Output Schemas
# ---------------------------------------------------------------------------

BENCHMARK_SCHEMAS: dict[str, dict[str, Any]] = {
    "refund_tool_call": {
        "type": "object",
        "additionalProperties": False,
        "required": ["tool", "args"],
        "properties": {
            "tool": {"const": "refund_invoice"},
            "args": {
                "type": "object",
                "additionalProperties": False,
                "required": ["invoice_id", "amount_usd", "reason", "notify_customer"],
                "properties": {
                    "invoice_id": {"type": "string", "minLength": 1, "maxLength": 12},
                    "amount_usd": {"type": "number", "minimum": 0},
                    "reason": {
                        "enum": ["duplicate_charge", "damaged_item", "cancelled_order", "other"]
                    },
                    "notify_customer": {"type": "boolean"},
                },
            },
        },
    },
    "sql_query_tool": {
        "type": "object",
        "additionalProperties": False,
        "required": ["tool", "database", "read_only", "limit", "query", "timeout_ms"],
        "properties": {
            "tool": {"const": "execute_sql"},
            "database": {"enum": ["analytics", "billing", "support"]},
            "read_only": {"type": "boolean"},
            "limit": {"type": "integer", "minimum": 0},
            "query": {"type": "string", "minLength": 1, "maxLength": 24},
            "timeout_ms": {"type": "integer", "minimum": 0},
        },
    },
    "ticket_router": {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "ticket_id",
            "severity",
            "category",
            "requires_escalation",
            "assignee",
            "note",
        ],
        "properties": {
            "ticket_id": {"type": "string", "minLength": 1, "maxLength": 10},
            "severity": {"enum": ["low", "medium", "high", "critical"]},
            "category": {"enum": ["billing", "outage", "access", "feature"]},
            "requires_escalation": {"type": "boolean"},
            "assignee": {"type": "string", "minLength": 1, "maxLength": 10},
            "note": {
                "anyOf": [{"type": "string", "minLength": 1, "maxLength": 16}, {"type": "null"}]
            },
        },
    },
    "user_profile_nested": {
        "type": "object",
        "additionalProperties": False,
        "required": ["user", "address", "preferences"],
        "properties": {
            "user": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "email", "age", "active"],
                "properties": {
                    "name": {"type": "string", "minLength": 1, "maxLength": 12},
                    "email": {"type": "string", "minLength": 3, "maxLength": 16},
                    "age": {"type": "integer", "minimum": 0},
                    "active": {"type": "boolean"},
                },
            },
            "address": {
                "type": "object",
                "additionalProperties": False,
                "required": ["city", "country", "postal_code"],
                "properties": {
                    "city": {"type": "string", "minLength": 1, "maxLength": 12},
                    "country": {"enum": ["US", "GB", "DE", "JP"]},
                    "postal_code": {"type": "string", "minLength": 3, "maxLength": 8},
                },
            },
            "preferences": {
                "type": "object",
                "additionalProperties": False,
                "required": ["newsletter", "theme"],
                "properties": {
                    "newsletter": {"type": "boolean"},
                    "theme": {"enum": ["light", "dark", "system"]},
                },
            },
        },
    },
    "order_items_array": {
        "type": "object",
        "additionalProperties": False,
        "required": ["order_id", "currency", "items", "paid"],
        "properties": {
            "order_id": {"type": "string", "minLength": 1, "maxLength": 10},
            "currency": {"enum": ["USD", "EUR", "GBP"]},
            "items": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["sku", "qty", "unit_price"],
                    "properties": {
                        "sku": {"type": "string", "minLength": 1, "maxLength": 8},
                        "qty": {"type": "integer", "minimum": 0},
                        "unit_price": {"type": "number", "minimum": 0},
                    },
                },
            },
            "paid": {"type": "boolean"},
        },
    },
    "tool_dispatch_enum": {
        "type": "object",
        "additionalProperties": False,
        "required": ["tool_name", "request_id", "priority", "dry_run", "payload"],
        "properties": {
            "tool_name": {"enum": ["search_docs", "get_weather", "send_email"]},
            "request_id": {"type": "string", "minLength": 1, "maxLength": 10},
            "priority": {"type": "integer", "minimum": 0},
            "dry_run": {"type": "boolean"},
            "payload": {
                "type": "object",
                "additionalProperties": False,
                "required": ["query", "max_results"],
                "properties": {
                    "query": {"type": "string", "minLength": 1, "maxLength": 16},
                    "max_results": {"type": "integer", "minimum": 0},
                },
            },
        },
    },
}

# Canonical sample instances used to compare greedy token count vs jump-forward passes.
SAMPLE_INSTANCES: dict[str, dict[str, Any]] = {
    "refund_tool_call": {
        "tool": "refund_invoice",
        "args": {
            "invoice_id": "INV-2026",
            "amount_usd": 49.50,
            "reason": "duplicate_charge",
            "notify_customer": True,
        },
    },
    "sql_query_tool": {
        "tool": "execute_sql",
        "database": "analytics",
        "read_only": True,
        "limit": 100,
        "query": "SELECT id FROM events",
        "timeout_ms": 2500,
    },
    "ticket_router": {
        "ticket_id": "TKT-9012",
        "severity": "high",
        "category": "outage",
        "requires_escalation": True,
        "assignee": "oncall",
        "note": "api latency",
    },
    "user_profile_nested": {
        "user": {
            "name": "Maya Chen",
            "email": "maya@acme.io",
            "age": 31,
            "active": True,
        },
        "address": {
            "city": "Austin",
            "country": "US",
            "postal_code": "78701",
        },
        "preferences": {
            "newsletter": False,
            "theme": "dark",
        },
    },
    "order_items_array": {
        "order_id": "ORD-4410",
        "currency": "USD",
        "items": [
            {"sku": "SKU-10", "qty": 2, "unit_price": 19.95},
            {"sku": "SKU-25", "qty": 1, "unit_price": 9.99},
        ],
        "paid": True,
    },
    "tool_dispatch_enum": {
        "tool_name": "search_docs",
        "request_id": "REQ-551",
        "priority": 1,
        "dry_run": False,
        "payload": {
            "query": "bitmask kernel",
            "max_results": 10,
        },
    },
}
