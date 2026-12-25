"""Exact equivalence tests across Naive, FSM-cached, and XGrammar engines."""

from __future__ import annotations

import numpy as np
import pytest

from llm_constrained.bitmask_native import unpack_allowed_ids
from llm_constrained.engines import (
    FSMCachedBitmaskEngine,
    NaiveScanEngine,
    XGrammarSplitJumpEngine,
)
from llm_constrained.schema import BENCHMARK_SCHEMAS, compile_json_schema
from llm_constrained.tokenizer_vocab import build_synthetic_bpe_vocab


@pytest.mark.parametrize("schema_name", list(BENCHMARK_SCHEMAS.keys()))
def test_all_engines_produce_identical_bitmasks(schema_name: str) -> None:
    vocab = build_synthetic_bpe_vocab(vocab_size=2048, seed=42)
    grammar = compile_json_schema(BENCHMARK_SCHEMAS[schema_name], name=schema_name)

    naive = NaiveScanEngine(grammar, vocab)
    fsm = FSMCachedBitmaskEngine(grammar, vocab)
    xg = XGrammarSplitJumpEngine(grammar, vocab)

    # Check every single DFA state on compact schemas, or 40 spread states on larger ones.
    step = max(1, grammar.num_states // 40)
    state_ids = list(range(0, grammar.num_states, step))
    for sid in state_ids:
        m_naive = naive.get_bitmask(sid)
        m_fsm = fsm.get_bitmask(sid)
        m_xg_cold = xg.get_bitmask_uncached(sid)
        m_xg_cached = xg.get_bitmask(sid)

        np.testing.assert_array_equal(m_fsm, m_naive)
        np.testing.assert_array_equal(m_xg_cold, m_naive)
        np.testing.assert_array_equal(m_xg_cached, m_naive)
        assert len(unpack_allowed_ids(m_xg_cached, vocab.size)) > 0 or (
            not grammar.allowed_first_bytes[sid] and grammar.is_accepting(sid)
        )


def test_jump_forward_matches_exact_bytes() -> None:
    vocab = build_synthetic_bpe_vocab(vocab_size=4096, seed=42)
    grammar = compile_json_schema(BENCHMARK_SCHEMAS["refund_tool_call"], name="refund")
    xg = XGrammarSplitJumpEngine(grammar, vocab)
    forced, nxt = xg.jump_forward(grammar.start_state)
    assert forced.startswith(b'{"tool": "refund_invoice"')
    assert nxt == grammar.advance_bytes(grammar.start_state, forced)
    assert nxt != grammar.start_state
