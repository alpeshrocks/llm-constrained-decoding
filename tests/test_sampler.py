"""Adversarial logit validity and jump-forward savings tests."""

from __future__ import annotations

import pytest

from llm_constrained.engines import XGrammarSplitJumpEngine
from llm_constrained.sampler import (
    generate_constrained,
    generate_unconstrained,
    measure_jump_forward_on_instance,
)
from llm_constrained.schema import BENCHMARK_SCHEMAS, SAMPLE_INSTANCES, compile_json_schema
from llm_constrained.tokenizer_vocab import build_synthetic_bpe_vocab


@pytest.mark.parametrize("schema_name", list(BENCHMARK_SCHEMAS.keys()))
def test_100pct_valid_under_adversarial_logits(schema_name: str) -> None:
    vocab = build_synthetic_bpe_vocab(vocab_size=1024, seed=42)
    grammar = compile_json_schema(BENCHMARK_SCHEMAS[schema_name], name=schema_name)
    engine = XGrammarSplitJumpEngine(grammar, vocab)

    for mode in ("uniform_noise", "illegal_plus100"):
        for trial in range(5):
            res = generate_constrained(
                engine,
                seed=1000 + trial,
                mode=mode,  # type: ignore[arg-type]
                max_steps=256,
                use_jump_forward=True,
            )
            assert res.valid_json, f"{schema_name} {mode} invalid JSON: {res.text!r} ({res.error})"
            assert res.schema_valid, f"{schema_name} {mode} schema fail: {res.error}"
            if mode == "illegal_plus100":
                assert res.illegal_tokens_blocked > 0


def test_unconstrained_noise_fails_json_schema() -> None:
    vocab = build_synthetic_bpe_vocab(vocab_size=1024, seed=42)
    grammar = compile_json_schema(BENCHMARK_SCHEMAS["refund_tool_call"], name="refund")
    res = generate_unconstrained(grammar, vocab, seed=1)
    assert not res.schema_valid


@pytest.mark.parametrize("schema_name", list(BENCHMARK_SCHEMAS.keys()))
def test_jump_forward_saves_forward_passes(schema_name: str) -> None:
    vocab = build_synthetic_bpe_vocab(vocab_size=32768, seed=42)
    grammar = compile_json_schema(BENCHMARK_SCHEMAS[schema_name], name=schema_name)
    stats = measure_jump_forward_on_instance(grammar, vocab, SAMPLE_INSTANCES[schema_name])
    assert int(stats["jump_forward_chars"]) > 0
    assert int(stats["llm_forward_passes"]) < int(stats["tokens_without_jump"])
    assert float(stats["forward_passes_saved_pct"]) > 0.0
