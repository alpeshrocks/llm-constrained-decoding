"""Equivalence tests across C++20 libbitmask, NumPy fallback, and pure Python."""

from __future__ import annotations

import numpy as np
import pytest

from llm_constrained.bitmask_native import (
    apply_bitmask_batch_f32,
    apply_bitmask_f32,
    apply_bitmask_numpy,
    apply_bitmask_python,
    bitmask_words,
    has_native_kernel,
    pack_allowed_ids,
    unpack_allowed_ids,
)

ODD_VOCABS = [0, 1, 63, 64, 65, 4096, 32000, 128256, 128259]


def test_native_library_loaded() -> None:
    assert has_native_kernel(), "Expected compiled build/libbitmask.{dylib,so} to be loaded"


@pytest.mark.parametrize("vocab_size", ODD_VOCABS)
def test_cpp_matches_numpy_and_python(vocab_size: int) -> None:
    rng = np.random.default_rng(100 + vocab_size)
    words = bitmask_words(vocab_size)
    base = rng.uniform(-20.0, 20.0, size=vocab_size).astype(np.float32)
    if vocab_size > 0:
        base[0] = np.float32(-0.0)
    if vocab_size > 4:
        base[4] = np.float32(np.inf)

    patterns = [
        np.zeros(words, dtype=np.uint64),
        np.full(words, np.uint64((1 << 64) - 1), dtype=np.uint64),
        rng.integers(0, 1 << 64, size=words, dtype=np.uint64),
    ]
    if vocab_size > 0:
        # Very sparse JSON-like pattern (<= 8 bits per word).
        patterns.append(pack_allowed_ids([0, vocab_size - 1, vocab_size // 2], vocab_size))

    for mask in patterns:
        a_cpp = base.copy()
        a_np = base.copy()
        apply_bitmask_f32(a_cpp, mask)
        apply_bitmask_numpy(a_np, mask)
        # Bit-exact float32 comparison (preserves -0.0 and +inf).
        np.testing.assert_array_equal(a_cpp.view(np.uint32), a_np.view(np.uint32))

        if vocab_size <= 4096:
            a_py = base.copy()
            apply_bitmask_python(a_py, mask)
            np.testing.assert_array_equal(a_cpp.view(np.uint32), a_py.view(np.uint32))


def test_pack_unpack_roundtrip() -> None:
    vocab = 128259
    ids = [0, 1, 63, 64, 65, 1024, 128255, 128258]
    mask = pack_allowed_ids(ids, vocab)
    assert unpack_allowed_ids(mask, vocab) == ids


def test_batched_apply_equivalence() -> None:
    rng = np.random.default_rng(2026)
    batch, vocab = 4, 128259
    words = bitmask_words(vocab)
    base = rng.uniform(-5.0, 5.0, size=(batch, vocab)).astype(np.float32)
    masks = rng.integers(0, 1 << 64, size=(batch, words), dtype=np.uint64)

    out_cpp = base.copy()
    out_np = base.copy()
    apply_bitmask_batch_f32(out_cpp, masks)
    apply_bitmask_batch_f32(out_np, masks, force_python_fallback=True)
    np.testing.assert_array_equal(out_cpp.view(np.uint32), out_np.view(np.uint32))


def test_validation_errors() -> None:
    logits = np.zeros(128, dtype=np.float32)
    short_mask = np.zeros(1, dtype=np.uint64)
    with pytest.raises(ValueError, match="bitmask too short"):
        apply_bitmask_f32(logits, short_mask)
    with pytest.raises(TypeError, match="float32"):
        apply_bitmask_f32(np.zeros(128, dtype=np.float64), np.zeros(2, dtype=np.uint64))
