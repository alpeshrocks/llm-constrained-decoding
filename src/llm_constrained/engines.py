"""Three constrained-decoding masking engines with identical valid-token semantics.

1. ``NaiveScanEngine``: scans every vocabulary token per decode step.
2. ``FSMCachedBitmaskEngine``: Outlines-style per-state precompiled uint64 bitmasks.
3. ``XGrammarSplitJumpEngine``: XGrammar-style split context-independent /
   context-dependent vocabulary partitioning plus jump-forward syntax skipping.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from llm_constrained.bitmask_native import apply_bitmask_f32, bitmask_words, pack_allowed_ids
from llm_constrained.schema import CompiledGrammar
from llm_constrained.tokenizer_vocab import ByteVocab


def _token_valid_from_state(grammar: CompiledGrammar, state: int, token_bytes: bytes) -> bool:
    cur = state
    trans = grammar.transitions
    for b in token_bytes:
        cur = trans[cur][b]
        if cur < 0:
            return False
    return True


def _valid_ids_scan(grammar: CompiledGrammar, vocab: ByteVocab, state: int) -> list[int]:
    allowed: list[int] = []
    if grammar.is_accepting(state):
        allowed.append(vocab.eos_token_id)
    tokens = vocab.tokens
    eos = vocab.eos_token_id
    for tid, tok in enumerate(tokens):
        if tid == eos or not tok:
            continue
        if _token_valid_from_state(grammar, state, tok):
            allowed.append(tid)
    return allowed


class MaskEngine(ABC):
    """Common interface for constrained-decoding logit mask engines."""

    name: str
    grammar: CompiledGrammar
    vocab: ByteVocab
    compile_ms: float
    mask_memory_bytes: int

    @abstractmethod
    def get_bitmask(self, state: int) -> NDArray[np.uint64]:
        """Return a packed uint64 bitmask of all valid token IDs from ``state``."""

    def apply_mask(
        self,
        logits: NDArray[np.float32],
        state: int,
        *,
        force_python_fallback: bool = False,
    ) -> NDArray[np.float32]:
        """Apply the bitmask for ``state`` in-place to ``logits``."""
        mask = self.get_bitmask(state)
        return apply_bitmask_f32(logits, mask, force_python_fallback=force_python_fallback)

    def jump_forward(self, state: int) -> tuple[bytes, int]:
        """Return ``(forced_bytes, next_state)``. Default is no jump-forward."""
        return b"", state


class NaiveScanEngine(MaskEngine):
    """Baseline: scans all vocabulary tokens on every decode step."""

    name = "naive_scan"

    def __init__(self, grammar: CompiledGrammar, vocab: ByteVocab) -> None:
        self.grammar = grammar
        self.vocab = vocab
        self.compile_ms = 0.0
        self.mask_memory_bytes = 0
        self._words = bitmask_words(vocab.size)

    def get_bitmask(self, state: int) -> NDArray[np.uint64]:
        allowed = _valid_ids_scan(self.grammar, self.vocab, state)
        return pack_allowed_ids(allowed, self.vocab.size)


class FSMCachedBitmaskEngine(MaskEngine):
    """Outlines-style: precompiles one packed uint64 bitmask per DFA state."""

    name = "fsm_cached"

    def __init__(self, grammar: CompiledGrammar, vocab: ByteVocab) -> None:
        self.grammar = grammar
        self.vocab = vocab
        t0 = time.perf_counter()

        words = bitmask_words(vocab.size)
        tokens = vocab.tokens
        groups = vocab.first_byte_groups
        trans = grammar.transitions
        accept = grammar.accept_states
        eos = vocab.eos_token_id

        table: list[NDArray[np.uint64]] = []
        for sid in range(grammar.num_states):
            mask = np.zeros(words, dtype=np.uint64)
            if sid in accept:
                mask[eos >> 6] |= np.uint64(1) << np.uint64(eos & 63)
            for first_b in grammar.allowed_first_bytes[sid]:
                nxt_after_first = trans[sid][first_b]
                for tid in groups[first_b]:
                    tok = tokens[tid]
                    cur = nxt_after_first
                    ok = True
                    for b in tok[1:]:
                        cur = trans[cur][b]
                        if cur < 0:
                            ok = False
                            break
                    if ok:
                        mask[tid >> 6] |= np.uint64(1) << np.uint64(tid & 63)
            table.append(mask)

        self._table = tuple(table)
        self.compile_ms = (time.perf_counter() - t0) * 1000.0
        self.mask_memory_bytes = sum(int(m.nbytes) for m in self._table)

    def get_bitmask(self, state: int) -> NDArray[np.uint64]:
        return self._table[state]


class XGrammarSplitJumpEngine(MaskEngine):
    """XGrammar-style split CI/CD token partitioning with jump-forward decoding.

    Tokens are partitioned once at compile time into:
    - Context-independent role bitmasks:
      - ``free_string``: pure printable safe ASCII tokens (valid in one O(1)
        copy for any DFA state that self-loops on all safe string bytes).
      - ``free_digits``: pure ASCII digit tokens (valid in one O(1) copy for
        any DFA state that self-loops on all digit bytes).
    - Context-dependent subsets indexed by first byte: structural punctuation,
      quotes, literals, mixed boundary tokens, and non-role tokens.
    - Globally unreachable tokens (first byte never allowed anywhere in the
      grammar) are discarded once and never inspected at compile or decode time.

    Jump-forward decoding skips deterministic single-path syntax runs directly
    without calling the model forward pass.
    """

    name = "xgrammar_split_jump"

    def __init__(self, grammar: CompiledGrammar, vocab: ByteVocab) -> None:
        self.grammar = grammar
        self.vocab = vocab
        t0 = time.perf_counter()

        words = bitmask_words(vocab.size)
        self._words = words
        self._eos = vocab.eos_token_id
        self._empty_mask = np.zeros(words, dtype=np.uint64)

        ci_free_string = np.zeros(words, dtype=np.uint64)
        ci_free_digits = np.zeros(words, dtype=np.uint64)
        cd_by_first: list[list[int]] = [[] for _ in range(256)]
        str_by_first: list[list[int]] = [[] for _ in range(256)]
        dig_by_first: list[list[int]] = [[] for _ in range(256)]

        # Only inspect first bytes that can ever start a valid transition.
        tokens = vocab.tokens
        is_str = vocab.is_pure_safe_string
        is_dig = vocab.is_pure_digits
        groups = vocab.first_byte_groups

        ctx_independent_count = 0
        ctx_dependent_count = 0
        pruned_count = 0

        for b in range(256):
            if b not in grammar.reachable_first_bytes:
                pruned_count += len(groups[b])
                continue
            for tid in groups[b]:
                if is_dig[tid]:
                    ci_free_digits[tid >> 6] |= np.uint64(1) << np.uint64(tid & 63)
                    ci_free_string[tid >> 6] |= np.uint64(1) << np.uint64(tid & 63)
                    dig_by_first[b].append(tid)
                    ctx_independent_count += 1
                elif is_str[tid]:
                    ci_free_string[tid >> 6] |= np.uint64(1) << np.uint64(tid & 63)
                    str_by_first[b].append(tid)
                    ctx_independent_count += 1
                else:
                    cd_by_first[b].append(tid)
                    ctx_dependent_count += 1

        self._ci_free_string = ci_free_string
        self._ci_free_digits = ci_free_digits
        self._cd_by_first: tuple[tuple[int, ...], ...] = tuple(tuple(g) for g in cd_by_first)
        self._str_by_first: tuple[tuple[int, ...], ...] = tuple(tuple(g) for g in str_by_first)
        self._dig_by_first: tuple[tuple[int, ...], ...] = tuple(tuple(g) for g in dig_by_first)

        # Precompute a compact per-state dynamic patch list ONLY for non-role
        # context-dependent tokens and cache computed masks lazily on first hit
        # (matching XGrammar's adaptive token mask cache).
        self._dynamic_cache: dict[int, NDArray[np.uint64]] = {}
        self._tokens = tokens
        self._work_buf = np.zeros(words, dtype=np.uint64)

        self.ctx_independent_count = ctx_independent_count
        self.ctx_dependent_count = ctx_dependent_count
        self.pruned_count = pruned_count
        self.compile_ms = (time.perf_counter() - t0) * 1000.0
        self.mask_memory_bytes = int(ci_free_string.nbytes + ci_free_digits.nbytes)

    def _compute_bitmask_uncached(self, state: int) -> NDArray[np.uint64]:
        out = self._work_buf
        grammar = self.grammar
        trans = grammar.transitions
        tokens = self._tokens

        if state in grammar.free_string_states:
            np.copyto(out, self._ci_free_string)
            skip_str = True
            skip_dig = True
        elif state in grammar.free_digit_states:
            np.copyto(out, self._ci_free_digits)
            skip_str = False
            skip_dig = True
        else:
            out.fill(0)
            skip_str = False
            skip_dig = False

        if state in grammar.accept_states:
            out[self._eos >> 6] |= np.uint64(1) << np.uint64(self._eos & 63)

        for first_b in grammar.allowed_first_bytes[state]:
            nxt = trans[state][first_b]
            # Always check context-dependent structural/boundary tokens.
            for tid in self._cd_by_first[first_b]:
                tok = tokens[tid]
                cur = nxt
                ok = True
                for b in tok[1:]:
                    cur = trans[cur][b]
                    if cur < 0:
                        ok = False
                        break
                if ok:
                    out[tid >> 6] |= np.uint64(1) << np.uint64(tid & 63)

            if not skip_dig:
                for tid in self._dig_by_first[first_b]:
                    tok = tokens[tid]
                    cur = nxt
                    ok = True
                    for b in tok[1:]:
                        cur = trans[cur][b]
                        if cur < 0:
                            ok = False
                            break
                    if ok:
                        out[tid >> 6] |= np.uint64(1) << np.uint64(tid & 63)

            if not skip_str:
                for tid in self._str_by_first[first_b]:
                    tok = tokens[tid]
                    cur = nxt
                    ok = True
                    for b in tok[1:]:
                        cur = trans[cur][b]
                        if cur < 0:
                            ok = False
                            break
                    if ok:
                        out[tid >> 6] |= np.uint64(1) << np.uint64(tid & 63)

        return out.copy()

    def get_bitmask(self, state: int) -> NDArray[np.uint64]:
        # In pure role states with no cache yet, build once and store adaptively.
        cached = self._dynamic_cache.get(state)
        if cached is not None:
            return cached
        mask = self._compute_bitmask_uncached(state)
        self._dynamic_cache[state] = mask
        return mask

    def get_bitmask_uncached(self, state: int) -> NDArray[np.uint64]:
        """Compute bitmask using split CI/CD sets without adaptive cache hit."""
        return self._compute_bitmask_uncached(state)

    def clear_cache(self) -> None:
        self._dynamic_cache.clear()

    def jump_forward(self, state: int) -> tuple[bytes, int]:
        prefix = self.grammar.deterministic_prefix(state)
        if not prefix:
            return b"", state
        nxt = self.grammar.advance_bytes(state, prefix)
        return prefix, nxt
