"""Masked logit sampler verifying strict JSON Schema validity and jump-forward savings."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from llm_constrained.bitmask_native import apply_bitmask_f32
from llm_constrained.engines import MaskEngine
from llm_constrained.schema import CompiledGrammar, validate_instance
from llm_constrained.tokenizer_vocab import ByteVocab

LogitMode = Literal["uniform_noise", "illegal_plus100"]


@dataclass(frozen=True)
class SampleResult:
    """Output and telemetry for one constrained or unconstrained decode run."""

    text: str
    valid_json: bool
    schema_valid: bool
    error: str | None
    llm_forward_passes: int
    total_chars: int
    total_tokens_emitted: int
    jump_forward_chars: int
    jump_forward_pct: float
    forward_passes_saved_pct: float
    illegal_tokens_blocked: int


def _softmax_sample(logits: NDArray[np.float32], rng: np.random.Generator) -> int:
    finite_mask = np.isfinite(logits)
    if not np.any(finite_mask):
        raise RuntimeError("No finite logits left after grammar masking")
    max_val = float(np.max(logits[finite_mask]))
    shifted = np.where(finite_mask, logits - np.float32(max_val), np.float32(-np.inf))
    probs = np.exp(shifted, dtype=np.float64)
    probs[~finite_mask] = 0.0
    total = float(probs.sum())
    if total <= 0.0 or not np.isfinite(total):
        # Fallback to argmax among finite logits if exponentiation underflowed.
        finite_ids = np.flatnonzero(finite_mask)
        best = finite_ids[int(np.argmax(logits[finite_ids]))]
        return int(best)
    probs /= total
    return int(rng.choice(logits.shape[0], p=probs))


def _make_adversarial_logits(
    vocab_size: int,
    rng: np.random.Generator,
    mode: LogitMode,
    valid_mask: NDArray[np.uint64] | None,
) -> NDArray[np.float32]:
    if mode == "uniform_noise":
        return rng.uniform(-5.0, 5.0, size=vocab_size).astype(np.float32)

    # Strongly prefer illegal tokens (+100.0) over legal ones ([-1, 1]).
    logits = np.full(vocab_size, 100.0, dtype=np.float32)
    if valid_mask is not None:
        raw_bytes = valid_mask.view(np.uint8)
        allowed = np.unpackbits(raw_bytes, bitorder="little")[:vocab_size].astype(bool)
        n_allowed = int(np.count_nonzero(allowed))
        if n_allowed > 0:
            logits[allowed] = rng.uniform(-1.0, 1.0, size=n_allowed).astype(np.float32)
    return logits


def _nudge_unbounded_numeric_end(
    logits: NDArray[np.float32],
    grammar: CompiledGrammar,
    vocab: ByteVocab,
    state: int,
    digits_in_number: int,
    *,
    max_unbounded_digits: int = 4,
) -> None:
    """Prevent random-noise samplers from looping forever on unbounded numbers.

    This nudge only boosts valid non-digit continuation bytes (like ``,``, ``}``,
    `` ``, ``.``) after ``max_unbounded_digits`` digits in synthetic noise tests.
    It never re-enables any masked token.
    """
    if state not in grammar.free_digit_states or digits_in_number < max_unbounded_digits:
        return
    trans = grammar.transitions[state]
    for b in grammar.allowed_first_bytes[state]:
        if ord("0") <= b <= ord("9") or b == ord("."):
            continue
        if trans[b] >= 0:
            for tid in vocab.first_byte_groups[b]:
                if np.isfinite(logits[tid]):
                    logits[tid] = np.float32(12.0)


def generate_constrained(
    engine: MaskEngine,
    *,
    seed: int = 42,
    mode: LogitMode = "uniform_noise",
    max_steps: int = 256,
    use_jump_forward: bool = True,
) -> SampleResult:
    """Generate one sequence using ``engine`` under adversarial random logits."""
    rng = np.random.default_rng(seed)
    grammar = engine.grammar
    vocab = engine.vocab
    state = grammar.start_state

    out = bytearray()
    llm_passes = 0
    tokens_emitted = 0
    jump_chars = 0
    illegal_blocked = 0
    digits_run = 0

    for _ in range(max_steps):
        if use_jump_forward:
            forced, nxt_state = engine.jump_forward(state)
            if forced:
                out.extend(forced)
                jump_chars += len(forced)
                state = nxt_state
                digits_run = 0

        mask = engine.get_bitmask(state)
        logits = _make_adversarial_logits(vocab.size, rng, mode, mask)
        raw_top_is_valid = True
        if mode == "illegal_plus100":
            top_id = int(np.argmax(logits))
            raw_top_is_valid = bool((int(mask[top_id >> 6]) >> (top_id & 63)) & 1)

        apply_bitmask_f32(logits, mask)
        if not raw_top_is_valid:
            illegal_blocked += 1

        _nudge_unbounded_numeric_end(logits, grammar, vocab, state, digits_run)
        tid = _softmax_sample(logits, rng)
        llm_passes += 1

        if tid == vocab.eos_token_id:
            break

        tok_bytes = vocab.tokens[tid]
        out.extend(tok_bytes)
        tokens_emitted += 1
        next_state = grammar.advance_bytes(state, tok_bytes)
        if next_state < 0:
            raise RuntimeError(f"Grammar invariant violated: token {tok_bytes!r} rejected")
        state = next_state
        if state in grammar.free_digit_states:
            digits_run += sum(1 for b in tok_bytes if ord("0") <= b <= ord("9"))
        else:
            digits_run = 0

        if (
            grammar.is_accepting(state)
            and use_jump_forward
            and not grammar.allowed_first_bytes[state]
        ):
            # In a single-object schema where accepting state has no outgoing
            # transitions, EOS is the only valid next token (jump-forward EOS).
            break

    text = out.decode("utf-8", errors="replace")
    valid_json = False
    schema_valid = False
    err: str | None = None
    try:
        parsed = json.loads(text)
        valid_json = True
        schema_valid, err = validate_instance(parsed, grammar.schema)
    except json.JSONDecodeError as exc:
        err = f"JSONDecodeError: {exc}"

    total_chars = len(text)
    baseline_tokens = len(vocab.encode_greedy(bytes(out))) if out else 0
    jump_pct = (100.0 * jump_chars / total_chars) if total_chars > 0 else 0.0
    saved_pct = (
        max(0.0, 100.0 * (baseline_tokens - llm_passes) / baseline_tokens)
        if baseline_tokens > 0
        else 0.0
    )
    return SampleResult(
        text=text,
        valid_json=valid_json,
        schema_valid=schema_valid,
        error=err,
        llm_forward_passes=llm_passes,
        total_chars=total_chars,
        total_tokens_emitted=tokens_emitted,
        jump_forward_chars=jump_chars,
        jump_forward_pct=jump_pct,
        forward_passes_saved_pct=saved_pct,
        illegal_tokens_blocked=illegal_blocked,
    )


def generate_unconstrained(
    grammar: CompiledGrammar,
    vocab: ByteVocab,
    *,
    seed: int = 42,
    max_steps: int = 64,
) -> SampleResult:
    """Baseline: sample uniform random logits with NO grammar mask."""
    rng = np.random.default_rng(seed)
    out = bytearray()
    passes = 0
    for _ in range(max_steps):
        logits = rng.uniform(-5.0, 5.0, size=vocab.size).astype(np.float32)
        tid = _softmax_sample(logits, rng)
        passes += 1
        if tid == vocab.eos_token_id:
            break
        out.extend(vocab.tokens[tid])

    text = out.decode("utf-8", errors="replace")
    valid_json = False
    schema_valid = False
    err: str | None = None
    try:
        parsed = json.loads(text)
        valid_json = True
        schema_valid, err = validate_instance(parsed, grammar.schema)
    except json.JSONDecodeError as exc:
        err = f"JSONDecodeError: {exc}"

    return SampleResult(
        text=text,
        valid_json=valid_json,
        schema_valid=schema_valid,
        error=err,
        llm_forward_passes=passes,
        total_chars=len(text),
        total_tokens_emitted=passes,
        jump_forward_chars=0,
        jump_forward_pct=0.0,
        forward_passes_saved_pct=0.0,
        illegal_tokens_blocked=0,
    )


def measure_jump_forward_on_instance(
    grammar: CompiledGrammar,
    vocab: ByteVocab,
    instance: dict[str, object],
) -> dict[str, float | int | str]:
    """Measure exact LLM forward passes saved by jump-forward on a canonical instance.

    Simulates teacher-forcing the exact JSON representation of ``instance``:
    - Without jump-forward: greedy BPE token count of the full JSON string.
    - With jump-forward: whenever ``grammar.deterministic_prefix(state)`` is
      non-empty, those bytes are injected directly without an LLM forward pass.
      Remaining non-deterministic segments are greedily tokenized (one forward
      pass per token).
    """
    payload = json.dumps(instance, ensure_ascii=True, separators=(", ", ": ")).encode("utf-8")
    tokens_no_jump = vocab.encode_greedy(payload)

    state = grammar.start_state
    pos = 0
    n = len(payload)
    jump_chars = 0
    llm_passes = 0

    while pos < n:
        forced = grammar.deterministic_prefix(state)
        if forced and payload.startswith(forced, pos):
            pos += len(forced)
            jump_chars += len(forced)
            state = grammar.advance_bytes(state, forced)
            continue

        # Take longest vocabulary token that matches payload[pos:] and stays valid.
        matched_tok: bytes | None = None
        end = min(n, pos + 20)
        for k in range(end, pos, -1):
            piece = payload[pos:k]
            # Stop early inside a token only if the token would skip over a branch?
            # In real serving, the LLM emits one whole token covering bytes starting at pos.
            tid = vocab._bytes_to_id.get(piece)
            if tid is not None and grammar.advance_bytes(state, piece) >= 0:
                matched_tok = piece
                break
        if matched_tok is None:
            raise ValueError(f"Cannot tokenize byte at pos {pos}: {payload[pos : pos + 1]!r}")
        state = grammar.advance_bytes(state, matched_tok)
        pos += len(matched_tok)
        llm_passes += 1

    # Accepting state with zero outgoing bytes can also jump-forward EOS.
    if not grammar.is_accepting(state):
        raise ValueError(f"Canonical instance did not end in accepting state for {grammar.name}")

    saved = len(tokens_no_jump) - llm_passes
    saved_pct = (100.0 * saved / len(tokens_no_jump)) if tokens_no_jump else 0.0
    jump_pct = (100.0 * jump_chars / n) if n > 0 else 0.0
    return {
        "schema": grammar.name,
        "total_chars": n,
        "tokens_without_jump": len(tokens_no_jump),
        "llm_forward_passes": llm_passes,
        "jump_forward_chars": jump_chars,
        "jump_forward_pct": round(jump_pct, 2),
        "forward_passes_saved": saved,
        "forward_passes_saved_pct": round(saved_pct, 2),
    }
