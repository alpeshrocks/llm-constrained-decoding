"""Byte-level BPE-style vocabulary model and optional Hugging Face adapter."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

# Printable ASCII safe inside JSON strings (excluding '"' and '\\').
SAFE_STRING_BYTES: frozenset[int] = frozenset(range(0x20, 0x7F)) - {ord('"'), ord("\\")}
DIGIT_BYTES: frozenset[int] = frozenset(b"0123456789")

_JSON_MULTI_TOKENS: tuple[bytes, ...] = (
    b'{"',
    b'":',
    b'": ',
    b'": "',
    b'",',
    b'", "',
    b'"}',
    b'"}}',
    b"true",
    b"false",
    b"null",
    b"[]",
    b"{}",
    b":[",
    b": [",
    b": {",
    b"],",
    b"}]",
    b"}}",
    b"}, {",
    b"tool",
    b"tool_name",
    b"args",
    b"payload",
    b"refund_invoice",
    b"execute_sql",
    b"search_docs",
    b"get_weather",
    b"send_email",
    b"invoice_id",
    b"amount_usd",
    b"reason",
    b"notify_customer",
    b"duplicate_charge",
    b"damaged_item",
    b"cancelled_order",
    b"database",
    b"read_only",
    b"limit",
    b"query",
    b"timeout_ms",
    b"ticket_id",
    b"severity",
    b"category",
    b"requires_escalation",
    b"assignee",
    b"note",
    b"low",
    b"medium",
    b"high",
    b"critical",
    b"user",
    b"address",
    b"preferences",
    b"order_id",
    b"currency",
    b"USD",
    b"EUR",
    b"GBP",
    b"items",
    b"sku",
    b"qty",
    b"unit_price",
    b"paid",
    b"INV-",
    b"ORD-",
    b"TKT-",
    b"REQ-",
    b"SKU-",
    b"00",
    b"01",
    b"10",
    b"12",
    b"20",
    b"25",
    b"50",
    b"99",
    b"100",
    b"123",
    b"2026",
    b"0.0",
    b"9.99",
    b"19.95",
    b"49.50",
)

_COMMON_SUBWORDS: tuple[str, ...] = (
    "th",
    "he",
    "in",
    "er",
    "an",
    "re",
    "on",
    "at",
    "en",
    "nd",
    "ti",
    "es",
    "or",
    "te",
    "of",
    "ed",
    "is",
    "it",
    "al",
    "ar",
    "st",
    "to",
    "nt",
    "ng",
    "se",
    "ha",
    "as",
    "ou",
    "io",
    "le",
    "ve",
    "co",
    "me",
    "de",
    "hi",
    "ri",
    "ro",
    "ic",
    "ne",
    "ea",
    "ra",
    "ce",
    "li",
    "ch",
    "ll",
    "be",
    "ma",
    "si",
    "om",
    "ur",
    "the",
    "and",
    "for",
    "not",
    "but",
    "with",
    "from",
    "that",
    "this",
    "data",
    "name",
    "user",
    "item",
    "code",
    "type",
    "cost",
    "bill",
    "card",
    "note",
    "help",
    "work",
    "team",
    "test",
    "info",
    "page",
    "call",
    "list",
    "mail",
    "plan",
    "time",
    "city",
    "home",
    "dark",
    "auto",
    "fast",
    "read",
    "prod",
    "main",
    "core",
    "logs",
    "auth",
    "docs",
    "http",
    "json",
    "sql_",
    "id_",
    "ref_",
    "tmp_",
)


@dataclass(frozen=True)
class ByteVocab:
    """Byte-level vocabulary supporting fast first-byte and role indexing."""

    tokens: tuple[bytes, ...]
    eos_token_id: int = 0
    is_synthetic: bool = True
    first_byte_groups: tuple[tuple[int, ...], ...] = field(init=False)
    is_pure_safe_string: tuple[bool, ...] = field(init=False)
    is_pure_digits: tuple[bool, ...] = field(init=False)
    _bytes_to_id: dict[bytes, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        groups: list[list[int]] = [[] for _ in range(256)]
        safe_flags: list[bool] = [False] * len(self.tokens)
        digit_flags: list[bool] = [False] * len(self.tokens)
        b2i: dict[bytes, int] = {}
        for tid, tok in enumerate(self.tokens):
            if tid != self.eos_token_id and tok not in b2i:
                b2i[tok] = tid
            if tid == self.eos_token_id or not tok:
                continue
            groups[tok[0]].append(tid)
            if all(b in SAFE_STRING_BYTES for b in tok):
                safe_flags[tid] = True
                if all(b in DIGIT_BYTES for b in tok):
                    digit_flags[tid] = True

        object.__setattr__(self, "first_byte_groups", tuple(tuple(g) for g in groups))
        object.__setattr__(self, "is_pure_safe_string", tuple(safe_flags))
        object.__setattr__(self, "is_pure_digits", tuple(digit_flags))
        object.__setattr__(self, "_bytes_to_id", b2i)

    @property
    def size(self) -> int:
        return len(self.tokens)

    def encode_greedy(self, data: bytes) -> list[int]:
        """Greedy longest-match tokenization for measuring baseline token counts."""
        out: list[int] = []
        n = len(data)
        pos = 0
        b2i = self._bytes_to_id
        while pos < n:
            matched = -1
            end = min(n, pos + 20)
            for k in range(end, pos, -1):
                cand = b2i.get(data[pos:k])
                if cand is not None:
                    matched = cand
                    pos = k
                    break
            if matched < 0:
                raise ValueError(f"byte {data[pos]!r} missing from vocabulary")
            out.append(matched)
        return out

    def decode(self, token_ids: list[int]) -> bytes:
        """Decode token IDs (stopping at EOS) into raw bytes."""
        chunks: list[bytes] = []
        for tid in token_ids:
            if tid == self.eos_token_id:
                break
            chunks.append(self.tokens[tid])
        return b"".join(chunks)


def build_synthetic_bpe_vocab(vocab_size: int = 32768, seed: int = 42) -> ByteVocab:
    """Build a deterministic byte-level BPE-style vocabulary of size ``vocab_size``.

    Token 0 is ``<|eos|>``. Tokens 1..256 cover every single byte 0x00..0xFF so
    every valid JSON document is strictly representable. Remaining entries mimic
    real BPE vocab distributions: ~70% printable ASCII subwords, ~15% JSON/code
    punctuation mixes, and ~15% non-ASCII/binary byte sequences.
    """
    if vocab_size < 257:
        raise ValueError("vocab_size must be at least 257 (EOS + 256 byte tokens)")

    tokens: list[bytes] = [b""]  # token 0: <|eos|>
    seen: set[bytes] = {b""}

    # Complete single-byte base alphabet.
    for b in range(256):
        tok = bytes([b])
        tokens.append(tok)
        seen.add(tok)

    # Common JSON and tool-calling tokens.
    for tok in _JSON_MULTI_TOKENS:
        if len(tokens) >= vocab_size:
            break
        if tok not in seen:
            tokens.append(tok)
            seen.add(tok)

    rng = random.Random(seed)
    ascii_letters = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_- "
    syntax_chars = b'"{}[]:,./\\!?@#$%^&*()=+-_ \n\t'
    non_ascii_bytes = bytes(range(0x80, 0x100))

    # Deterministic printable word/subword combinations first.
    for prefix in ("", " ", "_"):
        if len(tokens) >= vocab_size:
            break
        pbytes = prefix.encode("ascii")
        for piece in _COMMON_SUBWORDS:
            if len(tokens) >= vocab_size:
                break
            cand = pbytes + piece.encode("ascii")
            if cand not in seen:
                tokens.append(cand)
                seen.add(cand)

    # Fill remainder with BPE-like byte sequences.
    # Avoid endless retries by incrementing a deterministic counter fallback.
    fallback_idx = 0
    while len(tokens) < vocab_size:
        bucket = rng.random()
        if bucket < 0.70:
            # Pure printable safe word/subword or numeric fragment.
            if rng.random() < 0.12:
                length = rng.randint(2, 6)
                cand = bytes(rng.choice(b"0123456789") for _ in range(length))
            else:
                length = rng.randint(2, 8)
                base_pool = ascii_letters
                cand = bytes(rng.choice(base_pool) for _ in range(length))
        elif bucket < 0.85:
            length = rng.randint(2, 5)
            cand = bytes(rng.choice(syntax_chars) for _ in range(length))
        else:
            length = rng.randint(2, 4)
            cand = bytes(rng.choice(non_ascii_bytes) for _ in range(length))

        if cand not in seen:
            tokens.append(cand)
            seen.add(cand)
        else:
            fallback_idx += 1
            unique_cand = f"t{fallback_idx}".encode("ascii")
            if unique_cand not in seen:
                tokens.append(unique_cand)
                seen.add(unique_cand)

    return ByteVocab(tokens=tuple(tokens), eos_token_id=0, is_synthetic=True)


class HuggingFaceVocabAdapter:
    """Wrap a Hugging Face tokenizer into ``ByteVocab`` without importing transformers."""

    @staticmethod
    def from_tokenizer(tokenizer: Any, vocab_size: int | None = None) -> ByteVocab:
        size = int(vocab_size if vocab_size is not None else len(tokenizer))
        eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 0
        raw_tokens: list[bytes] = []
        for tid in range(size):
            if tid == eos_id:
                raw_tokens.append(b"")
                continue
            try:
                text = str(tokenizer.decode([tid], skip_special_tokens=False))
                raw_tokens.append(text.encode("utf-8", errors="ignore"))
            except Exception:
                raw_tokens.append(b"")
        return ByteVocab(tokens=tuple(raw_tokens), eos_token_id=eos_id, is_synthetic=False)
