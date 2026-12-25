# Design

## Goal

`llm-constrained-decoding` enforces JSON Schema validity during token generation. It keeps per-step CPU masking in the microsecond range and skips model forward passes on fixed syntax tokens.

## Architecture

### JSON Schema to byte-class DFA (`src/llm_constrained/schema.py`)

Schemas lower into a regex AST (`_Lit`, `_Bytes`, `_Seq`, `_Alt`, `_Opt`, `_Star`, `_Plus`). Thompson construction turns the AST into an NFA, and alphabet compression merges bytes `0..255` into equivalence classes to build a DFA.

Each state stores:
- A 256-entry transition tuple for O(1) byte lookup (`-1` marks dead transitions).
- `allowed_first_bytes`, the exact bytes with non-dead outgoing transitions.
- `free_string_states`, states that self-loop on every printable safe ASCII byte (`0x20..0x7E` excluding `"` and `\`).
- `free_digit_states`, states that self-loop on every ASCII digit `0..9`.
- `deterministic_prefixes`, the longest forced single-path byte run (exact out-degree 1, stopping before accepting states and cycles).

Object properties follow schema definition order so delimiters such as `{"tool": "`, `", "args": {"`, and `": ` become forced single-path runs. Optional properties expand when a schema has at most 6 optional keys.

### Three masking engines (`src/llm_constrained/engines.py`)

All three engines produce the exact same valid token set for every `(state, vocab)`:

1. `NaiveScanEngine` scans the full vocabulary on every step and walks the DFA byte by byte. It has zero compile time and zero mask memory, at O(V) cost per step.
2. `FSMCachedBitmaskEngine` (Outlines-style) precomputes one packed `uint64_t` bitmask per DFA state. Decode-time lookup is O(1), with higher compile time and `num_states * ceil(V / 64) * 8` bytes of mask memory.
3. `XGrammarSplitJumpEngine` (XGrammar-style) splits the vocabulary once at compile time using reachable first bytes and role checks. It drops globally unreachable tokens whose first byte is never allowed anywhere in the grammar. Pure safe-string and pure-digit tokens go into two context-independent role bitmasks (`_ci_free_string` and `_ci_free_digits`), copied in O(1) for self-looping states. Structural, quote, delimiter, and mixed-boundary tokens stay in a first-byte-indexed context-dependent subset checked against the current state. Computed state bitmasks are cached lazily in an adaptive mask cache.

Because `free_string_states` and `free_digit_states` are verified against the compiled DFA transition table, every valid token matches `NaiveScanEngine` bit for bit.

### C++20 packed-bitmask kernel (`cpp/`)

`cpp/bitmask_apply.cpp` exposes a zero-dependency `extern "C"` ABI wrapped via `ctypes` in `src/llm_constrained/bitmask_native.py`:

- If `word == ~0`, skip 64 logits in one branch.
- If `word == 0`, fill 64 `-INFINITY` floats using ARM64 NEON (`vst1q_f32`) when `__aarch64__` is defined, or an unrolled scalar loop on x86_64 and Linux.
- If `popcount(word) <= 8` (the common sparse JSON state), save allowed `(index, float)` pairs on the stack, fill all 64 positions with `-INFINITY`, and restore the allowed floats bit for bit (preserving `-0.0f`, `+inf`, and finite bit patterns).
- If `popcount(word) > 8`, iterate cleared bits with `std::countr_zero` and write `-INFINITY`.
- For the tail (`vocab_size & 63`), mask with `(1ULL << tail) - 1` so odd sizes such as `128259` never read or write out of bounds.

If the shared library is not built, the Python wrapper falls back to NumPy `unpackbits`.

### Jump-forward decoding and validation (`src/llm_constrained/sampler.py`)

Before calling the model at a state, `XGrammarSplitJumpEngine.jump_forward(state)` reads `deterministic_prefixes[state]`. When it is non-empty, those exact bytes are emitted and the DFA advances without a forward pass.

`validate_instance` is a pure-Python JSON Schema validator that checks `const`, `enum`, `anyOf`, `type`, `minLength`, `maxLength`, `minimum`, `minItems`, `maxItems`, `required`, and `additionalProperties`.

## Trade-offs and limits

- Strings accept printable safe ASCII (`0x20..0x7E` excluding `"` and `\`) without escape decoding (`\uXXXX`, `\"`, `\n`). Supporting full JSON string escaping requires one more branch in the AST.
- Nesting is bounded because recursive `$ref` schemas need a pushdown stack instead of a flat DFA.
- Local CPU benchmarks use synthetic byte-level BPE-style vocabularies (`backend="fake"`) instead of downloaded Hugging Face tokenizers.
- `scripts/run_colab.py` plugs into `Qwen/Qwen2.5-1.5B-Instruct` via PyTorch and `transformers`, but it needs a GPU and has not been run locally.
- The local C++20 kernel handles CPU logit buffers (single sequence and batched). Real GPU serving would use Triton or CUDA kernels to avoid host-device copies.
