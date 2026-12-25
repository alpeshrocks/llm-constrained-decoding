# llm-constrained-decoding

This library enforces JSON Schema validity during token generation using a compiled byte-level DFA, XGrammar-style split vocabulary partitioning, jump-forward syntax skipping, and a C++20 packed-bitset logit masking kernel.

## What I found

Every number in this section comes from `results/*.jsonl` (`inference-contract/v1`), measured on a shared Apple M3 laptop (`16 GB` RAM, `load_avg_1m=29.85`) with synthetic byte-level BPE-style vocabularies (`backend="fake"`).

![Mask latency, bitmask apply kernel, and jump-forward savings](docs/mask_latency.svg)

### Masking engine latency (`results/mask_latency.jsonl`)

At Llama-3 and Qwen-2.5 vocabulary scale (`128,256` tokens), `xgrammar_split_cached` matches `fsm_cached` at `10.1 us` p50 (`886x` faster than `naive_scan` at `8.93 ms`). It compiles `10.9x` faster (`56.20 ms` vs `610.60 ms`) and stores `91x` less precomputed mask memory (`31.3 KB` vs `2849.4 KB`).

| Vocab | Engine | Compile (ms) | Precomp mask KB | p50 | p95 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4096 | `naive_scan` | 0.00 | 0.0 | 291 us | 333 us |
| 4096 | `fsm_cached` | 18.77 | 91.0 | 2.98 us | 3.42 us |
| 4096 | `xgrammar_split_cold` | 1.83 | 1.0 | 11.4 us | 472 us |
| 4096 | `xgrammar_split_cached` | 1.83 | 1.0 | 2.75 us | 3.25 us |
| 32768 | `naive_scan` | 0.00 | 0.0 | 2.25 ms | 2.28 ms |
| 32768 | `fsm_cached` | 142.88 | 728.0 | 4.44 us | 6.46 us |
| 32768 | `xgrammar_split_cold` | 13.87 | 8.0 | 30.0 us | 3.45 ms |
| 32768 | `xgrammar_split_cached` | 13.87 | 8.0 | 4.46 us | 6.08 us |
| 128256 | `naive_scan` | 0.00 | 0.0 | 8.93 ms | 8.99 ms |
| 128256 | `fsm_cached` | 610.60 | 2849.4 | 10.1 us | 22.7 us |
| 128256 | `xgrammar_split_cold` | 56.20 | 31.3 | 158 us | 15.16 ms |
| 128256 | `xgrammar_split_cached` | 56.20 | 31.3 | 10.1 us | 20.7 us |

### Bitmask apply kernel (`results/bitmask_apply.jsonl`)

On the sparse JSON pattern (`sparse_json_0.5pct`, about 0.5% of tokens allowed), the C++20 ARM64 NEON kernel called via `ctypes` applies masks `6.4x` faster than NumPy `unpackbits` and `841x` faster than a Python loop at `128,256` tokens.

| Vocab | Impl | p50 | p95 | vs NumPy | vs Python |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4096 | `cpp_neon-aarch64` | 2.71 us | 3.84 us | 1.3x | 99x |
| 4096 | `numpy_unpackbits` | 3.46 us | 3.59 us | 1.0x | 78x |
| 4096 | `python_loop` | 269 us | 529 us | 0.0x | 1x |
| 32000 | `cpp_neon-aarch64` | 4.73 us | 5.71 us | 3.7x | 451x |
| 32000 | `numpy_unpackbits` | 17.3 us | 20.4 us | 1.0x | 123x |
| 32000 | `python_loop` | 2.13 ms | 2.28 ms | 0.0x | 1x |
| 128256 | `cpp_neon-aarch64` | 10.8 us | 11.4 us | 6.4x | 841x |
| 128256 | `numpy_unpackbits` | 69.0 us | 71.7 us | 1.0x | 131x |
| 128256 | `python_loop` | 9.04 ms | 9.36 ms | 0.0x | 1x |
| 128259 | `cpp_neon-aarch64` | 10.6 us | 10.9 us | 6.2x | 793x |
| 128259 | `numpy_unpackbits` | 66.2 us | 75.4 us | 1.0x | 127x |
| 128259 | `python_loop` | 8.39 ms | 8.66 ms | 0.0x | 1x |

### Jump-forward decoding (`results/jump_forward.jsonl`)

On canonical instances with a `32,768`-token synthetic BPE vocabulary, jump-forward syntax injection skips `64.1%` to `72.3%` of characters and removes `50.0%` to `67.9%` of model forward passes.

| Schema | Total chars | Tokens (no jump) | LLM passes | Jump chars (%) | Passes saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| `refund_tool_call` | 137 | 28 | 9 | 72.3% | 67.9% |
| `sql_query_tool` | 135 | 43 | 20 | 69.6% | 53.5% |
| `ticket_router` | 141 | 38 | 19 | 67.4% | 50.0% |
| `user_profile_nested` | 210 | 87 | 31 | 69.5% | 64.4% |
| `order_items_array` | 167 | 50 | 20 | 64.1% | 60.0% |
| `tool_dispatch_enum` | 145 | 57 | 19 | 64.1% | 66.7% |

### Adversarial logit validity (`results/validity.jsonl`)

Across all 6 schemas (`20` trials per schema per mode, `4,096`-token vocab), unconstrained random noise produces `0.0%` valid JSON Schema outputs. Constrained decoding produces `100.0%` under both uniform noise and an adversarial mode that boosts all illegal tokens to `+100.0`.

| Schema | Mode | Engine | Valid rate | Trials |
| --- | --- | --- | ---: | ---: |
| `refund_tool_call` | `uniform_noise` | `unconstrained` | 0.0% | 20 |
| `refund_tool_call` | `uniform_noise` | `xgrammar_split_jump` | 100.0% | 20 |
| `refund_tool_call` | `illegal_plus100` | `xgrammar_split_jump` | 100.0% | 20 |
| `sql_query_tool` | `uniform_noise` | `unconstrained` | 0.0% | 20 |
| `sql_query_tool` | `uniform_noise` | `xgrammar_split_jump` | 100.0% | 20 |
| `sql_query_tool` | `illegal_plus100` | `xgrammar_split_jump` | 100.0% | 20 |
| `ticket_router` | `uniform_noise` | `unconstrained` | 0.0% | 20 |
| `ticket_router` | `uniform_noise` | `xgrammar_split_jump` | 100.0% | 20 |
| `ticket_router` | `illegal_plus100` | `xgrammar_split_jump` | 100.0% | 20 |
| `user_profile_nested` | `uniform_noise` | `unconstrained` | 0.0% | 20 |
| `user_profile_nested` | `uniform_noise` | `xgrammar_split_jump` | 100.0% | 20 |
| `user_profile_nested` | `illegal_plus100` | `xgrammar_split_jump` | 100.0% | 20 |
| `order_items_array` | `uniform_noise` | `unconstrained` | 0.0% | 20 |
| `order_items_array` | `uniform_noise` | `xgrammar_split_jump` | 100.0% | 20 |
| `order_items_array` | `illegal_plus100` | `xgrammar_split_jump` | 100.0% | 20 |
| `tool_dispatch_enum` | `uniform_noise` | `unconstrained` | 0.0% | 20 |
| `tool_dispatch_enum` | `uniform_noise` | `xgrammar_split_jump` | 100.0% | 20 |
| `tool_dispatch_enum` | `illegal_plus100` | `xgrammar_split_jump` | 100.0% | 20 |

## Quick start

```bash
make setup
make check
make demo
make results
make report
```

To benchmark on a Colab Pro GPU with `Qwen/Qwen2.5-1.5B-Instruct`, open `notebooks/colab_constrained_decoding.ipynb` or run:

```bash
python scripts/run_colab.py --model Qwen/Qwen2.5-1.5B-Instruct --out results/colab_qwen.jsonl
```

## How it works

```mermaid
flowchart LR
  S["JSON Schema"] --> D["Byte-Class DFA"]
  V["Byte BPE Vocab"] --> E["XGrammar Split CI/CD Engine"]
  D --> E
  E --> K["C++20 Packed Bitmask Kernel"]
  E --> J["Jump-Forward Prefix"]
  K --> O["100% Schema-Valid Logits"]
  J --> O
```

1. `schema.py` lowers JSON Schemas into a regex AST, builds a Thompson NFA, groups bytes `0..255` into minterms, and creates a byte-level DFA with transition tables and forced single-path prefixes.
2. `engines.py` implements `NaiveScanEngine`, `FSMCachedBitmaskEngine` (Outlines-style per-state masks), and `XGrammarSplitJumpEngine` (context-independent role bitmasks, a first-byte-indexed context-dependent subset, and an adaptive state cache).
3. `cpp/bitmask_apply.cpp` applies packed `uint64_t` bitmasks in place to `float32` logits, using ARM64 NEON bulk `-inf` stores on Apple Silicon and a scalar fallback on x86_64 and Linux.
4. `sampler.py` masks logits before sampling and checks parsed outputs with a pure-Python JSON Schema validator.

## How it was tested

- `build/test_bitmask` runs 56 C++20 checks covering odd vocab sizes (`0`, `1`, `63`, `64`, `65`, `4096`, `32000`, `128256`, `128259`), sparse, dense, all-zero, all-one, and alternating masks, batched masking, and bit-exact preservation of `-0.0f` and `+inf`.
- `pytest` runs 43 tests covering C++, NumPy, and Python bitmask equivalence, valid-token parity across all three engines, schema compilation (nested objects, arrays, enums, booleans, null, nullable `anyOf`, optional fields), jump-forward prefixes, adversarial random-logit validity on all 6 schemas, `inference-contract/v1` validation, and partial or full report rendering.
- Static checks run `ruff check .`, `ruff format --check .`, `mypy --strict src/`, and `clang++ -std=c++20 -O3 -Wall -Wextra -Werror`.
- `scripts/run_colab.py` passed `py_compile` and `--dry-run`. All code cells in `notebooks/colab_constrained_decoding.ipynb` compiled cleanly and the notebook JSON parsed without errors.

## Limits and failures seen

- Timings come from a shared Apple M3 host under heavy background load (`load_avg_1m=29.85`). Microsecond numbers shift with host contention. The `p95` spikes on `xgrammar_split_cold` come from cold cache misses when non-role states fall back to scanning context-dependent and string-prefix buckets.
- Local benchmarks use synthetic BPE-style vocabularies (`backend="fake"`), not Hugging Face tokenizers or real LLM weights.
- `scripts/run_colab.py` (`Qwen/Qwen2.5-1.5B-Instruct`) has not been run on a GPU locally.
- The schema compiler accepts printable safe ASCII strings (`0x20..0x7E` excluding `"` and `\`) without escape decoding (`\"`, `\n`, `\uXXXX`) and assumes bounded nesting without recursive `$ref`.
- In random-logit validity trials, unbounded numeric fields get a mild closing-delimiter nudge after 4 digits so random walks terminate. The nudge never unmasks illegal tokens.
- The 6 benchmark schemas, sample instances, and test fixtures were written by the coding assistant and have not been human-reviewed.

## Credits

Concepts come from Outlines (Willard and Louf, 2023) and XGrammar (Dong et al., 2024). All code is written from scratch under the MIT License (Copyright 2026 Alpesh Shinde).
