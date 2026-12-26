# llm-constrained-decoding

This library enforces JSON Schema validity during token generation using a compiled byte-level DFA, XGrammar-style split vocabulary partitioning, jump-forward syntax skipping, and a C++20 packed-bitset logit masking kernel.

## What I found

Every number in this section comes from `results/*.jsonl` (`inference-contract/v1`). Local CPU runs used a shared Apple M3 laptop (`16 GB` RAM, `load_avg_1m=10.19`) with synthetic byte-level BPE-style vocabularies (`backend="fake"`). The Colab GPU table at the bottom used `Qwen/Qwen2.5-1.5B-Instruct` on a `Tesla T4` (`is_simulated=false`).

![Mask latency, bitmask apply kernel, and jump-forward savings](docs/mask_latency.svg)

### Masking engine latency (`results/mask_latency.jsonl`)

At Llama-3 and Qwen-2.5 vocabulary scale (`128,256` tokens), `xgrammar_split_cached` matches `fsm_cached` at `10.0 us` p50 (`888x` faster than `naive_scan` at `8.88 ms`). It compiles `11.7x` faster (`52.78 ms` vs `619.85 ms`) and stores `91x` less precomputed mask memory (`31.3 KB` vs `2849.4 KB`).

| Vocab | Engine | Compile (ms) | Precomp mask KB | p50 | p95 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4096 | `naive_scan` | 0.00 | 0.0 | 293 us | 328 us |
| 4096 | `fsm_cached` | 16.88 | 91.0 | 2.62 us | 3.17 us |
| 4096 | `xgrammar_split_cold` | 1.69 | 1.0 | 10.8 us | 429 us |
| 4096 | `xgrammar_split_cached` | 1.69 | 1.0 | 2.62 us | 2.88 us |
| 32768 | `naive_scan` | 0.00 | 0.0 | 2.45 ms | 2.49 ms |
| 32768 | `fsm_cached` | 144.06 | 728.0 | 4.67 us | 7.33 us |
| 32768 | `xgrammar_split_cold` | 14.33 | 8.0 | 32.7 us | 3.65 ms |
| 32768 | `xgrammar_split_cached` | 14.33 | 8.0 | 4.46 us | 6.47 us |
| 128256 | `naive_scan` | 0.00 | 0.0 | 8.88 ms | 8.95 ms |
| 128256 | `fsm_cached` | 619.85 | 2849.4 | 10.2 us | 20.8 us |
| 128256 | `xgrammar_split_cold` | 52.78 | 31.3 | 157 us | 15.07 ms |
| 128256 | `xgrammar_split_cached` | 52.78 | 31.3 | 10.0 us | 19.9 us |

### Bitmask apply kernel (`results/bitmask_apply.jsonl`)

On the sparse JSON pattern (`sparse_json_0.5pct`, about 0.5% of tokens allowed), the C++20 ARM64 NEON kernel called via `ctypes` applies masks `6.3x` faster than NumPy `unpackbits` and `810x` faster than a Python loop at `128,256` tokens.

| Vocab | Impl | p50 | p95 | vs NumPy | vs Python |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4096 | `cpp_neon-aarch64` | 2.75 us | 4.17 us | 1.3x | 93x |
| 4096 | `numpy_unpackbits` | 3.46 us | 3.84 us | 1.0x | 74x |
| 4096 | `python_loop` | 257 us | 452 us | 0.0x | 1x |
| 32000 | `cpp_neon-aarch64` | 4.75 us | 5.22 us | 3.8x | 450x |
| 32000 | `numpy_unpackbits` | 17.8 us | 24.7 us | 1.0x | 120x |
| 32000 | `python_loop` | 2.14 ms | 2.31 ms | 0.0x | 1x |
| 128256 | `cpp_neon-aarch64` | 10.4 us | 12.2 us | 6.3x | 810x |
| 128256 | `numpy_unpackbits` | 65.8 us | 66.1 us | 1.0x | 128x |
| 128256 | `python_loop` | 8.44 ms | 8.56 ms | 0.0x | 1x |
| 128259 | `cpp_neon-aarch64` | 10.5 us | 10.7 us | 6.3x | 806x |
| 128259 | `numpy_unpackbits` | 66.4 us | 75.4 us | 1.0x | 127x |
| 128259 | `python_loop` | 8.46 ms | 8.64 ms | 0.0x | 1x |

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

### Measured on Colab GPU (real open-weight model)

Source: `results/colab/colab_qwen.jsonl`, measured on `Tesla T4` (`is_simulated=false`). Across all six schemas, unconstrained `Qwen/Qwen2.5-1.5B-Instruct` output passed 0/6 schemas (160 passes each). `xgrammar_split_jump` passed 6/6 schemas and cut forward passes by `53.7%` to `71.4%` compared to `naive_scan`.

| Model | Engine | Schema | Valid rate | TPOT p50 (ms) | LLM passes |
| --- | --- | --- | ---: | ---: | ---: |
| `Qwen/Qwen2.5-1.5B-Instruct` | `unconstrained` | `refund_tool_call` | 0.0% | 53.17 | 160 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `naive_scan` | `refund_tool_call` | 100.0% | 299.70 | 49 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `xgrammar_split_jump` | `refund_tool_call` | 100.0% | 311.02 | 17 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `unconstrained` | `sql_query_tool` | 0.0% | 43.91 | 160 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `naive_scan` | `sql_query_tool` | 100.0% | 260.14 | 45 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `xgrammar_split_jump` | `sql_query_tool` | 100.0% | 246.61 | 15 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `unconstrained` | `ticket_router` | 0.0% | 45.71 | 160 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `naive_scan` | `ticket_router` | 100.0% | 353.37 | 49 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `xgrammar_split_jump` | `ticket_router` | 100.0% | 443.15 | 14 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `unconstrained` | `user_profile_nested` | 0.0% | 42.04 | 160 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `naive_scan` | `user_profile_nested` | 100.0% | 550.61 | 73 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `xgrammar_split_jump` | `user_profile_nested` | 100.0% | 582.37 | 25 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `unconstrained` | `order_items_array` | 0.0% | 45.11 | 160 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `naive_scan` | `order_items_array` | 100.0% | 421.70 | 82 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `xgrammar_split_jump` | `order_items_array` | 100.0% | 432.31 | 38 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `unconstrained` | `tool_dispatch_enum` | 0.0% | 39.11 | 160 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `naive_scan` | `tool_dispatch_enum` | 100.0% | 379.18 | 52 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `xgrammar_split_jump` | `tool_dispatch_enum` | 100.0% | 386.12 | 19 |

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
