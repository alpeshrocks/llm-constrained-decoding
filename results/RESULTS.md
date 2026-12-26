# Measured results

Measured on `Apple M3` (16 GB RAM, `load_avg_1m=10.19`, shared host). Vocabularies are synthetic BPE-style (`backend=fake`).

## Masking engine latency (`results/mask_latency.jsonl`)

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

## Bitmask apply kernel (`results/bitmask_apply.jsonl`)

Pattern `sparse_json_0.5pct` (about 0.5% of tokens allowed, similar to a JSON state).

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

## Jump-forward decoding (`results/jump_forward.jsonl`)

| Schema | Total chars | Tokens (no jump) | LLM passes | Jump chars (%) | Passes saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| `refund_tool_call` | 137 | 28 | 9 | 72.3% | 67.9% |
| `sql_query_tool` | 135 | 43 | 20 | 69.6% | 53.5% |
| `ticket_router` | 141 | 38 | 19 | 67.4% | 50.0% |
| `user_profile_nested` | 210 | 87 | 31 | 69.5% | 64.4% |
| `order_items_array` | 167 | 50 | 20 | 64.1% | 60.0% |
| `tool_dispatch_enum` | 145 | 57 | 19 | 64.1% | 66.7% |

## Adversarial logit validity (`results/validity.jsonl`)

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

## Measured on Colab GPU (real open-weight model)

Source: `results/colab/*.jsonl`, measured on `Tesla T4` (`is_simulated=false`).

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
