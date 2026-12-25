# Measured results

Measured on `Apple M3` (16 GB RAM, `load_avg_1m=29.85`, shared host). Vocabularies are synthetic BPE-style (`backend=fake`).

## Masking engine latency (`results/mask_latency.jsonl`)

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

## Bitmask apply kernel (`results/bitmask_apply.jsonl`)

Pattern `sparse_json_0.5pct` (about 0.5% of tokens allowed, similar to a JSON state).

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
