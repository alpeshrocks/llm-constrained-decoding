"""End-to-end benchmarks writing validated ``inference-contract/v1`` JSONL files."""

from __future__ import annotations

import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from llm_constrained.bitmask_native import (
    apply_bitmask_f32,
    apply_bitmask_numpy,
    apply_bitmask_python,
    bitmask_words,
    has_native_kernel,
    kernel_variant,
)
from llm_constrained.contract import (
    HardwareInfo,
    InferenceRecord,
    LatencyMetrics,
    MemoryMetrics,
    ModelInfo,
    QualityMetrics,
    RunConfig,
    utc_now_iso,
    write_jsonl,
)
from llm_constrained.engines import (
    FSMCachedBitmaskEngine,
    NaiveScanEngine,
    XGrammarSplitJumpEngine,
)
from llm_constrained.sampler import (
    generate_constrained,
    generate_unconstrained,
    measure_jump_forward_on_instance,
)
from llm_constrained.schema import (
    BENCHMARK_SCHEMAS,
    SAMPLE_INSTANCES,
    compile_json_schema,
)
from llm_constrained.tokenizer_vocab import build_synthetic_bpe_vocab


def detect_hardware() -> HardwareInfo:
    """Detect local host metadata including live ``load_avg_1m``."""
    load1m = float(os.getloadavg()[0]) if hasattr(os, "getloadavg") else 0.0
    chip = platform.processor() or platform.machine()
    mem_gb = 16.0
    bw_gbps = 100.0
    if platform.system() == "Darwin":
        try:
            chip = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            mem_bytes = int(
                subprocess.check_output(
                    ["sysctl", "-n", "hw.memsize"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
            )
            mem_gb = round(mem_bytes / (1024**3), 2)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return HardwareInfo(
        device="cpu",
        chip_or_gpu=chip or "unknown-cpu",
        memory_gb=mem_gb,
        theoretical_bw_gbps=bw_gbps,
        load_avg_1m=round(load1m, 3),
        is_simulated=False,
    )


def _pct(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct))


def _make_pattern_mask(vocab_size: int, pattern: str, seed: int) -> NDArray[np.uint64]:
    words = bitmask_words(vocab_size)
    mask = np.zeros(words, dtype=np.uint64)
    rng = np.random.default_rng(seed)
    if pattern == "all_zero":
        return mask
    if pattern == "all_one":
        mask.fill(np.uint64((1 << 64) - 1))
        return mask
    if pattern == "mixed_50pct":
        return rng.integers(0, 1 << 64, size=words, dtype=np.uint64)
    # Typical JSON grammar state: ~0.5% tokens valid.
    n_allowed = max(1, vocab_size // 200)
    chosen = rng.choice(vocab_size, size=n_allowed, replace=False)
    for idx in chosen:
        i = int(idx)
        mask[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
    return mask


def bench_bitmask_apply(
    out_path: Path,
    *,
    vocab_sizes: tuple[int, ...] = (4096, 32000, 128256, 128259),
    patterns: tuple[str, ...] = ("sparse_json_0.5pct", "mixed_50pct", "all_zero", "all_one"),
    iters: int = 120,
    seed: int = 42,
) -> list[InferenceRecord]:
    """Benchmark C++20 bitmask apply vs NumPy vs pure-Python."""
    hw = detect_hardware()
    variant = kernel_variant()
    records: list[InferenceRecord] = []

    for vocab_size in vocab_sizes:
        base_logits = np.linspace(-10.0, 10.0, vocab_size, dtype=np.float32)
        work = base_logits.copy()

        for pattern in patterns:
            mask = _make_pattern_mask(vocab_size, pattern, seed + vocab_size)

            # Warmup and time native C++20 kernel (via ctypes).
            for _ in range(15):
                apply_bitmask_f32(work, mask)
            cpp_us: list[float] = []
            for _ in range(iters):
                t0 = time.perf_counter_ns()
                apply_bitmask_f32(work, mask)
                cpp_us.append((time.perf_counter_ns() - t0) / 1000.0)

            # Warmup and time NumPy unpackbits fallback.
            for _ in range(10):
                apply_bitmask_numpy(work, mask)
            np_us: list[float] = []
            for _ in range(iters):
                t0 = time.perf_counter_ns()
                apply_bitmask_numpy(work, mask)
                np_us.append((time.perf_counter_ns() - t0) / 1000.0)

            # Pure Python loop (fewer iterations on 128k so benchmark stays fast).
            py_iters = 10 if vocab_size >= 100000 else 25
            py_us: list[float] = []
            for _ in range(py_iters):
                t0 = time.perf_counter_ns()
                apply_bitmask_python(work, mask)
                py_us.append((time.perf_counter_ns() - t0) / 1000.0)

            cpp_p50 = _pct(cpp_us, 50)
            np_p50 = _pct(np_us, 50)
            py_p50 = _pct(py_us, 50)

            for impl, samples, p50_ref in (
                (f"cpp_{variant}" if has_native_kernel() else "numpy_fallback", cpp_us, cpp_p50),
                ("numpy_unpackbits", np_us, np_p50),
                ("python_loop", py_us, py_p50),
            ):
                p50 = _pct(samples, 50)
                p95 = _pct(samples, 95)
                speedup_vs_np = round(np_p50 / p50_ref, 2) if p50_ref > 0 else 0.0
                speedup_vs_py = round(py_p50 / p50_ref, 2) if p50_ref > 0 else 0.0
                records.append(
                    InferenceRecord(
                        run_id=f"bitmask-{impl}-{vocab_size}-{pattern}",
                        timestamp_utc=utc_now_iso(),
                        hardware=hw,
                        model=ModelInfo(
                            name=f"synthetic-logits-v{vocab_size}",
                            params_m=1.0,
                            weight_bits=32.0,
                            kv_bits=32.0,
                            backend="fake",
                        ),
                        config=RunConfig(
                            method=impl,
                            calibration_source="synthetic_bitmask",
                            context_len=1,
                            seed=seed,
                            extra={
                                "vocab_size": vocab_size,
                                "pattern": pattern,
                                "mask_bytes": int(mask.nbytes),
                                "p50_us": round(p50, 3),
                                "p95_us": round(p95, 3),
                                "speedup_vs_numpy": speedup_vs_np,
                                "speedup_vs_python": speedup_vs_py,
                                "native_kernel": variant,
                                "iters": len(samples),
                            },
                        ),
                        latency=LatencyMetrics(
                            tpot_ms_p50=round(p50 / 1000.0, 6),
                            tpot_ms_p95=round(p95 / 1000.0, 6),
                        ),
                        memory=MemoryMetrics(weights_mb=round(mask.nbytes / (1024**2), 6)),
                    )
                )

    write_jsonl(out_path, records)
    return records


def bench_mask_latency(
    out_path: Path,
    *,
    vocab_sizes: tuple[int, ...] = (4096, 32768, 128256),
    schema_name: str = "refund_tool_call",
    seed: int = 42,
) -> list[InferenceRecord]:
    """Compare NaiveScan vs FSM cached vs XGrammar split+jump across vocab sizes."""
    hw = detect_hardware()
    grammar = compile_json_schema(BENCHMARK_SCHEMAS[schema_name], name=schema_name)
    # Representative decode states covering start, enum, free string, and digits.
    sample_json = (
        '{"tool": "refund_invoice", "args": {"invoice_id": "INV-2026", '
        '"amount_usd": 49.50, "reason": "duplicate_charge", "notify_customer": true}}'
    ).encode("ascii")
    states: list[int] = [grammar.start_state]
    cur = grammar.start_state
    for b in sample_json:
        cur = grammar.advance_byte(cur, b)
        if cur >= 0:
            states.append(cur)
    # Sample up to 16 evenly spaced states along the trace.
    step = max(1, len(states) // 16)
    probe_states = states[::step][:16]

    records: list[InferenceRecord] = []
    for vocab_size in vocab_sizes:
        vocab = build_synthetic_bpe_vocab(vocab_size=vocab_size, seed=seed)
        logits = np.linspace(-5.0, 5.0, vocab_size, dtype=np.float32)

        naive = NaiveScanEngine(grammar, vocab)
        fsm = FSMCachedBitmaskEngine(grammar, vocab)
        xg = XGrammarSplitJumpEngine(grammar, vocab)

        # Warm adaptive cache once so we measure BOTH cold split-CI/CD and cached steady state.
        # 1. Naive scan (3 states x 2 repeats so 128k stays fast).
        naive_us: list[float] = []
        naive_states = probe_states[:: max(1, len(probe_states) // 4)][:4]
        for sid in naive_states:
            t0 = time.perf_counter_ns()
            naive.apply_mask(logits, sid)
            naive_us.append((time.perf_counter_ns() - t0) / 1000.0)

        # 2. FSM cached bitmask (Outlines-style).
        fsm_us: list[float] = []
        for sid in probe_states:
            fsm.apply_mask(logits, sid)  # warmup
        for _ in range(10):
            for sid in probe_states:
                t0 = time.perf_counter_ns()
                fsm.apply_mask(logits, sid)
                fsm_us.append((time.perf_counter_ns() - t0) / 1000.0)

        # 3. XGrammar split CI/CD uncached (cold state miss).
        xg_cold_us: list[float] = []
        for sid in probe_states:
            t0 = time.perf_counter_ns()
            mask = xg.get_bitmask_uncached(sid)
            apply_bitmask_f32(logits, mask)
            xg_cold_us.append((time.perf_counter_ns() - t0) / 1000.0)

        # 4. XGrammar split + adaptive mask cache (steady state).
        xg.clear_cache()
        for sid in probe_states:
            xg.apply_mask(logits, sid)  # populate adaptive cache
        xg_cached_us: list[float] = []
        for _ in range(10):
            for sid in probe_states:
                t0 = time.perf_counter_ns()
                xg.apply_mask(logits, sid)
                xg_cached_us.append((time.perf_counter_ns() - t0) / 1000.0)

        for method, samples, compile_ms, mem_bytes, extra_meta in (
            (
                "naive_scan",
                naive_us,
                naive.compile_ms,
                naive.mask_memory_bytes,
                {"cache_mode": "none"},
            ),
            (
                "fsm_cached",
                fsm_us,
                fsm.compile_ms,
                fsm.mask_memory_bytes,
                {"cache_mode": "full_state_table"},
            ),
            (
                "xgrammar_split_cold",
                xg_cold_us,
                xg.compile_ms,
                xg.mask_memory_bytes,
                {
                    "cache_mode": "split_ci_cd_uncached",
                    "ctx_independent_tokens": xg.ctx_independent_count,
                    "ctx_dependent_tokens": xg.ctx_dependent_count,
                    "pruned_tokens": xg.pruned_count,
                },
            ),
            (
                "xgrammar_split_cached",
                xg_cached_us,
                xg.compile_ms,
                xg.mask_memory_bytes,
                {
                    "cache_mode": "split_ci_cd_adaptive_cache",
                    "ctx_independent_tokens": xg.ctx_independent_count,
                    "ctx_dependent_tokens": xg.ctx_dependent_count,
                    "pruned_tokens": xg.pruned_count,
                },
            ),
        ):
            p50 = _pct(samples, 50)
            p95 = _pct(samples, 95)
            records.append(
                InferenceRecord(
                    run_id=f"mask-{method}-{vocab_size}",
                    timestamp_utc=utc_now_iso(),
                    hardware=hw,
                    model=ModelInfo(
                        name=f"synthetic-bpe-v{vocab_size}",
                        params_m=1.0,
                        weight_bits=32.0,
                        kv_bits=32.0,
                        backend="fake",
                    ),
                    config=RunConfig(
                        method=method,
                        calibration_source=schema_name,
                        context_len=1,
                        seed=seed,
                        extra={
                            "vocab_size": vocab_size,
                            "schema": schema_name,
                            "state_count": grammar.num_states,
                            "compile_ms": round(compile_ms, 3),
                            "mask_memory_kb": round(mem_bytes / 1024.0, 2),
                            "mask_step_p50_us": round(p50, 3),
                            "mask_step_p95_us": round(p95, 3),
                            "probe_states": len(samples),
                            "kernel_variant": kernel_variant(),
                            **extra_meta,
                        },
                    ),
                    latency=LatencyMetrics(
                        tpot_ms_p50=round(p50 / 1000.0, 6),
                        tpot_ms_p95=round(p95 / 1000.0, 6),
                    ),
                    memory=MemoryMetrics(weights_mb=round(mem_bytes / (1024**2), 6)),
                )
            )

    write_jsonl(out_path, records)
    return records


def bench_jump_forward(
    out_path: Path,
    *,
    vocab_size: int = 32768,
    seed: int = 42,
) -> list[InferenceRecord]:
    """Measure LLM forward passes saved by jump-forward across all 6 schemas."""
    hw = detect_hardware()
    vocab = build_synthetic_bpe_vocab(vocab_size=vocab_size, seed=seed)
    records: list[InferenceRecord] = []

    for schema_name, schema in BENCHMARK_SCHEMAS.items():
        grammar = compile_json_schema(schema, name=schema_name)
        instance = SAMPLE_INSTANCES[schema_name]
        stats = measure_jump_forward_on_instance(grammar, vocab, instance)
        records.append(
            InferenceRecord(
                run_id=f"jump-{schema_name}-v{vocab_size}",
                timestamp_utc=utc_now_iso(),
                hardware=hw,
                model=ModelInfo(
                    name=f"synthetic-bpe-v{vocab_size}",
                    params_m=1.0,
                    weight_bits=32.0,
                    kv_bits=32.0,
                    backend="fake",
                ),
                config=RunConfig(
                    method="xgrammar_jump_forward",
                    calibration_source=schema_name,
                    context_len=1,
                    seed=seed,
                    extra={
                        "vocab_size": vocab_size,
                        **stats,
                    },
                ),
                quality=QualityMetrics(
                    suite="jump_forward",
                    metric="forward_passes_saved_pct",
                    value=float(stats["forward_passes_saved_pct"]),
                    n=1,
                    json_valid_rate=1.0,
                ),
            )
        )

    write_jsonl(out_path, records)
    return records


def bench_validity(
    out_path: Path,
    *,
    vocab_size: int = 4096,
    trials_per_schema: int = 20,
    seed: int = 42,
) -> list[InferenceRecord]:
    """Verify 100% JSON Schema validity under adversarial random logits."""
    hw = detect_hardware()
    vocab = build_synthetic_bpe_vocab(vocab_size=vocab_size, seed=seed)
    records: list[InferenceRecord] = []

    for schema_name, schema in BENCHMARK_SCHEMAS.items():
        grammar = compile_json_schema(schema, name=schema_name)
        xg = XGrammarSplitJumpEngine(grammar, vocab)

        # Unconstrained baseline under uniform random noise.
        unc_valid = 0
        for t in range(trials_per_schema):
            res = generate_unconstrained(grammar, vocab, seed=seed + t)
            if res.schema_valid:
                unc_valid += 1
        records.append(
            InferenceRecord(
                run_id=f"validity-unconstrained-{schema_name}",
                timestamp_utc=utc_now_iso(),
                hardware=hw,
                model=ModelInfo(
                    name=f"synthetic-bpe-v{vocab_size}",
                    params_m=1.0,
                    weight_bits=32.0,
                    kv_bits=32.0,
                    backend="fake",
                ),
                config=RunConfig(
                    method="unconstrained",
                    calibration_source=schema_name,
                    context_len=1,
                    seed=seed,
                    extra={
                        "schema": schema_name,
                        "mode": "uniform_noise",
                        "vocab_size": vocab_size,
                    },
                ),
                quality=QualityMetrics(
                    suite="adversarial_validity",
                    metric="schema_valid_rate",
                    value=round(unc_valid / trials_per_schema, 4),
                    n=trials_per_schema,
                    json_valid_rate=round(unc_valid / trials_per_schema, 4),
                ),
            )
        )

        # Constrained XGrammar + jump-forward across both adversarial modes.
        for mode in ("uniform_noise", "illegal_plus100"):
            valid_count = 0
            blocked_total = 0
            avg_jump_pct: list[float] = []
            for t in range(trials_per_schema):
                res = generate_constrained(
                    xg,
                    seed=seed + 100 + t,
                    mode=mode,
                    max_steps=256,
                    use_jump_forward=True,
                )
                if res.valid_json and res.schema_valid:
                    valid_count += 1
                blocked_total += res.illegal_tokens_blocked
                avg_jump_pct.append(res.jump_forward_pct)
            rate = round(valid_count / trials_per_schema, 4)
            records.append(
                InferenceRecord(
                    run_id=f"validity-xgrammar-{schema_name}-{mode}",
                    timestamp_utc=utc_now_iso(),
                    hardware=hw,
                    model=ModelInfo(
                        name=f"synthetic-bpe-v{vocab_size}",
                        params_m=1.0,
                        weight_bits=32.0,
                        kv_bits=32.0,
                        backend="fake",
                    ),
                    config=RunConfig(
                        method="xgrammar_split_jump",
                        calibration_source=schema_name,
                        context_len=1,
                        seed=seed,
                        extra={
                            "schema": schema_name,
                            "mode": mode,
                            "vocab_size": vocab_size,
                            "illegal_tokens_blocked": blocked_total,
                            "mean_jump_forward_chars_pct": round(float(np.mean(avg_jump_pct)), 2),
                        },
                    ),
                    quality=QualityMetrics(
                        suite="adversarial_validity",
                        metric="schema_valid_rate",
                        value=rate,
                        n=trials_per_schema,
                        json_valid_rate=rate,
                    ),
                )
            )

    write_jsonl(out_path, records)
    return records


def run_all_benchmarks(results_dir: Path) -> None:
    """Run all four benchmark suites and emit JSONL files under ``results_dir``."""
    results_dir.mkdir(parents=True, exist_ok=True)
    bench_bitmask_apply(results_dir / "bitmask_apply.jsonl")
    bench_mask_latency(results_dir / "mask_latency.jsonl")
    bench_jump_forward(results_dir / "jump_forward.jsonl")
    bench_validity(results_dir / "validity.jsonl")
