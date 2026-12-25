"""Colab Pro GPU benchmark runner plugging llm-constrained-decoding into Qwen2.5-1.5B-Instruct.

Measures unconstrained vs. NaiveScanEngine vs. XGrammarSplitJumpEngine (with
jump-forward decoding) through a Hugging Face ``LogitsProcessor``.

Clone URL: https://github.com/alpeshrocks/llm-constrained-decoding.git

Usage on Colab Pro (CUDA):
    python scripts/run_colab.py --model Qwen/Qwen2.5-1.5B-Instruct --out results/colab_qwen.jsonl

Dry-run wiring check (no GPU, no downloads):
    python scripts/run_colab.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from llm_constrained.bitmask_native import apply_bitmask_f32
from llm_constrained.contract import (
    HardwareInfo,
    InferenceRecord,
    LatencyMetrics,
    ModelInfo,
    QualityMetrics,
    RunConfig,
    utc_now_iso,
    write_jsonl,
)
from llm_constrained.engines import MaskEngine, NaiveScanEngine, XGrammarSplitJumpEngine
from llm_constrained.schema import BENCHMARK_SCHEMAS, compile_json_schema, validate_instance
from llm_constrained.tokenizer_vocab import HuggingFaceVocabAdapter


class ConstrainedDecodingLogitsProcessor:
    """Hugging Face LogitsProcessor applying llm-constrained-decoding bitmasks."""

    def __init__(self, engine: MaskEngine, prompt_len: int) -> None:
        self.engine = engine
        self.prompt_len = prompt_len
        self.state = engine.grammar.start_state
        self.last_len = prompt_len
        self.mask_times_ms: list[float] = []

    def advance_with_token(self, token_id: int) -> None:
        if token_id == self.engine.vocab.eos_token_id:
            return
        tok_bytes = self.engine.vocab.tokens[token_id]
        nxt = self.engine.grammar.advance_bytes(self.state, tok_bytes)
        if nxt >= 0:
            self.state = nxt

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        import torch

        cur_len = int(input_ids.shape[1])
        if cur_len > self.last_len:
            for tid in input_ids[0, self.last_len : cur_len].tolist():
                self.advance_with_token(int(tid))
            self.last_len = cur_len

        t0 = time.perf_counter()
        logits_np = scores[0].detach().float().cpu().numpy().copy()
        if logits_np.shape[0] != self.engine.vocab.size:
            vocab_len = min(logits_np.shape[0], self.engine.vocab.size)
            view = np.ascontiguousarray(logits_np[:vocab_len], dtype=np.float32)
            mask = self.engine.get_bitmask(self.state)
            apply_bitmask_f32(view, mask)
            logits_np[:vocab_len] = view
            logits_np[vocab_len:] = -np.inf
        else:
            apply_bitmask_f32(logits_np, self.engine.get_bitmask(self.state))
        self.mask_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return torch.from_numpy(logits_np).to(device=scores.device, dtype=scores.dtype).unsqueeze(0)


def _generate_with_jump(
    model: Any,
    tokenizer: Any,
    prompt_ids: Any,
    engine: MaskEngine,
    max_new_tokens: int,
    *,
    use_jump_forward: bool,
) -> tuple[str, dict[str, float]]:
    import torch

    state = engine.grammar.start_state
    seq = prompt_ids.clone()
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 0
    step_ms: list[float] = []
    mask_ms: list[float] = []
    llm_passes = 0
    jump_chars = 0
    generated = bytearray()
    t_start = time.perf_counter()

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            if use_jump_forward:
                forced, nxt_state = engine.jump_forward(state)
                if forced:
                    generated.extend(forced)
                    jump_chars += len(forced)
                    state = nxt_state
                    forced_ids = tokenizer.encode(
                        forced.decode("utf-8", errors="ignore"),
                        add_special_tokens=False,
                    )
                    if forced_ids:
                        ext = torch.tensor([forced_ids], device=seq.device, dtype=seq.dtype)
                        seq = torch.cat([seq, ext], dim=1)

            if engine.grammar.is_accepting(state) and not engine.grammar.allowed_first_bytes[state]:
                break

            ts0 = time.perf_counter()
            out = model(seq)
            logits = out.logits[0, -1, :].float().cpu().numpy().copy()
            tm0 = time.perf_counter()
            mask = engine.get_bitmask(state)
            if logits.shape[0] > engine.vocab.size:
                logits[engine.vocab.size :] = -np.inf
            view = np.ascontiguousarray(logits[: engine.vocab.size], dtype=np.float32)
            apply_bitmask_f32(view, mask)
            mask_ms.append((time.perf_counter() - tm0) * 1000.0)
            next_id = int(np.argmax(view))
            step_ms.append((time.perf_counter() - ts0) * 1000.0)
            llm_passes += 1

            if next_id == eos_id:
                break
            tok_bytes = engine.vocab.tokens[next_id]
            generated.extend(tok_bytes)
            nxt = engine.grammar.advance_bytes(state, tok_bytes)
            if nxt < 0:
                break
            state = nxt
            seq = torch.cat([seq, torch.tensor([[next_id]], device=seq.device)], dim=1)

    total_ms = (time.perf_counter() - t_start) * 1000.0
    text = generated.decode("utf-8", errors="replace")
    return text, {
        "total_ms": total_ms,
        "tpot_p50_ms": float(np.percentile(step_ms, 50)) if step_ms else 0.0,
        "tpot_p95_ms": float(np.percentile(step_ms, 95)) if step_ms else 0.0,
        "mask_p50_ms": float(np.percentile(mask_ms, 50)) if mask_ms else 0.0,
        "llm_passes": float(llm_passes),
        "jump_chars": float(jump_chars),
    }


def _check_json_schema(text: str, schema: dict[str, Any]) -> bool:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return False
    ok, _err = validate_instance(parsed, schema)
    return ok


def run_colab(model_name: str, out_path: Path, max_new_tokens: int, dry_run: bool) -> int:
    if dry_run:
        print(
            f"dry-run ok: would benchmark {model_name} across "
            f"{len(BENCHMARK_SCHEMAS)} schemas -> {out_path}"
        )
        return 0

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
    )
    model.eval()
    vocab = HuggingFaceVocabAdapter.from_tokenizer(tokenizer)

    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    mem_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if device == "cuda"
        else 16.0
    )
    hw = HardwareInfo(
        device="cuda" if device == "cuda" else "cpu",
        chip_or_gpu=gpu_name,
        memory_gb=mem_gb,
        theoretical_bw_gbps=300.0 if device == "cuda" else 100.0,
        load_avg_1m=round(float(os.getloadavg()[0]), 3),
        is_simulated=False,
    )

    records: list[InferenceRecord] = []
    for schema_name, schema in BENCHMARK_SCHEMAS.items():
        prompt = (
            f"Return ONLY a valid JSON object matching this schema:\n{json.dumps(schema)}\nJSON:"
        )
        prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
        grammar = compile_json_schema(schema, name=schema_name)

        # 1. Unconstrained greedy baseline.
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        gen_ids = out_ids[0, prompt_ids.shape[1] :]
        text_unc = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        n_tok = max(1, int(gen_ids.shape[0]))
        records.append(
            InferenceRecord(
                run_id=f"colab-unconstrained-{schema_name}",
                timestamp_utc=utc_now_iso(),
                hardware=hw,
                model=ModelInfo(
                    name=model_name,
                    params_m=1500.0,
                    weight_bits=16.0,
                    kv_bits=16.0,
                    backend="pytorch",
                ),
                config=RunConfig(
                    method="unconstrained",
                    calibration_source=schema_name,
                    context_len=int(prompt_ids.shape[1]),
                    extra={"schema": schema_name, "llm_passes": n_tok},
                ),
                quality=QualityMetrics(
                    suite="colab_schema_validity",
                    metric="schema_valid_rate",
                    value=1.0 if _check_json_schema(text_unc, schema) else 0.0,
                    n=1,
                    json_valid_rate=1.0 if _check_json_schema(text_unc, schema) else 0.0,
                ),
                latency=LatencyMetrics(tpot_ms_p50=elapsed_ms / n_tok),
            )
        )

        # 2. NaiveScanEngine and 3. XGrammarSplitJumpEngine (+ jump-forward).
        for engine, jump in (
            (NaiveScanEngine(grammar, vocab), False),
            (XGrammarSplitJumpEngine(grammar, vocab), True),
        ):
            text, stats = _generate_with_jump(
                model,
                tokenizer,
                prompt_ids,
                engine,
                max_new_tokens=max_new_tokens,
                use_jump_forward=jump,
            )
            ok = _check_json_schema(text, schema)
            records.append(
                InferenceRecord(
                    run_id=f"colab-{engine.name}-{schema_name}",
                    timestamp_utc=utc_now_iso(),
                    hardware=hw,
                    model=ModelInfo(
                        name=model_name,
                        params_m=1500.0,
                        weight_bits=16.0,
                        kv_bits=16.0,
                        backend="pytorch",
                    ),
                    config=RunConfig(
                        method=engine.name,
                        calibration_source=schema_name,
                        context_len=int(prompt_ids.shape[1]),
                        extra={
                            "schema": schema_name,
                            "jump_forward": jump,
                            "llm_passes": int(stats["llm_passes"]),
                            "jump_chars": int(stats["jump_chars"]),
                            "mask_p50_ms": round(stats["mask_p50_ms"], 4),
                        },
                    ),
                    quality=QualityMetrics(
                        suite="colab_schema_validity",
                        metric="schema_valid_rate",
                        value=1.0 if ok else 0.0,
                        n=1,
                        json_valid_rate=1.0 if ok else 0.0,
                    ),
                    latency=LatencyMetrics(
                        tpot_ms_p50=round(stats["tpot_p50_ms"], 4),
                        tpot_ms_p95=round(stats["tpot_p95_ms"], 4),
                    ),
                )
            )

    write_jsonl(out_path, records)
    print(f"Wrote {len(records)} Colab records to {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run llm-constrained-decoding on Colab GPU with Qwen2.5."
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out", type=Path, default=Path("results/colab_qwen.jsonl"))
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    return run_colab(args.model, args.out, args.max_new_tokens, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
