"""Command-line entry point for ``llm-constrained``."""

from __future__ import annotations

import argparse
from pathlib import Path

from llm_constrained.bench import run_all_benchmarks
from llm_constrained.bitmask_native import kernel_variant
from llm_constrained.engines import XGrammarSplitJumpEngine
from llm_constrained.report import build_report
from llm_constrained.sampler import generate_constrained, measure_jump_forward_on_instance
from llm_constrained.schema import BENCHMARK_SCHEMAS, SAMPLE_INSTANCES, compile_json_schema
from llm_constrained.tokenizer_vocab import build_synthetic_bpe_vocab


def _cmd_demo() -> int:
    vocab = build_synthetic_bpe_vocab(vocab_size=4096, seed=42)
    schema_name = "refund_tool_call"
    grammar = compile_json_schema(BENCHMARK_SCHEMAS[schema_name], name=schema_name)
    engine = XGrammarSplitJumpEngine(grammar, vocab)

    sample = generate_constrained(
        engine,
        seed=7,
        mode="illegal_plus100",
        max_steps=192,
        use_jump_forward=True,
    )
    jump_stats = measure_jump_forward_on_instance(grammar, vocab, SAMPLE_INSTANCES[schema_name])

    print(f"kernel_variant={kernel_variant()}")
    print(f"schema={schema_name} states={grammar.num_states} vocab={vocab.size}")
    print(
        f"partition: ci={engine.ctx_independent_count} "
        f"cd={engine.ctx_dependent_count} pruned={engine.pruned_count}"
    )
    print(f"adversarial_sample_valid_json={sample.valid_json} schema_valid={sample.schema_valid}")
    print(f"illegal_tokens_blocked={sample.illegal_tokens_blocked}")
    print(f"sample_output={sample.text}")
    print(
        f"canonical_jump_forward: tokens_no_jump={jump_stats['tokens_without_jump']} "
        f"llm_passes={jump_stats['llm_forward_passes']} "
        f"saved={jump_stats['forward_passes_saved_pct']:.1f}%"
    )
    return 0 if sample.valid_json and sample.schema_valid else 1


def _cmd_bench(results_dir: Path, docs_dir: Path) -> int:
    run_all_benchmarks(results_dir)
    build_report(results_dir, docs_dir)
    print(
        f"Wrote benchmark JSONL files to {results_dir} and SVG to {docs_dir / 'mask_latency.svg'}"
    )
    return 0


def _cmd_report(results_dir: Path, docs_dir: Path) -> int:
    build_report(results_dir, docs_dir)
    print(f"Updated {results_dir / 'RESULTS.md'} and {docs_dir / 'mask_latency.svg'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-constrained",
        description="JSON Schema constrained decoding engine with C++20 bitmask kernels.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run an offline constrained-decoding demo.")

    p_bench = sub.add_parser("bench", help="Run all benchmarks and regenerate report + SVG.")
    p_bench.add_argument("--results-dir", type=Path, default=Path("results"))
    p_bench.add_argument("--docs-dir", type=Path, default=Path("docs"))

    p_rep = sub.add_parser("report", help="Regenerate RESULTS.md and SVG from JSONL results.")
    p_rep.add_argument("--results-dir", type=Path, default=Path("results"))
    p_rep.add_argument("--docs-dir", type=Path, default=Path("docs"))

    args = parser.parse_args(argv)
    if args.command == "demo":
        return _cmd_demo()
    if args.command == "bench":
        return _cmd_bench(args.results_dir, args.docs_dir)
    if args.command == "report":
        return _cmd_report(args.results_dir, args.docs_dir)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
