"""Partial and full report rendering tests."""

from __future__ import annotations

from pathlib import Path

from llm_constrained.bench import bench_jump_forward
from llm_constrained.report import build_report


def test_empty_report_rendering(tmp_path: Path) -> None:
    results = tmp_path / "results"
    docs = tmp_path / "docs"
    md = build_report(results, docs)
    assert "No result JSONL files found yet" in md
    svg = (docs / "mask_latency.svg").read_text(encoding="utf-8")
    assert svg.startswith("<svg ")
    assert "No mask_latency.jsonl yet" in svg


def test_partial_report_rendering(tmp_path: Path) -> None:
    results = tmp_path / "results"
    docs = tmp_path / "docs"
    bench_jump_forward(results / "jump_forward.jsonl", vocab_size=4096)
    md = build_report(results, docs)
    assert "Jump-forward decoding" in md
    assert "refund_tool_call" in md
    svg = (docs / "mask_latency.svg").read_text(encoding="utf-8")
    assert "refund_tool_call" in svg
