"""Contract validation tests for ``inference-contract/v1``."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from llm_constrained.contract import (
    HardwareInfo,
    InferenceRecord,
    LatencyMetrics,
    ModelInfo,
    RunConfig,
    read_jsonl,
    utc_now_iso,
    write_jsonl,
)


def _sample_record() -> InferenceRecord:
    return InferenceRecord(
        run_id="test-run-1",
        timestamp_utc=utc_now_iso(),
        hardware=HardwareInfo(
            device="cpu",
            chip_or_gpu="Apple M3",
            memory_gb=16.0,
            theoretical_bw_gbps=100.0,
            load_avg_1m=1.25,
            is_simulated=False,
        ),
        model=ModelInfo(
            name="synthetic-bpe-v4096",
            params_m=1.0,
            weight_bits=32.0,
            kv_bits=32.0,
            backend="fake",
        ),
        config=RunConfig(method="xgrammar_split_cached", context_len=1),
        latency=LatencyMetrics(tpot_ms_p50=0.015),
    )


def test_roundtrip_jsonl(tmp_path: Path) -> None:
    rec = _sample_record()
    path = tmp_path / "records.jsonl"
    write_jsonl(path, [rec])
    loaded = read_jsonl(path)
    assert loaded == [rec]


def test_rejects_naive_timestamp() -> None:
    with pytest.raises(ValidationError, match="timezone"):
        InferenceRecord(
            run_id="bad-ts",
            timestamp_utc="2026-01-01T00:00:00",
            hardware=_sample_record().hardware,
            model=_sample_record().model,
            config=_sample_record().config,
        )


def test_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        HardwareInfo(
            device="cpu",
            chip_or_gpu="x",
            memory_gb=8.0,
            theoretical_bw_gbps=50.0,
            load_avg_1m=0.1,
            is_simulated=False,
            unexpected=123,  # type: ignore[call-arg]
        )
