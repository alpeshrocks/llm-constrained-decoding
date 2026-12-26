"""Report and SVG generator reading strictly from validated JSONL results."""

from __future__ import annotations

import math
from pathlib import Path

from llm_constrained.contract import InferenceRecord, read_jsonl


def _load_if_exists(path: Path) -> list[InferenceRecord]:
    if not path.is_file():
        return []
    return read_jsonl(path)


def _xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


def _fmt_us(val: float) -> str:
    if val >= 1000.0:
        return f"{val / 1000.0:.2f} ms"
    if val >= 100.0:
        return f"{val:.0f} us"
    if val >= 10.0:
        return f"{val:.1f} us"
    return f"{val:.2f} us"


def render_svg(
    out_path: Path,
    mask_records: list[InferenceRecord],
    bitmask_records: list[InferenceRecord],
    jump_records: list[InferenceRecord],
) -> None:
    """Render a clean three-panel SVG summarizing latency and forward passes saved."""
    width = 1040
    height = 460
    bg = "#FAF9F6"
    panel_bg = "#FFFFFF"
    grid = "#E5E2DC"
    ink = "#1C1B18"
    muted = "#635F57"
    colors = {
        "naive_scan": "#B84A39",
        "fsm_cached": "#2C6E91",
        "xgrammar_split_cold": "#D18F2A",
        "xgrammar_split_cached": "#2D7D5F",
        "python_loop": "#B84A39",
        "numpy_unpackbits": "#2C6E91",
        "cpp": "#2D7D5F",
    }

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'font-family="ui-sans-serif, system-ui, -apple-system, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="{bg}"/>',
        f'<text x="32" y="34" font-size="18" font-weight="700" fill="{ink}">'
        "llm-constrained-decoding: mask latency, bitmask apply, and jump-forward savings</text>",
    ]

    host_note = "Measured on host CPU (see results/*.jsonl for load_avg_1m)"
    if mask_records:
        hw = mask_records[0].hardware
        host_note = (
            f"Host: {_xml_escape(hw.chip_or_gpu)} | "
            f"load_avg_1m={hw.load_avg_1m:.2f} | synthetic BPE-style vocabularies"
        )
    parts.append(f'<text x="32" y="54" font-size="11.5" fill="{muted}">{host_note}</text>')

    # Panel 1: Per-step mask latency (log10 us)
    p1_x, p1_y, p1_w, p1_h = 32, 76, 330, 300
    parts.append(
        f'<rect x="{p1_x}" y="{p1_y}" width="{p1_w}" height="{p1_h}" rx="6" '
        f'fill="{panel_bg}" stroke="{grid}"/>'
    )
    parts.append(
        f'<text x="{p1_x + 14}" y="{p1_y + 22}" font-size="12.5" font-weight="600" fill="{ink}">'
        "Per-step mask latency (p50, log scale)</text>"
    )
    if mask_records:
        vocabs = sorted({int(r.config.extra["vocab_size"]) for r in mask_records})
        methods = ["naive_scan", "xgrammar_split_cold", "fsm_cached", "xgrammar_split_cached"]
        labels = {
            "naive_scan": "Naive",
            "xgrammar_split_cold": "XG-cold",
            "fsm_cached": "FSM",
            "xgrammar_split_cached": "XG-cache",
        }
        vals_all = [
            float(r.config.extra["mask_step_p50_us"])
            for r in mask_records
            if float(r.config.extra["mask_step_p50_us"]) > 0
        ]
        log_min = max(-1, math.floor(math.log10(min(vals_all))))
        log_max = math.ceil(math.log10(max(vals_all))) + 0.35
        plot_x, plot_y = p1_x + 48, p1_y + 40
        plot_w, plot_h = p1_w - 64, p1_h - 96

        for exp in range(int(log_min), math.ceil(log_max) + 1):
            frac = (exp - log_min) / (log_max - log_min)
            yy = plot_y + plot_h * (1.0 - frac)
            if yy < plot_y - 2 or yy > plot_y + plot_h + 2:
                continue
            parts.append(
                f'<line x1="{plot_x}" y1="{yy:.1f}" x2="{plot_x + plot_w}" y2="{yy:.1f}" '
                f'stroke="{grid}" stroke-dasharray="2,3"/>'
            )
            lbl = _fmt_us(10.0**exp)
            parts.append(
                f'<text x="{plot_x - 6}" y="{yy + 3.5:.1f}" text-anchor="end" '
                f'font-size="9.5" fill="{muted}">{lbl}</text>'
            )

        lookup = {
            (int(r.config.extra["vocab_size"]), r.config.method): float(
                r.config.extra["mask_step_p50_us"]
            )
            for r in mask_records
        }
        group_w = plot_w / max(1, len(vocabs))
        bar_w = (group_w - 14) / len(methods)
        for vi, vocab in enumerate(vocabs):
            gx = plot_x + vi * group_w + 7
            for mi, method in enumerate(methods):
                v = lookup.get((vocab, method), 0.0)
                if v <= 0:
                    continue
                frac = max(0.02, (math.log10(v) - log_min) / (log_max - log_min))
                bh = min(plot_h, plot_h * frac)
                bx = gx + mi * bar_w
                by = plot_y + plot_h - bh
                parts.append(
                    f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(4, bar_w - 2):.1f}" '
                    f'height="{bh:.1f}" rx="2" fill="{colors[method]}"/>'
                )
            vlabel = f"{vocab // 1024}k" if vocab % 1024 == 0 else f"{vocab // 1000}k"
            parts.append(
                f'<text x="{gx + (len(methods) * bar_w) / 2:.1f}" y="{plot_y + plot_h + 15}" '
                f'text-anchor="middle" font-size="10" fill="{ink}">V={vlabel}</text>'
            )
        # Legend row
        lx = p1_x + 14
        ly = p1_y + p1_h - 20
        for method in methods:
            parts.append(
                f'<rect x="{lx}" y="{ly - 8}" width="9" height="9" rx="1.5" '
                f'fill="{colors[method]}"/>'
            )
            parts.append(
                f'<text x="{lx + 13}" y="{ly}" font-size="9.5" fill="{muted}">'
                f"{labels[method]}</text>"
            )
            lx += 76
    else:
        parts.append(
            f'<text x="{p1_x + p1_w / 2}" y="{p1_y + p1_h / 2}" text-anchor="middle" '
            f'font-size="11" fill="{muted}">No mask_latency.jsonl yet</text>'
        )

    # Panel 2: Bitmask apply kernel (sparse_json_0.5pct, log10 us)
    p2_x, p2_y, p2_w, p2_h = 378, 76, 300, 300
    parts.append(
        f'<rect x="{p2_x}" y="{p2_y}" width="{p2_w}" height="{p2_h}" rx="6" '
        f'fill="{panel_bg}" stroke="{grid}"/>'
    )
    parts.append(
        f'<text x="{p2_x + 14}" y="{p2_y + 22}" font-size="12.5" font-weight="600" fill="{ink}">'
        "Bitmask apply (sparse 0.5%, p50)</text>"
    )
    sparse = [r for r in bitmask_records if r.config.extra.get("pattern") == "sparse_json_0.5pct"]
    if sparse:
        vocabs2 = sorted({int(r.config.extra["vocab_size"]) for r in sparse})
        cpp_method = next(
            (r.config.method for r in sparse if r.config.method.startswith("cpp_")),
            "numpy_fallback",
        )
        series = [
            (cpp_method, "C++20", colors["cpp"]),
            ("numpy_unpackbits", "NumPy", colors["numpy_unpackbits"]),
            ("python_loop", "Python", colors["python_loop"]),
        ]
        vals2 = [
            float(r.config.extra["p50_us"]) for r in sparse if float(r.config.extra["p50_us"]) > 0
        ]
        log_min2 = math.floor(math.log10(min(vals2)))
        log_max2 = math.ceil(math.log10(max(vals2))) + 0.35
        plot_x2, plot_y2 = p2_x + 48, p2_y + 40
        plot_w2, plot_h2 = p2_w - 64, p2_h - 96

        for exp in range(int(log_min2), math.ceil(log_max2) + 1):
            frac = (exp - log_min2) / (log_max2 - log_min2)
            yy = plot_y2 + plot_h2 * (1.0 - frac)
            if yy < plot_y2 - 2 or yy > plot_y2 + plot_h2 + 2:
                continue
            parts.append(
                f'<line x1="{plot_x2}" y1="{yy:.1f}" x2="{plot_x2 + plot_w2}" y2="{yy:.1f}" '
                f'stroke="{grid}" stroke-dasharray="2,3"/>'
            )
            parts.append(
                f'<text x="{plot_x2 - 6}" y="{yy + 3.5:.1f}" text-anchor="end" '
                f'font-size="9.5" fill="{muted}">{_fmt_us(10.0**exp)}</text>'
            )
        lookup2 = {
            (int(r.config.extra["vocab_size"]), r.config.method): float(r.config.extra["p50_us"])
            for r in sparse
        }
        group_w2 = plot_w2 / max(1, len(vocabs2))
        bar_w2 = (group_w2 - 10) / len(series)
        for vi, vocab in enumerate(vocabs2):
            gx = plot_x2 + vi * group_w2 + 5
            for si, (mkey, _mlbl, scol) in enumerate(series):
                v = lookup2.get((vocab, mkey), 0.0)
                if v <= 0:
                    continue
                frac = max(0.02, (math.log10(v) - log_min2) / (log_max2 - log_min2))
                bh = min(plot_h2, plot_h2 * frac)
                bx = gx + si * bar_w2
                by = plot_y2 + plot_h2 - bh
                parts.append(
                    f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(4, bar_w2 - 2):.1f}" '
                    f'height="{bh:.1f}" rx="2" fill="{scol}"/>'
                )
            vlabel = f"{vocab // 1000}k" if vocab != 128259 else "128k+3"
            parts.append(
                f'<text x="{gx + (len(series) * bar_w2) / 2:.1f}" y="{plot_y2 + plot_h2 + 15}" '
                f'text-anchor="middle" font-size="9.5" fill="{ink}">{vlabel}</text>'
            )
        lx2 = p2_x + 24
        ly2 = p2_y + p2_h - 20
        for _mkey, mlbl, scol in series:
            parts.append(
                f'<rect x="{lx2}" y="{ly2 - 8}" width="9" height="9" rx="1.5" fill="{scol}"/>'
            )
            parts.append(
                f'<text x="{lx2 + 13}" y="{ly2}" font-size="9.5" fill="{muted}">{mlbl}</text>'
            )
            lx2 += 82
    else:
        parts.append(
            f'<text x="{p2_x + p2_w / 2}" y="{p2_y + p2_h / 2}" text-anchor="middle" '
            f'font-size="11" fill="{muted}">No bitmask_apply.jsonl yet</text>'
        )

    # Panel 3: Jump-forward forward passes saved (%)
    p3_x, p3_y, p3_w, p3_h = 694, 76, 314, 300
    parts.append(
        f'<rect x="{p3_x}" y="{p3_y}" width="{p3_w}" height="{p3_h}" rx="6" '
        f'fill="{panel_bg}" stroke="{grid}"/>'
    )
    parts.append(
        f'<text x="{p3_x + 14}" y="{p3_y + 22}" font-size="12.5" font-weight="600" fill="{ink}">'
        "Forward passes saved (jump-forward)</text>"
    )
    if jump_records:
        bx_start = p3_x + 126
        bw_max = p3_w - 178
        row_h = (p3_h - 70) / max(1, len(jump_records))
        for idx, rec in enumerate(jump_records):
            name = str(rec.config.extra["schema"])
            pct = float(rec.config.extra["forward_passes_saved_pct"])
            yc = p3_y + 52 + idx * row_h
            bar_len = max(2.0, bw_max * min(100.0, pct) / 100.0)
            parts.append(
                f'<text x="{bx_start - 8}" y="{yc + 4:.1f}" text-anchor="end" '
                f'font-size="9.5" fill="{ink}">{_xml_escape(name)}</text>'
            )
            parts.append(
                f'<rect x="{bx_start}" y="{yc - 7:.1f}" width="{bw_max}" height="14" '
                f'rx="2" fill="#EFECE6"/>'
            )
            parts.append(
                f'<rect x="{bx_start}" y="{yc - 7:.1f}" width="{bar_len:.1f}" height="14" '
                f'rx="2" fill="#2D7D5F"/>'
            )
            parts.append(
                f'<text x="{bx_start + bw_max + 6}" y="{yc + 4:.1f}" font-size="9.5" '
                f'font-weight="600" fill="{ink}">{pct:.1f}%</text>'
            )
        parts.append(
            f'<text x="{p3_x + 14}" y="{p3_y + p3_h - 16}" font-size="9.5" fill="{muted}">'
            "Canonical instances vs greedy BPE token count (V=32k)</text>"
        )
    else:
        parts.append(
            f'<text x="{p3_x + p3_w / 2}" y="{p3_y + p3_h / 2}" text-anchor="middle" '
            f'font-size="11" fill="{muted}">No jump_forward.jsonl yet</text>'
        )

    # Footer note
    parts.append(
        f'<text x="32" y="{height - 20}" font-size="10" fill="{muted}">'
        "Values come from results/*.jsonl (inference-contract/v1). "
        "Synthetic BPE vocabularies; no LLM weights downloaded.</text>"
    )
    parts.append("</svg>\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")


def _load_colab_records(results_dir: Path) -> list[InferenceRecord]:
    colab_dir = results_dir / "colab"
    if not colab_dir.is_dir():
        return []
    records: list[InferenceRecord] = []
    for path in sorted(colab_dir.glob("*.jsonl")):
        records.extend(read_jsonl(path))
    return records


def render_results_markdown(
    mask_records: list[InferenceRecord],
    bitmask_records: list[InferenceRecord],
    jump_records: list[InferenceRecord],
    validity_records: list[InferenceRecord],
    colab_records: list[InferenceRecord] | None = None,
) -> str:
    """Build Markdown tables strictly from loaded JSONL records."""
    lines: list[str] = ["# Measured results", ""]

    if mask_records:
        hw = mask_records[0].hardware
        lines.append(
            f"Measured on `{hw.chip_or_gpu}` ({hw.memory_gb:.0f} GB RAM, "
            f"`load_avg_1m={hw.load_avg_1m:.2f}`, shared host). "
            "Vocabularies are synthetic BPE-style (`backend=fake`)."
        )
        lines.append("")
        lines.append("## Masking engine latency (`results/mask_latency.jsonl`)")
        lines.append("")
        lines.append("| Vocab | Engine | Compile (ms) | Precomp mask KB | p50 | p95 |")
        lines.append("| ---: | --- | ---: | ---: | ---: | ---: |")
        for r in mask_records:
            ex = r.config.extra
            lines.append(
                f"| {ex['vocab_size']} | `{r.config.method}` | {ex['compile_ms']:.2f} "
                f"| {ex['mask_memory_kb']:.1f} "
                f"| {_fmt_us(float(ex['mask_step_p50_us']))} "
                f"| {_fmt_us(float(ex['mask_step_p95_us']))} |"
            )
        lines.append("")

    if bitmask_records:
        lines.append("## Bitmask apply kernel (`results/bitmask_apply.jsonl`)")
        lines.append("")
        lines.append(
            "Pattern `sparse_json_0.5pct` (about 0.5% of tokens allowed, similar to a JSON state)."
        )
        lines.append("")
        lines.append("| Vocab | Impl | p50 | p95 | vs NumPy | vs Python |")
        lines.append("| ---: | --- | ---: | ---: | ---: | ---: |")
        for r in bitmask_records:
            ex = r.config.extra
            if ex.get("pattern") != "sparse_json_0.5pct":
                continue
            lines.append(
                f"| {ex['vocab_size']} | `{r.config.method}` "
                f"| {_fmt_us(float(ex['p50_us']))} | {_fmt_us(float(ex['p95_us']))} "
                f"| {ex['speedup_vs_numpy']:.1f}x | {ex['speedup_vs_python']:.0f}x |"
            )
        lines.append("")

    if jump_records:
        lines.append("## Jump-forward decoding (`results/jump_forward.jsonl`)")
        lines.append("")
        lines.append(
            "| Schema | Total chars | Tokens (no jump) | LLM passes | Jump chars (%) "
            "| Passes saved |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for r in jump_records:
            ex = r.config.extra
            lines.append(
                f"| `{ex['schema']}` | {ex['total_chars']} | {ex['tokens_without_jump']} "
                f"| {ex['llm_forward_passes']} | {ex['jump_forward_pct']:.1f}% "
                f"| {ex['forward_passes_saved_pct']:.1f}% |"
            )
        lines.append("")

    if validity_records:
        lines.append("## Adversarial logit validity (`results/validity.jsonl`)")
        lines.append("")
        lines.append("| Schema | Mode | Engine | Valid rate | Trials |")
        lines.append("| --- | --- | --- | ---: | ---: |")
        for r in validity_records:
            ex = r.config.extra
            q = r.quality
            if q is None:
                continue
            lines.append(
                f"| `{ex['schema']}` | `{ex['mode']}` | `{r.config.method}` "
                f"| {q.value * 100:.1f}% | {q.n} |"
            )
        lines.append("")

    if colab_records:
        hw_gpu = colab_records[0].hardware.chip_or_gpu
        lines.append("## Measured on Colab GPU (real open-weight model)")
        lines.append("")
        lines.append(
            f"Source: `results/colab/*.jsonl`, measured on `{hw_gpu}` (`is_simulated=false`)."
        )
        lines.append("")
        lines.append("| Model | Engine | Schema | Valid rate | TPOT p50 (ms) | LLM passes |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: |")
        for r in colab_records:
            q = r.quality
            lat = r.latency
            ex = r.config.extra
            valid_pct = f"{(q.json_valid_rate or 0.0) * 100:.1f}%" if q else "n/a"
            tpot_str = f"{lat.tpot_ms_p50:.2f}" if lat and lat.tpot_ms_p50 is not None else "n/a"
            passes_str = str(ex.get("llm_passes", "n/a"))
            schema_str = str(ex.get("schema", r.config.calibration_source or "n/a"))
            lines.append(
                f"| `{r.model.name}` | `{r.config.method}` | `{schema_str}` "
                f"| {valid_pct} | {tpot_str} | {passes_str} |"
            )
        lines.append("")

    if not any((mask_records, bitmask_records, jump_records, validity_records, colab_records)):
        lines.append("No result JSONL files found yet. Run `make results` first.")
        lines.append("")

    return "\n".join(lines)


def build_report(results_dir: Path, docs_dir: Path) -> str:
    """Load available JSONL files, render ``docs/mask_latency.svg`` and ``results/RESULTS.md``."""
    mask_records = _load_if_exists(results_dir / "mask_latency.jsonl")
    bitmask_records = _load_if_exists(results_dir / "bitmask_apply.jsonl")
    jump_records = _load_if_exists(results_dir / "jump_forward.jsonl")
    validity_records = _load_if_exists(results_dir / "validity.jsonl")
    colab_records = _load_colab_records(results_dir)

    render_svg(docs_dir / "mask_latency.svg", mask_records, bitmask_records, jump_records)
    md = render_results_markdown(
        mask_records, bitmask_records, jump_records, validity_records, colab_records
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "RESULTS.md").write_text(md, encoding="utf-8")
    return md
