"""Shared WER/CER metrics and sarvamai/llm_wer export helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from jiwer import cer as jiwer_cer
from jiwer import wer as jiwer_wer

from indic_asr.text_norm import normalize_transcript


def compute_asr_metrics(references: list[str], hypotheses: list[str]) -> dict[str, float]:
    """Compute both raw (NFC-only) and normalized WER/CER as percentages."""
    if len(references) != len(hypotheses):
        raise ValueError(f"Length mismatch: {len(references)} refs vs {len(hypotheses)} hyps")
    if not references:
        return {"wer": 0.0, "cer": 0.0, "raw_wer": 0.0, "raw_cer": 0.0}

    norm_refs = [normalize_transcript(r) for r in references]
    norm_hyps = [normalize_transcript(h) for h in hypotheses]
    raw_refs = [normalize_transcript(r, strip_punctuation=False, lowercase=False) for r in references]
    raw_hyps = [normalize_transcript(h, strip_punctuation=False, lowercase=False) for h in hypotheses]

    # Guard against empty reference entries in jiwer.
    pairs_norm = [(r, h) for r, h in zip(norm_refs, norm_hyps) if r]
    pairs_raw = [(r, h) for r, h in zip(raw_refs, raw_hyps) if r]

    return {
        "wer": 100.0 * jiwer_wer([r for r, _ in pairs_norm], [h for _, h in pairs_norm]) if pairs_norm else 0.0,
        "cer": 100.0 * jiwer_cer([r for r, _ in pairs_norm], [h for _, h in pairs_norm]) if pairs_norm else 0.0,
        "raw_wer": 100.0 * jiwer_wer([r for r, _ in pairs_raw], [h for _, h in pairs_raw]) if pairs_raw else 0.0,
        "raw_cer": 100.0 * jiwer_cer([r for r, _ in pairs_raw], [h for _, h in pairs_raw]) if pairs_raw else 0.0,
    }


def write_prediction_artifacts(
    out_dir: str | Path,
    records: Iterable[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    """Save predictions.jsonl, llm_wer_input.jsonl, and summary.json."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rows = list(records)
    pred_file = out_path / "predictions.jsonl"
    llm_wer_file = out_path / "llm_wer_input.jsonl"
    summary_file = out_path / "summary.json"

    with pred_file.open("w", encoding="utf-8") as pf, llm_wer_file.open("w", encoding="utf-8") as lf:
        for row in rows:
            pf.write(json.dumps(row, ensure_ascii=False) + "\n")
            lf.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "reference": row["reference"],
                        "hypothesis": row["hypothesis"],
                        "duration_sec": row.get("duration_sec"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
