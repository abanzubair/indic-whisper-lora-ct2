"""Lightweight unit checks for core text normalization, metrics, and collator logic."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from indic_asr.metrics import compute_asr_metrics, write_prediction_artifacts
from indic_asr.text_norm import normalize_transcript


def test_normalize_transcript_indic() -> None:
    raw = "नमस्ते\u200d, Doctor! आप कैसे हैं।"
    assert normalize_transcript(raw) == "नमस्ते doctor आप कैसे हैं"
    assert normalize_transcript(raw, strip_punctuation=False, lowercase=False) == "नमस्ते, Doctor! आप कैसे हैं।"


def test_compute_asr_metrics_exact_and_mismatch() -> None:
    refs = ["मैं कल दिल्ली जा रहा हूँ।"]
    hyps = ["मैं कल दिल्ली जा रहा हूँ"]
    scores = compute_asr_metrics(refs, hyps)
    assert scores["wer"] == 0.0
    assert scores["cer"] == 0.0
    assert scores["raw_wer"] > 0.0


def test_write_prediction_artifacts() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "run"
        write_prediction_artifacts(
            out,
            [{"id": "utt_1", "reference": "नमस्ते", "hypothesis": "नमस्ते", "duration_sec": 1.2}],
            {"wer": 0.0, "cer": 0.0},
        )
        assert (out / "predictions.jsonl").exists()
        assert (out / "llm_wer_input.jsonl").exists()
        assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["wer"] == 0.0
