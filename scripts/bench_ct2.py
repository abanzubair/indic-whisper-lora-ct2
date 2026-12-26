#!/usr/bin/env python3
"""Benchmark a CTranslate2 Whisper checkpoint using faster-whisper (+ optional Silero VAD).

Reads strictly from a cached Arrow split (zero streaming). Outputs predictions.jsonl,
llm_wer_input.jsonl, and summary.json with WER/CER, RTF, latency p50/p95, and VRAM.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from indic_asr.metrics import compute_asr_metrics, write_prediction_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark faster-whisper (CTranslate2) on cached Arrow split.")
    parser.add_argument("--model-dir", type=str, required=True, help="CTranslate2 directory or faster-whisper model ID")
    parser.add_argument("--data-dir", type=Path, required=True, help="Path to cached split, e.g. data/.../valid")
    parser.add_argument("--language", type=str, default="hi")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--compute-type", type=str, default="int8_float16")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--vad", action="store_true", help="Enable built-in Silero VAD filter")
    parser.add_argument("--max-samples", type=int, default=0, help="0 = benchmark full split")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from datasets import load_from_disk
    from faster_whisper import WhisperModel

    if not (args.data_dir / "dataset_info.json").exists():
        raise FileNotFoundError(f"Cached split not found at {args.data_dir}. Run scripts/prepare_data.py first.")

    device = args.device
    if device == "auto":
        # CTranslate2 supports NVIDIA CUDA and CPU (not Intel XPU).
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

    compute_type = args.compute_type
    if device == "cpu" and compute_type in {"float16", "int8_float16", "bfloat16", "int8_bfloat16"}:
        compute_type = "int8"
        print(f"[info] CPU device selected; switching compute_type -> {compute_type}")

    ds = load_from_disk(str(args.data_dir))
    if args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    print(f"[load] faster-whisper {args.model_dir} | device={device} compute_type={compute_type} vad={args.vad}")
    model = WhisperModel(args.model_dir, device=device, compute_type=compute_type)

    references: list[str] = []
    hypotheses: list[str] = []
    records: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    total_audio_sec = 0.0
    total_infer_sec = 0.0

    # Warmup call so RTF excludes lazy init.
    if len(ds) > 0:
        warm_arr = np.asarray(ds[0]["audio"]["array"], dtype=np.float32)
        segs, _ = model.transcribe(
            warm_arr,
            language=args.language,
            beam_size=args.beam_size,
            condition_on_previous_text=False,
            vad_filter=args.vad,
        )
        _ = list(segs)

    for row in tqdm(ds, desc="Benchmarking CTranslate2"):
        arr = np.asarray(row["audio"]["array"], dtype=np.float32)
        sr = int(row["audio"]["sampling_rate"])
        dur = float(arr.size / sr)
        ref = str(row["text"])
        sample_id = str(row["id"])

        t0 = time.perf_counter()
        segments, _info = model.transcribe(
            arr,
            language=args.language,
            task="transcribe",
            beam_size=args.beam_size,
            condition_on_previous_text=False,
            vad_filter=args.vad,
        )
        hyp = " ".join(seg.text.strip() for seg in segments).strip()
        elapsed = time.perf_counter() - t0

        total_audio_sec += dur
        total_infer_sec += elapsed
        latencies_ms.append(elapsed * 1000.0)
        references.append(ref)
        hypotheses.append(hyp)
        records.append(
            {
                "id": sample_id,
                "reference": ref,
                "hypothesis": hyp,
                "duration_sec": round(dur, 3),
                "latency_ms": round(elapsed * 1000.0, 2),
            }
        )

    metrics = compute_asr_metrics(references, hypotheses)
    rtf = total_infer_sec / total_audio_sec if total_audio_sec > 0 else 0.0
    p50_ms = float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0

    summary = {
        "backend": "faster-whisper",
        "model_dir": args.model_dir,
        "language": args.language,
        "device": device,
        "compute_type": compute_type,
        "beam_size": args.beam_size,
        "vad_filter": args.vad,
        "num_samples": len(records),
        "total_audio_sec": round(total_audio_sec, 2),
        "total_infer_sec": round(total_infer_sec, 2),
        "rtf": round(rtf, 4),
        "speed_x_realtime": round(1.0 / rtf, 2) if rtf > 0 else 0.0,
        "latency_p50_ms": round(p50_ms, 1),
        "latency_p95_ms": round(p95_ms, 1),
        **{k: round(v, 3) for k, v in metrics.items()},
    }
    write_prediction_artifacts(args.out, records, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
