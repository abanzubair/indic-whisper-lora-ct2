#!/usr/bin/env python3
"""Evaluate a Hugging Face Whisper checkpoint (base or merged) on a cached Arrow split.

Measures WER, CER (normalized & raw), Real-Time Factor (RTF), latency, and peak VRAM.
Outputs predictions.jsonl, llm_wer_input.jsonl, and summary.json.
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

from indic_asr.device import detect_device, device_name, peak_memory_mb, preferred_dtype, reset_peak_memory, synchronize
from indic_asr.metrics import compute_asr_metrics, write_prediction_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HF Whisper model on cached Arrow dataset.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Path to cached split, e.g. data/.../valid")
    parser.add_argument("--model", type=str, default="openai/whisper-large-v3-turbo")
    parser.add_argument("--language", type=str, default="hi")
    parser.add_argument("--task", type=str, default="transcribe")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=0, help="0 = evaluate full split")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from datasets import load_from_disk
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if not (args.data_dir / "dataset_info.json").exists():
        raise FileNotFoundError(f"Cached split not found at {args.data_dir}. Run scripts/prepare_data.py first.")

    ds = load_from_disk(str(args.data_dir))
    if args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    device = detect_device(torch)
    dtype = preferred_dtype(torch, device)
    print(f"[load] {args.model} on {device} ({device_name(torch, device)}, {dtype}) | samples={len(ds)}")

    processor = WhisperProcessor.from_pretrained(args.model, language=args.language, task=args.task)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, dtype=dtype).to(device)
    model.eval()
    model.generation_config.language = args.language
    model.generation_config.task = args.task
    model.generation_config.forced_decoder_ids = None

    reset_peak_memory(torch, device)

    references: list[str] = []
    hypotheses: list[str] = []
    records: list[dict[str, Any]] = []
    total_audio_sec = 0.0
    total_infer_sec = 0.0

    # Warmup pass on first item to exclude backend kernel compilation from RTF.
    if len(ds) > 0:
        warm_audio = np.asarray(ds[0]["audio"]["array"], dtype=np.float32)
        warm_in = processor.feature_extractor(warm_audio, sampling_rate=ds[0]["audio"]["sampling_rate"], return_tensors="pt")
        with torch.no_grad():
            _ = model.generate(warm_in.input_features.to(device=device, dtype=dtype), max_new_tokens=32, num_beams=1)
        synchronize(torch, device)

    for start in tqdm(range(0, len(ds), args.batch_size), desc="Evaluating HF Whisper"):
        end = min(start + args.batch_size, len(ds))
        batch = ds.select(range(start, end))

        arrays = [np.asarray(a["array"], dtype=np.float32) for a in batch["audio"]]
        sr = int(batch[0]["audio"]["sampling_rate"])
        durations = [float(len(a) / sr) for a in arrays]
        refs = [str(t) for t in batch["text"]]
        ids = [str(i) for i in batch["id"]]

        inputs = processor.feature_extractor(arrays, sampling_rate=sr, return_tensors="pt")
        input_features = inputs.input_features.to(device=device, dtype=dtype)

        synchronize(torch, device)
        t0 = time.perf_counter()
        with torch.no_grad():
            gen_ids = model.generate(
                input_features,
                max_new_tokens=225,
                num_beams=args.num_beams,
            )
        synchronize(torch, device)
        elapsed = time.perf_counter() - t0

        hyps = processor.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        total_audio_sec += sum(durations)
        total_infer_sec += elapsed

        for sample_id, ref, hyp, dur in zip(ids, refs, hyps, durations):
            references.append(ref)
            hypotheses.append(hyp.strip())
            records.append(
                {
                    "id": sample_id,
                    "reference": ref,
                    "hypothesis": hyp.strip(),
                    "duration_sec": round(dur, 3),
                }
            )

    metrics = compute_asr_metrics(references, hypotheses)
    rtf = total_infer_sec / total_audio_sec if total_audio_sec > 0 else 0.0
    peak_vram_mb = peak_memory_mb(torch, device)

    summary = {
        "backend": "transformers",
        "model": args.model,
        "language": args.language,
        "device": device,
        "device_name": device_name(torch, device),
        "dtype": str(dtype),
        "batch_size": args.batch_size,
        "num_beams": args.num_beams,
        "num_samples": len(records),
        "total_audio_sec": round(total_audio_sec, 2),
        "total_infer_sec": round(total_infer_sec, 2),
        "rtf": round(rtf, 4),
        "speed_x_realtime": round(1.0 / rtf, 2) if rtf > 0 else 0.0,
        "peak_vram_mb": round(peak_vram_mb, 1),
        **{k: round(v, 3) for k, v in metrics.items()},
    }
    write_prediction_artifacts(args.out, records, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
