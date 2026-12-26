#!/usr/bin/env python3
"""Merge a trained LoRA adapter into Whisper FP16 weights and export to CTranslate2."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from indic_asr.device import detect_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Whisper LoRA adapter and convert to CTranslate2.")
    parser.add_argument("--base-model", type=str, default="openai/whisper-large-v3-turbo")
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--processor-dir", type=Path, default=None, help="Defaults to <adapter-dir>/../processor")
    parser.add_argument("--merged-dir", type=Path, required=True)
    parser.add_argument("--ct2-dir", type=Path, required=True)
    parser.add_argument(
        "--quantization",
        type=str,
        default="int8_float16",
        choices=["float32", "float16", "int8", "int8_float16", "int8_bfloat16"],
    )
    parser.add_argument("--language", type=str, default="hi")
    parser.add_argument("--task", type=str, default="transcribe")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    proc_source = args.processor_dir or (args.adapter_dir.parent / "processor")
    if not proc_source.exists():
        proc_source = args.base_model

    if args.merged_dir.exists() and args.overwrite:
        shutil.rmtree(args.merged_dir)

    if not (args.merged_dir / "config.json").exists():
        device = detect_device(torch)
        # Merge runs on CPU RAM; use fp32 on CPU/XPU hosts to avoid slow/unsupported CPU half-precision matmuls.
        dtype = torch.float16 if device == "cuda" else torch.float32
        print(f"[merge] Loading {args.base_model} in {dtype} (detected {device}) and merging {args.adapter_dir} ...")
        base_model = WhisperForConditionalGeneration.from_pretrained(args.base_model, dtype=dtype)
        peft_model = PeftModel.from_pretrained(base_model, str(args.adapter_dir))
        merged = peft_model.merge_and_unload()
        merged.config.use_cache = True
        merged.generation_config.language = args.language
        merged.generation_config.task = args.task
        merged.generation_config.forced_decoder_ids = None

        args.merged_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(args.merged_dir), safe_serialization=True)

        processor = WhisperProcessor.from_pretrained(str(proc_source), language=args.language, task=args.task)
        processor.save_pretrained(str(args.merged_dir))
        print(f"[merge] Saved merged checkpoint -> {args.merged_dir}")
    else:
        print(f"[skip] Merged checkpoint already exists at {args.merged_dir}")

    if args.ct2_dir.exists() and args.overwrite:
        shutil.rmtree(args.ct2_dir)

    # Copy tokenizer/preprocessor files that actually exist in merged_dir.
    copy_candidates = ["tokenizer.json", "preprocessor_config.json", "vocabulary.json"]
    copy_files = [f for f in copy_candidates if (args.merged_dir / f).exists()]

    cmd = [
        "ct2-transformers-converter",
        "--model",
        str(args.merged_dir),
        "--output_dir",
        str(args.ct2_dir),
        "--quantization",
        args.quantization,
    ]
    if copy_files:
        cmd.extend(["--copy_files", *copy_files])
    if args.overwrite:
        cmd.append("--force")

    print(f"[ct2] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    # In transformers v5, processor.save_pretrained() writes `processor_config.json`
    # with feature extractor settings nested under "feature_extractor", while faster-whisper
    # expects a top-level `preprocessor_config.json` (otherwise it defaults to 80 Mel bins
    # instead of 128 on whisper-large-v3-turbo).
    ct2_preproc = args.ct2_dir / "preprocessor_config.json"
    merged_proc = args.merged_dir / "processor_config.json"
    if not ct2_preproc.exists() and merged_proc.exists():
        proc_data = json.loads(merged_proc.read_text(encoding="utf-8"))
        fe_cfg = proc_data.get("feature_extractor", proc_data)
        ct2_preproc.write_text(json.dumps(fe_cfg, indent=2) + "\n", encoding="utf-8")
        print(f"[ct2] Wrote unwrapped preprocessor_config.json (feature_size={fe_cfg.get('feature_size')})")

    print(f"[done] CTranslate2 model exported -> {args.ct2_dir}")


if __name__ == "__main__":
    main()
