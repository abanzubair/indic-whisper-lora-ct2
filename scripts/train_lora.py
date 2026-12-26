#!/usr/bin/env python3
"""LoRA fine-tuning for Whisper from a local cached Arrow dataset (zero streaming).

Log-Mel spectrograms and token IDs are computed ONCE into `<data_dir>/.feature_cache/`
and reused across all epochs and LoRA hyperparameter ablations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from indic_asr.data import DataCollatorSpeechSeq2SeqWithPadding, prepare_cached_features
from indic_asr.device import detect_device, device_name, supports_bf16
from indic_asr.metrics import compute_asr_metrics


def _feature_cache_key(
    base_model: str,
    language: str,
    task: str,
    max_label_length: int,
    noise_aug_prob: float,
    snr_min: float,
    snr_max: float,
    seed: int,
) -> str:
    payload = f"{base_model}|{language}|{task}|{max_label_length}|{noise_aug_prob}|{snr_min}|{snr_max}|{seed}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def _make_encoder_inputs_require_grad(model: Any) -> None:
    """Ensure Whisper encoder output requires grad when using gradient checkpointing + LoRA."""

    def _hook(_module: Any, _inputs: Any, output: Any) -> None:
        if hasattr(output, "requires_grad_"):
            output.requires_grad_(True)

    model.model.encoder.conv1.register_forward_hook(_hook)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Whisper with LoRA on cached Arrow data.")
    parser.add_argument("--config", type=Path, default=Path("configs/hindi_t4.yaml"))
    parser.add_argument("--data-dir", type=Path, required=True, help="Output directory from prepare_data.py")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--lora-dropout", type=float, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--noise-aug-prob", type=float, default=None)
    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    args = parser.parse_args()

    import torch
    from datasets import load_from_disk
    from peft import LoraConfig, get_peft_model
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
        set_seed,
    )

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ds_cfg = cfg["dataset"]
    m_cfg = cfg["model"]
    l_cfg = cfg["lora"]
    t_cfg = cfg["training"]

    seed = int(t_cfg.get("seed", 42))
    set_seed(seed)

    base_model = m_cfg["base_model"]
    whisper_lang = ds_cfg["whisper_language"]
    task = ds_cfg.get("task", "transcribe")
    max_label_length = int(m_cfg.get("max_label_length", 448))

    lora_r = args.lora_r if args.lora_r is not None else int(l_cfg["r"])
    lora_alpha = args.lora_alpha if args.lora_alpha is not None else int(l_cfg["alpha"])
    lora_dropout = args.lora_dropout if args.lora_dropout is not None else float(l_cfg["dropout"])
    target_modules = list(l_cfg["target_modules"])

    lr = args.learning_rate if args.learning_rate is not None else float(t_cfg["learning_rate"])
    epochs = args.epochs if args.epochs is not None else float(t_cfg["num_train_epochs"])
    batch_size = args.batch_size if args.batch_size is not None else int(t_cfg["per_device_train_batch_size"])
    grad_accum = args.grad_accum if args.grad_accum is not None else int(t_cfg["gradient_accumulation_steps"])
    noise_aug_prob = (
        args.noise_aug_prob if args.noise_aug_prob is not None else float(t_cfg.get("noise_aug_prob", 0.0))
    )
    snr_min = float(t_cfg.get("noise_aug_snr_db_min", 10.0))
    snr_max = float(t_cfg.get("noise_aug_snr_db_max", 25.0))
    num_proc = int(t_cfg.get("feature_cache_num_proc", 2))

    # Load cached raw Arrow splits from disk (no Hugging Face streaming).
    train_raw_dir = args.data_dir / ds_cfg["train_split"]
    valid_raw_dir = args.data_dir / ds_cfg["valid_split"]
    if not (train_raw_dir / "dataset_info.json").exists():
        raise FileNotFoundError(f"Cached train split not found at {train_raw_dir}. Run scripts/prepare_data.py first.")
    if not (valid_raw_dir / "dataset_info.json").exists():
        raise FileNotFoundError(f"Cached valid split not found at {valid_raw_dir}. Run scripts/prepare_data.py first.")

    print(f"[load] Reading cached Arrow datasets from {args.data_dir} ...")
    train_raw = load_from_disk(str(train_raw_dir))
    valid_raw = load_from_disk(str(valid_raw_dir))

    processor = WhisperProcessor.from_pretrained(base_model, language=whisper_lang, task=task)

    # Cache extracted log-Mel features + tokenized labels ONCE per data/aug config.
    train_key = _feature_cache_key(base_model, whisper_lang, task, max_label_length, noise_aug_prob, snr_min, snr_max, seed)
    valid_key = _feature_cache_key(base_model, whisper_lang, task, max_label_length, 0.0, 0.0, 0.0, seed)
    feat_root = args.data_dir / ".feature_cache"

    print(f"[features] Train cache key={train_key} | Valid cache key={valid_key}")
    train_ds = prepare_cached_features(
        train_raw,
        processor,
        cache_dir=str(feat_root / f"train_{train_key}"),
        max_label_length=max_label_length,
        num_proc=num_proc,
        noise_aug_prob=noise_aug_prob,
        noise_aug_snr_db_min=snr_min,
        noise_aug_snr_db_max=snr_max,
        seed=seed,
    )
    valid_ds = prepare_cached_features(
        valid_raw,
        processor,
        cache_dir=str(feat_root / f"valid_{valid_key}"),
        max_label_length=max_label_length,
        num_proc=num_proc,
        noise_aug_prob=0.0,
        seed=seed,
    )

    max_eval = int(t_cfg.get("max_eval_samples_during_train", 0))
    if 0 < max_eval < len(valid_ds):
        valid_eval = valid_ds.select(range(max_eval))
    else:
        valid_eval = valid_ds

    print(f"[data] Train samples: {len(train_ds)} | Eval samples during train: {len(valid_eval)} (full valid: {len(valid_ds)})")

    # Hardware precision selection: supports Intel XPU, NVIDIA CUDA, and CPU.
    device = detect_device(torch)
    use_bf16 = supports_bf16(torch, device)
    use_fp16 = bool(device in {"cuda", "xpu"} and not use_bf16)
    print(f"[device] {device} ({device_name(torch, device)}) | bf16={use_bf16} | fp16={use_fp16}")

    # Load frozen base weights in native compute dtype on bf16 devices (avoids loading
    # whisper-large-v3-turbo's native fp16 weights under bf16 autocast, which causes
    # float/c10::Half mismatches inside generate() and extra casts on XPU).
    # Keep fp32 master weights when using fp16 GradScaler or CPU.
    model_dtype = torch.bfloat16 if use_bf16 else torch.float32
    model = WhisperForConditionalGeneration.from_pretrained(base_model, dtype=model_dtype)
    model.config.use_cache = False
    model.generation_config.language = whisper_lang
    model.generation_config.task = task
    model.generation_config.forced_decoder_ids = None
    model.generation_config.suppress_tokens = []
    model.generation_config.begin_suppress_tokens = [220, 50257]

    use_grad_ckpt = bool(t_cfg.get("gradient_checkpointing", True))
    if use_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        _make_encoder_inputs_require_grad(model)

    # Omit task_type="SEQ_2_SEQ_LM" so PEFT does not expect text `input_ids` instead of `input_features`.
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
        input_dtype=model_dtype,
    )

    def compute_metrics(pred: Any) -> dict[str, float]:
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]
        label_ids = np.where(label_ids != -100, label_ids, processor.tokenizer.pad_token_id)
        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        scores = compute_asr_metrics(label_str, pred_str)
        return {
            "wer": round(scores["wer"], 3),
            "cer": round(scores["cer"], 3),
        }

    predict_with_generate = bool(t_cfg.get("predict_with_generate", True))
    best_metric = "wer" if predict_with_generate else "eval_loss"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # In transformers v5, TensorBoard log dir is configured via TENSORBOARD_LOGGING_DIR
    # and `warmup_steps` accepts a float ratio in [0, 1) (replacing `warmup_ratio`).
    os.environ.setdefault("TENSORBOARD_LOGGING_DIR", str(args.out_dir / "tb_logs"))
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.out_dir / "checkpoints"),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=int(t_cfg.get("per_device_eval_batch_size", 8)),
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        warmup_steps=float(t_cfg.get("warmup_ratio", 0.08)),
        weight_decay=float(t_cfg.get("weight_decay", 0.01)),
        lr_scheduler_type=str(t_cfg.get("lr_scheduler_type", "cosine")),
        num_train_epochs=epochs,
        fp16=use_fp16,
        bf16=use_bf16,
        gradient_checkpointing=use_grad_ckpt,
        predict_with_generate=predict_with_generate,
        generation_max_length=225,
        eval_strategy="steps",
        eval_steps=int(t_cfg.get("eval_steps", 200)),
        save_strategy="steps",
        save_steps=int(t_cfg.get("save_steps", 200)),
        save_total_limit=int(t_cfg.get("save_total_limit", 2)),
        logging_steps=int(t_cfg.get("logging_steps", 25)),
        load_best_model_at_end=True,
        metric_for_best_model=best_metric,
        greater_is_better=False,
        remove_unused_columns=False,  # Required for PEFT + Whisper `input_features`.
        label_names=["labels"],
        dataloader_num_workers=int(t_cfg.get("dataloader_num_workers", 2)),
        report_to=["tensorboard"],
        seed=seed,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_ds,
        eval_dataset=valid_eval,
        data_collator=data_collator,
        compute_metrics=compute_metrics if predict_with_generate else None,
        processing_class=processor.feature_extractor,
    )

    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    adapter_dir = args.out_dir / "final_adapter"
    processor_dir = args.out_dir / "processor"
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(processor_dir))

    summary = {
        "base_model": base_model,
        "language": whisper_lang,
        "device": device,
        "device_name": device_name(torch, device),
        "lora": {"r": lora_r, "alpha": lora_alpha, "dropout": lora_dropout, "target_modules": target_modules},
        "training": {
            "lr": lr,
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "noise_aug_prob": noise_aug_prob,
            "bf16": use_bf16,
            "fp16": use_fp16,
        },
        "train_samples": len(train_ds),
        "valid_samples_during_train": len(valid_eval),
        "train_metrics": train_result.metrics,
        "best_metric_name": best_metric,
        "best_metric_value": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Saved LoRA adapter -> {adapter_dir}")


if __name__ == "__main__":
    main()
