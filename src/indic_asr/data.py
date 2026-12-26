"""Whisper feature/label preparation and data collator backed by local Arrow cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def add_gaussian_noise(waveform: np.ndarray, snr_db_min: float, snr_db_max: float, rng: np.random.Generator) -> np.ndarray:
    """Add synthetic white Gaussian noise at a random SNR in [snr_db_min, snr_db_max]."""
    sig_power = float(np.mean(np.square(waveform, dtype=np.float64)))
    if sig_power <= 1e-10:
        return waveform
    snr_db = float(rng.uniform(snr_db_min, snr_db_max))
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=waveform.shape).astype(np.float32)
    return np.clip(waveform + noise, -1.0, 1.0)


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Pad Whisper log-Mel `input_features` and mask label padding with -100."""

    processor: Any
    decoder_start_token_id: int
    input_dtype: Any = None

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        input_features = [{"input_features": feat["input_features"]} for feat in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        # Match model conv1 weight dtype (e.g. bfloat16/float16/float32) so both training
        # and evaluation `generate()` avoid Input/bias dtype mismatches.
        if self.input_dtype is not None:
            batch["input_features"] = batch["input_features"].to(dtype=self.input_dtype)
        else:
            batch["input_features"] = batch["input_features"].float()

        label_features = [{"input_ids": feat["labels"]} for feat in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # Mask padding with -100 so CrossEntropyLoss ignores it.
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        # Strip leading BOS token if the tokenizer already prepended it;
        # WhisperForConditionalGeneration inserts decoder_start_token_id during forward().
        if labels.shape[1] > 0 and (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def prepare_cached_features(
    raw_dataset: Any,
    processor: Any,
    *,
    cache_dir: str,
    max_label_length: int = 448,
    num_proc: int = 2,
    noise_aug_prob: float = 0.0,
    noise_aug_snr_db_min: float = 10.0,
    noise_aug_snr_db_max: float = 25.0,
    seed: int = 42,
    keep_text: bool = False,
) -> Any:
    """Compute log-Mel spectrograms & token IDs ONCE and persist via save_to_disk.

    If `cache_dir` already exists, loads it directly from disk without recomputing.
    """
    from pathlib import Path
    from datasets import load_from_disk

    cache_path = Path(cache_dir)
    if (cache_path / "dataset_info.json").exists():
        return load_from_disk(str(cache_path))

    def _extract_batch(batch: dict[str, list[Any]], indices: list[int]) -> dict[str, Any]:
        input_features = []
        labels = []
        texts = []
        for idx, audio, text in zip(indices, batch["audio"], batch["text"]):
            arr = np.asarray(audio["array"], dtype=np.float32)
            sr = int(audio["sampling_rate"])
            if noise_aug_prob > 0.0:
                rng = np.random.default_rng(seed + int(idx))
                if rng.random() < noise_aug_prob:
                    arr = add_gaussian_noise(arr, noise_aug_snr_db_min, noise_aug_snr_db_max, rng)
            mel = processor.feature_extractor(arr, sampling_rate=sr).input_features[0]
            # Store as float16 to cut feature cache disk footprint in half.
            input_features.append(mel.astype(np.float16))
            token_ids = processor.tokenizer(text).input_ids
            labels.append(token_ids)
            if keep_text:
                texts.append(text)
        out: dict[str, Any] = {"input_features": input_features, "labels": labels}
        if keep_text:
            out["text"] = texts
        return out

    remove_cols = list(raw_dataset.column_names)
    mapped = raw_dataset.map(
        _extract_batch,
        with_indices=True,
        batched=True,
        batch_size=32,
        num_proc=num_proc,
        remove_columns=remove_cols,
        desc=f"Extracting Whisper log-Mel features -> {cache_path.name}",
    )

    # Filter any sample whose target exceeds Whisper's decoder context window.
    mapped = mapped.filter(
        lambda lbls: [len(x) <= max_label_length for x in lbls],
        input_columns=["labels"],
        batched=True,
        desc=f"Filtering labels > {max_label_length} tokens",
    )

    cache_path.mkdir(parents=True, exist_ok=True)
    mapped.save_to_disk(str(cache_path))
    return load_from_disk(str(cache_path))
