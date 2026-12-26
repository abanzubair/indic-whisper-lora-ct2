#!/usr/bin/env python3
"""Stream an ai4bharat/IndicVoices slice ONCE and persist it locally as Arrow datasets.

Training and evaluation scripts read solely from `--out-dir` via `load_from_disk`,
so data is never re-streamed across epochs or ablation runs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

# Increase default HTTP timeout for large parquet shard downloads on slower links.
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")

import numpy as np
import yaml
from tqdm import tqdm

# Allow running directly without editable install.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from indic_asr.text_norm import normalize_transcript


def _extract_transcript(row: dict[str, Any], preferred: str) -> tuple[str, str, str]:
    """Return (chosen_text, normalized_col, verbatim_col) handling schema variations."""
    norm_col = str(row.get("normalized") or "").strip()
    verb_col = str(row.get("verbatim") or "").strip()
    text_col = str(row.get("text") or "").strip()

    candidates = [str(row.get(preferred) or "").strip(), norm_col, text_col, verb_col]
    chosen = next((c for c in candidates if c), "")
    return chosen, norm_col or text_col, verb_col


def _to_mono_float32(array: Any) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=0 if arr.shape[0] <= 2 else 1)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _flush_shard(records: list[dict[str, Any]], shard_path: Path, sampling_rate: int) -> None:
    from datasets import Audio, Dataset, Features, Value

    features = Features(
        {
            "id": Value("string"),
            "audio": Audio(sampling_rate=sampling_rate),
            "text": Value("string"),
            "normalized": Value("string"),
            "verbatim": Value("string"),
            "duration": Value("float32"),
        }
    )
    ds = Dataset.from_list(records, features=features)
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(shard_path))


def _load_split_source(
    repo_id: str,
    language_config: str,
    split: str,
    sampling_rate: int,
    mode: str,
    target_hours: float,
) -> Any:
    """Return an iterable of rows using either resumable parquet shard downloads or streaming."""
    from datasets import Audio, load_dataset

    def _pick_audio_col(ds: Any) -> str:
        if "audio" in ds.column_names:
            return "audio"
        if "audio_filepath" in ds.column_names:
            return "audio_filepath"
        raise RuntimeError(f"No audio column found in dataset columns: {ds.column_names}")

    if mode == "stream":
        print(f"[stream] Loading {repo_id} ({language_config}, split={split}) up to {target_hours:.2f} h...")
        stream = load_dataset(repo_id, language_config, split=split, streaming=True)
        audio_col = _pick_audio_col(stream)
        return stream.cast_column(audio_col, Audio(sampling_rate=sampling_rate))

    # Resumable shard mode: list parquet shards and download one at a time via hf_hub_download
    # so transient SSL/EOF errors never lose already-downloaded data.
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    tree = api.list_repo_tree(repo_id, repo_type="dataset", path_in_repo=language_config, recursive=False)
    prefix = f"{language_config}/{split}-"
    shard_files = sorted(
        f.path for f in tree if getattr(f, "path", "").startswith(prefix) and f.path.endswith(".parquet")
    )
    if not shard_files:
        raise RuntimeError(
            f"No parquet shards found for {repo_id}/{language_config} split={split}. Try --mode stream."
        )

    print(f"[shard] Found {len(shard_files)} parquet shard(s) for {language_config}/{split}; downloading resumably as needed.")

    def _iter_rows():
        for idx, shard_name in enumerate(shard_files):
            print(f"[download] ({idx + 1}/{len(shard_files)}) {shard_name} ...")
            local_parquet = hf_hub_download(
                repo_id=repo_id,
                filename=shard_name,
                repo_type="dataset",
            )
            shard_ds = load_dataset("parquet", data_files=local_parquet, split="train")
            audio_col = _pick_audio_col(shard_ds)
            shard_ds = shard_ds.cast_column(audio_col, Audio(sampling_rate=sampling_rate))
            yielded_any = False
            for row in shard_ds:
                yielded_any = True
                yield row
            if yielded_any:
                # Signal caller when a shard boundary is crossed so we can fail fast if 0 clips kept.
                yield {"__shard_done__": shard_name}

    return _iter_rows()


def cache_split(
    *,
    repo_id: str,
    language_config: str,
    split: str,
    target_hours: float,
    out_dir: Path,
    transcript_field: str,
    sampling_rate: int,
    min_duration_sec: float,
    max_duration_sec: float,
    shard_size: int,
    mode: str,
    overwrite: bool,
) -> dict[str, Any]:
    from datasets import concatenate_datasets, load_from_disk

    final_dir = out_dir / split
    if (final_dir / "dataset_info.json").exists() and not overwrite:
        ds = load_from_disk(str(final_dir))
        total_sec = float(sum(ds["duration"])) if "duration" in ds.column_names else 0.0
        print(f"[skip] {final_dir} already cached ({len(ds)} clips, {total_sec / 3600:.2f} h). Use --overwrite to rebuild.")
        return {
            "split": split,
            "cached": True,
            "skipped_existing": True,
            "num_clips": len(ds),
            "duration_hours": round(total_sec / 3600.0, 4),
        }

    if final_dir.exists() and overwrite:
        shutil.rmtree(final_dir)

    tmp_shards_dir = out_dir / f"_tmp_shards_{split}"
    if tmp_shards_dir.exists():
        shutil.rmtree(tmp_shards_dir)
    tmp_shards_dir.mkdir(parents=True, exist_ok=True)

    target_sec = target_hours * 3600.0
    try:
        stream = _load_split_source(repo_id, language_config, split, sampling_rate, mode, target_hours)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load {repo_id} ({language_config}, split={split}, mode={mode}). "
            "If this is a gated dataset, accept the terms on Hugging Face and run `huggingface-cli login`.\n"
            f"Original error: {exc}"
        ) from exc

    buffer: list[dict[str, Any]] = []
    shard_paths: list[Path] = []
    collected_sec = 0.0
    kept = 0
    seen = 0
    skipped = {"empty_text": 0, "too_short": 0, "too_long": 0, "bad_audio": 0}

    pbar = tqdm(total=target_sec, unit="s", desc=f"Caching {split}")
    try:
        for row in stream:
            if "__shard_done__" in row:
                if kept == 0 and seen > 0:
                    raise RuntimeError(
                        f"Shard {row['__shard_done__']} yielded {seen} rows but 0 valid clips were kept! "
                        f"Skip counts: {skipped}. Aborting to avoid downloading extra shards."
                    )
                continue
            if collected_sec >= target_sec:
                break
            seen += 1

            raw_text, norm_col, verb_col = _extract_transcript(row, transcript_field)
            # Keep punctuation in cached `text`, apply NFC + zero-width cleanup only.
            clean_text = normalize_transcript(raw_text, strip_punctuation=False, lowercase=False)
            if not clean_text or not normalize_transcript(clean_text):
                skipped["empty_text"] += 1
                continue

            audio_obj = row.get("audio")
            if audio_obj is None:
                audio_obj = row.get("audio_filepath")
            if not isinstance(audio_obj, dict) or audio_obj.get("array") is None:
                skipped["bad_audio"] += 1
                continue

            arr = _to_mono_float32(audio_obj["array"])
            sr = int(audio_obj.get("sampling_rate") or sampling_rate)
            if sr <= 0 or arr.size == 0:
                skipped["bad_audio"] += 1
                continue

            duration = float(arr.size / sr)
            if duration < min_duration_sec:
                skipped["too_short"] += 1
                continue
            if duration > max_duration_sec:
                skipped["too_long"] += 1
                continue

            raw_id = audio_obj.get("path") or row.get("id")
            sample_id = str(raw_id) if raw_id else f"{split}_{kept:06d}"
            buffer.append(
                {
                    "id": sample_id,
                    "audio": {"array": arr, "sampling_rate": sr},
                    "text": clean_text,
                    "normalized": normalize_transcript(norm_col, strip_punctuation=False, lowercase=False),
                    "verbatim": normalize_transcript(verb_col, strip_punctuation=False, lowercase=False),
                    "duration": duration,
                }
            )
            kept += 1
            collected_sec += duration
            pbar.update(min(duration, max(0.0, target_sec - pbar.n)))

            if len(buffer) >= shard_size:
                sp = tmp_shards_dir / f"shard_{len(shard_paths):05d}"
                _flush_shard(buffer, sp, sampling_rate)
                shard_paths.append(sp)
                buffer.clear()
    finally:
        pbar.close()

    if buffer:
        sp = tmp_shards_dir / f"shard_{len(shard_paths):05d}"
        _flush_shard(buffer, sp, sampling_rate)
        shard_paths.append(sp)
        buffer.clear()

    if not shard_paths:
        shutil.rmtree(tmp_shards_dir, ignore_errors=True)
        raise RuntimeError(f"No valid clips collected for split={split}. Skip counts: {skipped}")

    print(f"[merge] Consolidating {len(shard_paths)} Arrow shards -> {final_dir} ...")
    shards = [load_from_disk(str(p)) for p in shard_paths]
    merged = concatenate_datasets(shards) if len(shards) > 1 else shards[0]
    merged.save_to_disk(str(final_dir))
    shutil.rmtree(tmp_shards_dir, ignore_errors=True)

    stats = {
        "split": split,
        "cached": True,
        "skipped_existing": False,
        "num_clips": kept,
        "duration_hours": round(collected_sec / 3600.0, 4),
        "seen_rows": seen,
        "skipped": skipped,
    }
    print(f"[done] {split}: {kept} clips, {collected_sec / 3600:.2f} h (skipped={skipped})")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream IndicVoices once and save local Arrow datasets.")
    parser.add_argument("--config", type=Path, default=Path("configs/hindi_t4.yaml"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--language-config", type=str, default=None, help="Override dataset.language_config")
    parser.add_argument("--train-hours", type=float, default=None)
    parser.add_argument("--valid-hours", type=float, default=None)
    parser.add_argument("--shard-size", type=int, default=None)
    parser.add_argument(
        "--mode",
        type=str,
        default="shard",
        choices=["shard", "stream"],
        help="'shard' downloads individual parquet shards resumably (recommended); 'stream' uses HF streaming.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ds_cfg = cfg["dataset"]

    repo_id = ds_cfg["repo_id"]
    language_config = args.language_config or ds_cfg["language_config"]
    train_hours = args.train_hours if args.train_hours is not None else float(ds_cfg["train_hours"])
    valid_hours = args.valid_hours if args.valid_hours is not None else float(ds_cfg["valid_hours"])
    shard_size = args.shard_size if args.shard_size is not None else int(ds_cfg.get("shard_size", 500))
    sampling_rate = int(ds_cfg.get("sampling_rate", 16000))
    min_dur = float(ds_cfg.get("min_duration_sec", 0.5))
    max_dur = float(ds_cfg.get("max_duration_sec", 30.0))
    transcript_field = str(ds_cfg.get("transcript_field", "normalized"))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_stats = cache_split(
        repo_id=repo_id,
        language_config=language_config,
        split=ds_cfg["train_split"],
        target_hours=train_hours,
        out_dir=args.out_dir,
        transcript_field=transcript_field,
        sampling_rate=sampling_rate,
        min_duration_sec=min_dur,
        max_duration_sec=max_dur,
        shard_size=shard_size,
        mode=args.mode,
        overwrite=args.overwrite,
    )
    valid_stats = cache_split(
        repo_id=repo_id,
        language_config=language_config,
        split=ds_cfg["valid_split"],
        target_hours=valid_hours,
        out_dir=args.out_dir,
        transcript_field=transcript_field,
        sampling_rate=sampling_rate,
        min_duration_sec=min_dur,
        max_duration_sec=max_dur,
        shard_size=shard_size,
        mode=args.mode,
        overwrite=args.overwrite,
    )

    meta = {
        "repo_id": repo_id,
        "language_config": language_config,
        "transcript_field": transcript_field,
        "sampling_rate": sampling_rate,
        "min_duration_sec": min_dur,
        "max_duration_sec": max_dur,
        "train": train_stats,
        "valid": valid_stats,
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[meta] Wrote {args.out_dir / 'meta.json'}")


if __name__ == "__main__":
    main()
