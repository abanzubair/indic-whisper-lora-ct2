#!/usr/bin/env python3
"""Inspect worst predictions or compare before vs. after predictions.jsonl files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from jiwer import wer as jiwer_wer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from indic_asr.text_norm import normalize_transcript


def _load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            rows[str(item["id"])] = item
    return rows


def _utt_wer(ref: str, hyp: str) -> float:
    nr = normalize_transcript(ref)
    nh = normalize_transcript(hyp)
    if not nr:
        return 0.0
    return 100.0 * jiwer_wer(nr, nh)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze worst ASR errors or before/after deltas.")
    parser.add_argument("--before", type=Path, required=True, help="predictions.jsonl for baseline run")
    parser.add_argument("--after", type=Path, default=None, help="Optional predictions.jsonl for fine-tuned/CT2 run")
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    before = _load_jsonl(args.before)

    if args.after is None:
        scored = []
        for sample_id, row in before.items():
            w = _utt_wer(row["reference"], row["hypothesis"])
            scored.append((w, sample_id, row["reference"], row["hypothesis"]))
        scored.sort(key=lambda x: x[0], reverse=True)
        print(f"=== Top {min(args.top_k, len(scored))} Worst Utterances ({args.before}) ===")
        for rank, (w, sid, ref, hyp) in enumerate(scored[: args.top_k], start=1):
            print(f"\n[{rank}] WER={w:.1f}% | id={sid}")
            print(f"  REF: {ref}")
            print(f"  HYP: {hyp}")
        return

    after = _load_jsonl(args.after)
    shared_ids = sorted(set(before) & set(after))
    if not shared_ids:
        raise ValueError("No overlapping sample IDs between --before and --after files.")

    deltas = []
    for sid in shared_ids:
        ref = before[sid]["reference"]
        wb = _utt_wer(ref, before[sid]["hypothesis"])
        wa = _utt_wer(ref, after[sid]["hypothesis"])
        deltas.append((wb - wa, wb, wa, sid, ref, before[sid]["hypothesis"], after[sid]["hypothesis"]))

    deltas.sort(key=lambda x: x[0], reverse=True)
    improved = sum(1 for d in deltas if d[0] > 0)
    regressed = sum(1 for d in deltas if d[0] < 0)
    unchanged = len(deltas) - improved - regressed
    print(f"=== Comparison on {len(shared_ids)} shared utterances ===")
    print(f"Improved: {improved} | Regressed: {regressed} | Unchanged: {unchanged}")

    print(f"\n--- Top {min(args.top_k, len(deltas))} Improvements ---")
    for rank, (delta, wb, wa, sid, ref, hb, ha) in enumerate(deltas[: args.top_k], start=1):
        if delta <= 0:
            break
        print(f"\n[{rank}] {wb:.1f}% -> {wa:.1f}% (Δ={-delta:+.1f}%) | id={sid}")
        print(f"  REF:    {ref}")
        print(f"  BEFORE: {hb}")
        print(f"  AFTER:  {ha}")

    worst_reg = [d for d in reversed(deltas) if d[0] < 0]
    if worst_reg:
        print(f"\n--- Top {min(5, len(worst_reg))} Regressions ---")
        for rank, (delta, wb, wa, sid, ref, hb, ha) in enumerate(worst_reg[:5], start=1):
            print(f"\n[{rank}] {wb:.1f}% -> {wa:.1f}% (Δ={-delta:+.1f}%) | id={sid}")
            print(f"  REF:    {ref}")
            print(f"  BEFORE: {hb}")
            print(f"  AFTER:  {ha}")


if __name__ == "__main__":
    main()
