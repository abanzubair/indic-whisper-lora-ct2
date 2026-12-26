# Whisper Indic ASR — LoRA Fine-Tuning, Error Analysis & CTranslate2 INT8

End-to-end, reproducible ASR pipeline adapting **`openai/whisper-large-v3-turbo`** to Hindi / Hinglish speech from **`ai4bharat/IndicVoices`** using **LoRA**, benchmarking **CTranslate2 (`faster-whisper`) INT8 + Silero VAD** for CPU-only serving, and diagnosing failure modes with utterance-level error analysis.

Trained and benchmarked **100% locally with zero paid APIs** on an **Intel Meteor Lake-P Arc iGPU (`torch 2.16.0+xpu`, `bfloat16`)** and **18 CPU cores (`int8`)**.

## Headline Results

Evaluated on **284 held-out Hindi utterances (30.15 min)** from `ai4bharat/IndicVoices` (`valid`, `normalized` transcripts, greedy decoding `num_beams=1`):

| Variant | Device / Precision | WER (%) | CER (%) | Raw WER (%) | RTF (↓) | Speed (×RT) | Latency (p50 / p95) | Peak Mem | Disk Size |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Base `whisper-large-v3-turbo` | XPU `bfloat16` (`bs=4`) | 40.52 | 22.64 | 41.36 | 0.3318 | 3.01× | — | 1,726.8 MB | ~1.6 GB |
| **Fine-tuned LoRA (`r=16`, 2 h, 2 ep)** | **XPU `bfloat16` (`bs=4`)** | **29.01** | **13.55** | **29.01** | **0.3351** | **2.98×** | — | **1,726.8 MB** | 3.1 GB *(adapter: 26 MB)* |
| **CTranslate2 + Silero VAD** | **CPU `int8` (`bs=1`)** | **30.23** | **14.03** | **30.23** | **0.7311** | **1.37×** | 3.89 s / 9.88 s | CPU | **788 MB** |

- **Fine-tuning gain (`bf16`):** **-11.51 pp WER (-28.4% relative)**, **-9.09 pp CER (-40.2% relative)** — **181 improved** vs. **33 regressed** (`70` unchanged), with identical RTF and peak memory after merging.
- **Quantization tradeoff (`bf16` → CT2 `int8` + VAD):** **4.0× smaller** than merged FP32 (`3.1 GB → 788 MB`), **1.37× realtime on CPU alone** (`bs=1`), with only **+1.22 pp WER / +0.48 pp CER** delta.
- **Overall vs. base (`base bf16` → `CT2 int8 + VAD`):** **-10.29 pp WER (-25.4% relative)** — **168 improved** vs. **50 regressed** (`66` unchanged).

> Model weights & model card on Hugging Face Hub: [`abanzubair/whisper-large-v3-turbo-indicvoices-hi-lora`](https://huggingface.co/abanzubair/whisper-large-v3-turbo-indicvoices-hi-lora) (includes `lora_adapter/` and `ct2_int8/`) · Local copy: [MODEL_CARD.md](MODEL_CARD.md)

## Architecture & Pipeline

```mermaid
flowchart LR
    A["ai4bharat/IndicVoices<br/>(Parquet shards, Hindi)"] -->|"prepare_data.py<br/>resumable 1× download"| B["Local Arrow Cache<br/>16 kHz mono (train 2.0h / valid 0.5h)"]
    B -->|"prepare_cached_features()<br/>compute once"| C["Feature Cache<br/>fp16 log-Mel + token IDs"]
    C -->|"train_lora.py<br/>r=16, 160 attn projs, 6.55M params"| D["LoRA Adapter<br/>(26 MB)"]
    D -->|"merge_and_export_ct2.py"| E["Merged HF Checkpoint<br/>(3.1 GB FP32)"]
    E -->|"ct2-transformers-converter<br/>+ unwrapped preprocessor_config.json"| F["CTranslate2 INT8<br/>(788 MB)"]
    F -->|"bench_ct2.py + Silero VAD"| G["CPU INT8 Serving<br/>(1.37× RT, 30.23% WER)"]
    B --> H["eval_baseline.py & error_analysis.py<br/>WER / CER / RTF / llm_wer_input.jsonl"]
    E --> H
    G --> H
```

**Zero re-streaming / zero redundant STFT:** `prepare_data.py` downloads individual Parquet shards resumably (stopping as soon as `train_hours` / `valid_hours` is reached) and writes local Arrow datasets. `train_lora.py` also persists extracted log-Mel spectrograms and token IDs under `<data_dir>/.feature_cache/` so subsequent epochs and LoRA ablations reuse them directly.

## Before vs. After Examples (Held-Out Validation Set)

| Clip | Reference | Base (`bf16`) | Fine-Tuned (`bf16`) | CT2 `int8` + Silero VAD |
| --- | --- | --- | --- | --- |
| `5348024557999051_chunk_1` | `पिछला` | `चुझा जब जब जब...` *(4400% WER)* | `चला` *(100%)* | **`पिछला` *(0% WER)*** |
| `6af18e1f..._chunk_3` | `अच्छा` | `आच चा` *(200%)* | **`अच्छा` *(0%)*** | **`अच्छा` *(0%)*** |
| `d448273b..._chunk_9` | `सर आपका आधार कार्ड प्यान कार्ड पासपोर्ट साइज़ फ़ो फोटो और एक फोर्म आपको फिल करना पड़ेगा` | `आपका आपका आपका...` *(217.6%)* | `सर आपका आजार कार्ड पैन कार्ड पास्वोट साइट फोटो और एक फॉर्म आपको फिल करनना पड़ेगा` *(41.2%)* | `सर आपका आजार कार्ड पैन कार्ड पास्वोट साइट फोटो और एक फॉर्म आपको फिल करनना पड़ेगा` *(41.2%)* |
| `fa38596a..._chunk_8` | `फिफ्टीन लाइक इसका प्राइस रहेगा` | `प्रुटिं लेग जग जप रही दुटा इगा इगा?` *(160%)* | `विफ्टीन लेक इसका प्राइस रहेगा` *(40%)* | `शिफ्टीन लेक इसका प्राइस रहेगा` *(40%)* |
| `b1a40502..._chunk_28` | `हाँ तो और अपना जो भी घर का उपचार होगा काढ़ा वगैरह... इतनी जादा गर्मी पड़ रही है तो हो सकता है` | `हाँ तो और अपना जो भी भेर का उपचार होगा कारा वबर...` *(31.7%)* | `...कारा बबबबबबब...` *(78.0% — greedy loop)* | `तो और आपना जो भी भैर का उपचार होगा कारा वगरा...` *(34.1% — loop killed)* |
| `c529b8fb..._chunk_21` *(VAD tradeoff)* | `अरे वही है बजाज के` | `बड़े ओरे ओरे जाज के` | `अरे वो ही है वैज्ञाज के` | *(empty — dropped by default VAD)* |

## Error Taxonomy & Engineering Takeaways

1. **Why zero-shot `whisper-large-v3-turbo` scored 40.52% WER on Hindi:**
   - **Catastrophic repetition loops:** Short or noisy clips triggered greedy repetition loops (e.g., `पिछला` → 44 repetitions of `जब`, a single clip contributing massive corpus WER; `आपका आपका...` on a 15-word Hinglish utterance).
   - **Short command breakdown:** Single/two-word utterances (`अच्छा`, `शून्य`, `आठ`, `कुत्ता`, `ठीक है`) dropped matras or hallucinated syllables.
   - **Hinglish loanword drift:** English loanwords spoken in Hindi accent (`फिफ्टीन लाइक`, `पासपोर्ट साइज़`, `फॉर्म`) were garbled before LoRA adaptation.
   - **Devanagari orthography / matras:** Consistent confusion around nukta (`फ़`/`ज़`), aspiration, and chandrabindu (`हाँ`/`यहाँ`) — many errors are phonetically right (`लेक` vs. `लाइक`, `आजार` vs. `आधार`), explaining why semantic metrics like `sarvamai/llm_wer` diverge from literal WER.
2. **Why LoRA (`r=16`, `q/k/v/out_proj`) worked so well on 2 hours:**
   - `whisper-large-v3-turbo` keeps the 32-layer encoder but shrinks the decoder to **4 layers** (`d_model=1280`). Targeting all 4 attention projections across encoder + decoder gives `160` adapted layers (**6.55M trainable params, 26 MB**) without overwriting Whisper's multilingual vocabulary.
   - Merging adapters eliminates inference overhead entirely (`RTF 0.3318 → 0.3351`, identical `1,726.8 MB` peak XPU memory).
3. **Why Silero VAD helped — and its tradeoff:**
   - Pairing CTranslate2 INT8 with `vad_filter=True` suppressed repetition loops (fixing `b1a40502..._chunk_28` from `78.0% → 34.1%` and `पिछला` from `100% → 0%`).
   - However, default Silero VAD thresholds dropped one soft Hindi utterance (`c529b8fb..._chunk_21` → `""`), illustrating why `vad_parameters` (`threshold`, `min_speech_duration_ms`) should be tuned on validation audio rather than left at defaults.
4. **Real-world `transformers 5.27.1` & Intel XPU gotchas solved in this repo:**
   - **Streaming SSL drops → resumable Parquet shards:** `ai4bharat/IndicVoices` stores ~8.94 h in a single ~477 MB shard (`hindi/train-00000-of-00082.parquet`) under column **`audio_filepath`** (not `audio`). Downloading shards lazily via `hf_hub_download` with a fail-fast guard avoids fragile streaming timeouts and accidental full-dataset downloads.
   - **`RuntimeError: Input type (float) and bias type (c10::Half)` inside `generate()`:** `whisper-large-v3-turbo` stores weights in `fp16`. Explicitly loading base weights in native `torch.bfloat16` on XPU and matching `DataCollator` `input_dtype` eliminated the crash and sped up XPU step time (`64.2 s → ~53 s` per optimizer step).
   - **`transformers 5.x` API changes:** Replaced removed `warmup_ratio` / `logging_dir` kwargs with float `warmup_steps` and `TENSORBOARD_LOGGING_DIR`.
   - **`faster-whisper` 80 vs. 128 Mel-bin mismatch:** `transformers 5.x` writes nested `processor_config.json` instead of flat `preprocessor_config.json`. [merge_and_export_ct2.py](scripts/merge_and_export_ct2.py) automatically unwraps `"feature_extractor"` into `preprocessor_config.json` (`feature_size: 128`).

## Project Layout

```text
configs/
  hindi_xpu.yaml             # Local Intel XPU config (Meteor Lake-P / 15 GiB shared RAM)
  hindi_t4.yaml              # Optional cloud GPU config (Kaggle/Colab T4 15-16 GB VRAM)
src/indic_asr/
  device.py                  # Shared Intel XPU / NVIDIA CUDA / CPU detection & memory helpers
  text_norm.py               # Unicode NFC + zero-width + Devanagari/Latin punctuation norm
  data.py                    # Cached feature extractor + Whisper collator (-100 mask, dtype match)
  metrics.py                 # Raw & normalized WER/CER (jiwer) + llm_wer JSONL exporter
scripts/
  prepare_data.py            # Resumable Parquet shard / streaming cache -> local Arrow dataset
  eval_baseline.py           # HF Whisper eval -> WER/CER, RTF, peak XPU/CUDA mem, predictions.jsonl
  train_lora.py              # LoRA fine-tuning from cached Arrow disk dataset (zero streaming)
  merge_and_export_ct2.py    # Merge LoRA -> CTranslate2 + auto-unwrap preprocessor_config.json
  bench_ct2.py               # Benchmark CTranslate2 + Silero VAD -> WER/CER, RTF, p50/p95 latency
  error_analysis.py          # Worst-N errors & utterance-level before/after comparisons
tests/
  test_core.py               # Unit checks for normalization, WER/CER, and artifact export
app.py                       # Gradio demo (mic/upload, Silero VAD tuning, live latency/RTF stats)
MODEL_CARD.md                # Hugging Face Hub-ready model card
```

## Quickstart & Reproduction

### 1. Setup (Local Intel XPU via `uv`)

`pyproject.toml` routes `torch` and `triton-xpu` to `https://download.pytorch.org/whl/xpu` via `[tool.uv.sources]` so **`uv sync`** skips NVIDIA CUDA packages. *(Use `uv sync`, not `uv pip install`, because `uv pip` ignores `[tool.uv.sources]`.)*

```bash
# CachyOS / Arch Linux prerequisite (if torch.xpu.is_available() is False):
# sudo pacman -S intel-compute-runtime level-zero-loader

uv sync --python 3.12 --extra train --extra serve
source .venv/bin/activate
python -c "import torch; print('xpu:', torch.xpu.is_available(), torch.xpu.get_device_name(0) if torch.xpu.is_available() else 'none')"

# Accept gated terms at https://huggingface.co/datasets/ai4bharat/IndicVoices, then:
huggingface-cli login
```

*(For Kaggle/Colab CUDA, run `pip install -e ".[train,serve]"` and use `--config configs/hindi_t4.yaml`.)*

### 2. Run Full Pipeline

```bash
# Phase 1: Download & cache 2.0 h train / 0.5 h valid once (resumable Parquet shards)
python scripts/prepare_data.py \
  --config configs/hindi_xpu.yaml \
  --out-dir data/indicvoices_hindi

# Phase 2: Baseline zero-shot eval
python scripts/eval_baseline.py \
  --data-dir data/indicvoices_hindi/valid \
  --model openai/whisper-large-v3-turbo \
  --language hi \
  --batch-size 4 \
  --out outputs/baseline_xpu

# Phase 3: LoRA fine-tuning (2 epochs, checkpoints every 50 steps; reuses .feature_cache/)
python scripts/train_lora.py \
  --config configs/hindi_xpu.yaml \
  --data-dir data/indicvoices_hindi \
  --out-dir outputs/lora_r16_hi \
  --epochs 2

# Phase 4a: Merge LoRA & export to CTranslate2 INT8
python scripts/merge_and_export_ct2.py \
  --base-model openai/whisper-large-v3-turbo \
  --adapter-dir outputs/lora_r16_hi/final_adapter \
  --merged-dir models/whisper_turbo_hi_merged \
  --ct2-dir models/whisper_turbo_hi_ct2_int8 \
  --quantization int8

# Phase 4b: Evaluate fine-tuned merged model on XPU
python scripts/eval_baseline.py \
  --data-dir data/indicvoices_hindi/valid \
  --model models/whisper_turbo_hi_merged \
  --language hi \
  --batch-size 4 \
  --out outputs/finetuned_r16_xpu

# Phase 4c: Benchmark CTranslate2 INT8 + Silero VAD on CPU
python scripts/bench_ct2.py \
  --model-dir models/whisper_turbo_hi_ct2_int8 \
  --data-dir data/indicvoices_hindi/valid \
  --language hi \
  --device cpu \
  --compute-type int8 \
  --vad \
  --out outputs/ct2_int8_vad_cpu

# Phase 5: Before vs. after utterance-level error analysis
python scripts/error_analysis.py \
  --before outputs/baseline_xpu/predictions.jsonl \
  --after outputs/finetuned_r16_xpu/predictions.jsonl \
  --top-k 20
```

Each evaluation run also exports `llm_wer_input.jsonl` formatted for [`sarvamai/llm_wer`](https://github.com/sarvamai/llm_wer) semantic WER scoring.
