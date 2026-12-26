---
language:
- hi
license: apache-2.0
base_model: openai/whisper-large-v3-turbo
base_model_relation: finetune
library_name: transformers
pipeline_tag: automatic-speech-recognition
datasets:
- ai4bharat/IndicVoices
tags:
- whisper
- whisper-large-v3-turbo
- lora
- peft
- hindi
- hinglish
- indic-asr
- speech-recognition
- ctranslate2
- faster-whisper
- intel-xpu
metrics:
- wer
- cer
model-index:
- name: whisper-large-v3-turbo-indicvoices-hi-lora
  results:
  - task:
      type: automatic-speech-recognition
      name: Automatic Speech Recognition
    dataset:
      name: ai4bharat/IndicVoices (Hindi valid slice, 284 clips / 30.15 min)
      type: ai4bharat/IndicVoices
      config: hindi
      split: valid
    metrics:
    - name: Normalized WER (Fine-tuned BF16)
      type: wer
      value: 29.009
    - name: Normalized CER (Fine-tuned BF16)
      type: cer
      value: 13.547
    - name: Normalized WER (CTranslate2 INT8 + Silero VAD)
      type: wer
      value: 30.23
    - name: Normalized CER (CTranslate2 INT8 + Silero VAD)
      type: cer
      value: 14.032
---

# Whisper Large-v3-Turbo — Hindi LoRA (`ai4bharat/IndicVoices`)

Parameter-efficient (**LoRA**) fine-tune of [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) on a **2.0-hour Hindi slice** of [`ai4bharat/IndicVoices`](https://huggingface.co/datasets/ai4bharat/IndicVoices), exported to **CTranslate2 INT8** (`faster-whisper`) for CPU-only serving with **Silero VAD**.

Trained end-to-end locally on an **Intel Meteor Lake-P Arc iGPU (`torch 2.16.0+xpu`, `bfloat16`)** with a two-level Arrow disk cache (zero streaming during training).

## Model Summary

| Property | Value |
| --- | --- |
| Base model | `openai/whisper-large-v3-turbo` (`d_model=1280`, 32 encoder / 4 decoder layers) |
| Method | LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`) |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `out_proj` (160 layers, **6,553,600** trainable LoRA params) |
| Adapter size | **26 MB** |
| Merged HF checkpoint | **3.1 GB** (FP32 safetensors) |
| CTranslate2 INT8 export | **788 MB** (`4.0×` smaller than merged FP32) |
| Language / Task | Hindi (`hi`, including Hinglish loanwords in Devanagari) / `transcribe` |

## Evaluation Results

Evaluated on a held-out **284-clip (30.15 min / 1,809.27 s)** slice from `ai4bharat/IndicVoices` (`hindi`, `valid` split, `normalized` reference column). Normalization applies Unicode NFC, strips zero-width characters (`\u200b`, `\u200c`, `\u200d`, `\ufeff`), lowercases Latin tokens, and strips punctuation including Devanagari danda (`।`, `॥`).

| Variant | Device / Precision | Norm WER (%) | Norm CER (%) | Raw WER (%) | RTF (↓) | Speed (×RT) | Latency (p50 / p95) | Peak Mem | Disk Size |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Base `whisper-large-v3-turbo` | XPU `bfloat16` (`bs=4`, greedy) | 40.521 | 22.641 | 41.361 | 0.3318 | 3.01× | — | 1,726.8 MB | ~1.6 GB |
| **Fine-tuned LoRA (`r=16`)** | **XPU `bfloat16` (`bs=4`, greedy)** | **29.009** | **13.547** | **29.009** | **0.3351** | **2.98×** | — | **1,726.8 MB** | 3.1 GB *(adapter: 26 MB)* |
| **CTranslate2 + Silero VAD** | **CPU `int8` (`bs=1`, greedy)** | **30.230** | **14.032** | **30.230** | **0.7311** | **1.37×** | 3.89 s / 9.88 s | CPU | **788 MB** |

- **Fine-tuning gain (`bfloat16`):** **-11.51 pp WER (-28.4% relative)**, **-9.09 pp CER (-40.2% relative)**; **181 improved** / **33 regressed** / **70 unchanged** utterances.
- **Quantization delta (`bfloat16` → CTranslate2 `int8` + VAD):** **+1.22 pp WER**, **+0.48 pp CER**, `4.0×` smaller than merged FP32, **1.37× realtime on CPU alone** (`bs=1`).
- **Overall vs. base (`base bf16` → `CT2 int8 + VAD`):** **-10.29 pp WER (-25.4% relative)**; **168 improved** / **50 regressed** / **66 unchanged** utterances.

## Training Details

- **Data:** First **1,179 valid clips (2.00 h)** from `ai4bharat/IndicVoices` `hindi/train-00000-of-00082.parquet` (16 kHz mono, `0.5s–30.0s`, empty transcripts filtered; `84` clips `<0.5s` dropped).
- **Hardware:** Intel Core Ultra / Meteor Lake-P (`Intel(R) Arc(TM) Graphics`, 15 GiB shared system RAM), `torch 2.16.0+xpu`, `transformers 5.27.1`, `peft 0.22.0`.
- **Hyperparameters:**
  - `epochs`: `2.0` (`148` optimizer steps, `train_runtime = 9,692.4 s` / ~2 h 41 m)
  - `per_device_train_batch_size`: `2`, `gradient_accumulation_steps`: `8` (effective batch size `16`)
  - `learning_rate`: `1e-4`, cosine schedule, `warmup_steps`: `0.08` (ratio), `weight_decay`: `0.01`
  - `bf16`: `True` (base weights loaded natively in `torch.bfloat16` to avoid `transformers` v5 `float32`/`fp16` mismatch during `generate()`)
  - `gradient_checkpointing`: `True` (`use_reentrant=False` with encoder `conv1` input-grad hook)
  - `eval_loss` (best checkpoint selected on 100 valid clips): **`0.2372`** at `checkpoint-148`

## Usage

### 1. Fast CPU Serving with `faster-whisper` (CTranslate2 INT8)

> **Important (`transformers 5.x` export note):** Ensure `preprocessor_config.json` is a flat JSON containing `"feature_size": 128` inside the CTranslate2 model directory (not nested under `"feature_extractor"` as in `processor_config.json`), otherwise `faster-whisper` defaults to 80 Mel bins.

```python
from faster_whisper import WhisperModel

model = WhisperModel(
    "models/whisper_turbo_hi_ct2_int8",  # or your HF repo ID
    device="cpu",                        # or "cuda"
    compute_type="int8",
)

segments, info = model.transcribe(
    "sample_hindi.wav",
    language="hi",
    task="transcribe",
    beam_size=1,
    condition_on_previous_text=False,
    vad_filter=True,
)
print(" ".join(seg.text.strip() for seg in segments))
```

### 2. PyTorch / Transformers (Merged Checkpoint or LoRA Adapter)

```python
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

model_id = "models/whisper_turbo_hi_merged"  # or your HF repo ID
device = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.bfloat16 if device in {"xpu", "cuda"} else torch.float32

processor = WhisperProcessor.from_pretrained(model_id, language="hi", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=dtype).to(device).eval()
```

To load the **26 MB LoRA adapter** on top of the base model:

```python
from peft import PeftModel
from transformers import WhisperForConditionalGeneration

base = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo", dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, "outputs/lora_r16_hi/final_adapter").merge_and_unload()
```

## Limitations & Known Failure Modes

- **Small training slice:** Trained on only **2.0 hours** of Hindi read/conversational speech from a single `IndicVoices` shard (`train-00000-of-00082.parquet`). Scaling to 10–50+ hours and multiple shards/states will further reduce WER and variance.
- **Standard WER vs. semantic/transliteration equivalence:** `IndicVoices` `normalized` transcripts write English loanwords in Devanagari (e.g., `फिफ्टीन`, `फ्लैट`, `स्केर`). Standard Levenshtein WER penalizes minor vowel/matra spelling variants (`लेक` vs. `लाइक`, `आजार` vs. `आधार`). Pairing WER with semantic metrics (e.g., `sarvamai/llm_wer`) is recommended.
- **Default Silero VAD sensitivity:** Enabling `vad_filter=True` suppresses repetition loops (e.g., dropping one utterance from `78.0% → 34.1%` WER), but default thresholds can occasionally drop short/soft Hindi utterances entirely (e.g., `अरे वही है बजाज के` → `""`). Tune `vad_parameters` (`threshold`, `min_speech_duration_ms`) for production audio.
- **Greedy decoding edge cases:** Evaluated with `beam_size=1` (`num_beams=1`). Short noise-heavy clips can still exhibit occasional hallucinations or repetition without beam search, temperature fallback, or `compression_ratio_threshold` tuning.
- **Not evaluated on other Indic languages** or multi-speaker overlapping conversations (e.g., `IndicDiarBench`).

## License & Acknowledgements

- Base model: [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) (MIT / Apache-compatible ecosystem — verify upstream terms before commercial redistribution).
- Dataset: [`ai4bharat/IndicVoices`](https://huggingface.co/datasets/ai4bharat/IndicVoices) (gated dataset; follow AI4Bharat's dataset license and citation requirements).
- Code & pipeline: Reproducible scripts for stream-once/shard caching, LoRA training, CTranslate2 quantization, benchmarking, and error analysis.
