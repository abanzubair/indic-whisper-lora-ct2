#!/usr/bin/env python3
"""Gradio demo for serving the fine-tuned Hindi Whisper CTranslate2 INT8 model.

Supports microphone recording and audio file upload, optional Silero VAD tuning,
timestamped segments, and live latency / Real-Time Factor (RTF) metrics.
"""

from __future__ import annotations

import inspect
import os
import threading
import time
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
from faster_whisper import WhisperModel

MODEL_DIR = os.environ.get("WHISPER_MODEL_DIR", "models/whisper_turbo_hi_ct2_int8")
DEFAULT_COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "int8")


def _resolve_device_and_compute(requested_device: str | None = None) -> tuple[str, str]:
    device = requested_device or os.environ.get("WHISPER_DEVICE", "auto")
    if device == "auto":
        # CTranslate2 supports NVIDIA CUDA and CPU (not Intel XPU).
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    compute_type = DEFAULT_COMPUTE_TYPE
    if device == "cpu" and compute_type in {"float16", "int8_float16", "bfloat16", "int8_bfloat16"}:
        compute_type = "int8"
    return device, compute_type


_model_lock = threading.Lock()
_cached_model: WhisperModel | None = None
_cached_info: tuple[str, str, str] | None = None


def get_model() -> tuple[WhisperModel, str, str]:
    global _cached_model, _cached_info
    with _model_lock:
        if _cached_model is not None and _cached_info is not None:
            return _cached_model, _cached_info[1], _cached_info[2]
        if not Path(MODEL_DIR).exists():
            raise FileNotFoundError(
                f"CTranslate2 model directory not found at '{MODEL_DIR}'. "
                "Export it first via scripts/merge_and_export_ct2.py or set WHISPER_MODEL_DIR."
            )
        device, compute_type = _resolve_device_and_compute()
        _cached_model = WhisperModel(MODEL_DIR, device=device, compute_type=compute_type)
        _cached_info = (MODEL_DIR, device, compute_type)
        return _cached_model, device, compute_type


def _load_audio_16k_mono(audio_path: str) -> np.ndarray:
    """Decode any audio file to 16 kHz mono float32 without hitting faster-whisper's PyAV kwarg bug."""
    try:
        import soundfile as sf

        data, sr = sf.read(audio_path, dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if sr != 16000:
            import librosa

            mono = librosa.resample(mono, orig_sr=sr, target_sr=16000)
        return np.ascontiguousarray(mono, dtype=np.float32)
    except Exception:
        # Fallback for formats soundfile may not read (e.g. browser mic .webm / .m4a):
        # use PyAV directly without the removed `metadata_errors` kwarg.
        import av

        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        chunks: list[np.ndarray] = []
        with av.open(audio_path, mode="r") as container:
            for frame in container.decode(audio=0):
                for out_frame in resampler.resample(frame):
                    chunks.append(out_frame.to_ndarray().reshape(-1))
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)


def transcribe_audio(
    audio_path: str | None,
    language: str,
    beam_size: int,
    use_vad: bool,
    vad_threshold: float,
    min_speech_ms: int,
) -> tuple[str, str, str]:
    if not audio_path:
        return "", "Upload an audio file or record from your microphone first.", ""

    model, device, compute_type = get_model()
    lang_arg = None if language == "auto" else language
    audio_16k = _load_audio_16k_mono(audio_path)

    t0 = time.perf_counter()
    segments_gen, info = model.transcribe(
        audio_16k,
        language=lang_arg,
        task="transcribe",
        beam_size=int(beam_size),
        condition_on_previous_text=False,
        vad_filter=bool(use_vad),
        vad_parameters={
            "threshold": float(vad_threshold),
            "min_speech_duration_ms": int(min_speech_ms),
        }
        if use_vad
        else None,
    )
    segments: list[Any] = list(segments_gen)
    elapsed_sec = time.perf_counter() - t0

    full_text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    if not full_text:
        full_text = "(No speech detected — try lowering VAD threshold or disabling Silero VAD.)"

    duration_sec = float(info.duration or 0.0)
    rtf = elapsed_sec / duration_sec if duration_sec > 0 else 0.0
    speed = (1.0 / rtf) if rtf > 0 else 0.0
    latency_ms = elapsed_sec * 1000.0

    stats_md = (
        f"**Backend:** `faster-whisper` ({device} / `{compute_type}`)  \n"
        f"**Detected language:** `{info.language}` ({info.language_probability:.1%})  \n"
        f"**Audio duration:** `{duration_sec:.2f} s`  \n"
        f"**Inference latency:** `{latency_ms:.0f} ms` (`{elapsed_sec:.2f} s`)  \n"
        f"**RTF (↓):** **`{rtf:.3f}`** (**`{speed:.2f}×` realtime**)"
    )

    seg_lines = [f"[{seg.start:5.2f}s → {seg.end:5.2f}s] {seg.text.strip()}" for seg in segments if seg.text.strip()]
    seg_text = "\n".join(seg_lines)
    return full_text, stats_md, seg_text


def build_demo() -> gr.Blocks:
    device, compute_type = _resolve_device_and_compute()
    with gr.Blocks(title="Hindi Whisper Turbo LoRA — CTranslate2 INT8") as demo:
        gr.Markdown(
            f"# Whisper Large-v3-Turbo — Hindi LoRA (CTranslate2 INT8)\n"
            f"Fine-tuned on `ai4bharat/IndicVoices` (Hindi) — `40.52% → 29.01%` WER (`bf16`) / "
            f"`30.23%` WER (`int8` + Silero VAD, `788 MB`).  \n"
            f"Serving `{MODEL_DIR}` on **`{device}`** (`{compute_type}`)."
        )

        with gr.Row():
            with gr.Column(scale=1):
                audio_in = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    label="Speak or upload Hindi / Hinglish audio",
                )
                language = gr.Dropdown(
                    choices=["hi", "auto", "en", "ta", "bn", "mr"],
                    value="hi",
                    label="Language",
                )
                beam_size = gr.Slider(minimum=1, maximum=5, step=1, value=1, label="Beam size")
                use_vad = gr.Checkbox(value=True, label="Enable Silero VAD (kills repetition loops)")
                with gr.Accordion("Advanced VAD tuning (for soft/quiet speech)", open=False):
                    vad_threshold = gr.Slider(
                        minimum=0.1,
                        maximum=0.9,
                        step=0.05,
                        value=0.5,
                        label="VAD speech probability threshold",
                    )
                    min_speech_ms = gr.Slider(
                        minimum=50,
                        maximum=500,
                        step=25,
                        value=250,
                        label="Min speech duration (ms)",
                    )
                run_btn = gr.Button("Transcribe", variant="primary")

            with gr.Column(scale=1):
                tb_params = inspect.signature(gr.Textbox.__init__).parameters
                copy_kw: dict[str, Any] = {}
                if "buttons" in tb_params:
                    copy_kw["buttons"] = ["copy"]
                elif "show_copy_button" in tb_params:
                    copy_kw["show_copy_button"] = True
                transcript_out = gr.Textbox(
                    label="Transcription",
                    lines=5,
                    placeholder="Transcript will appear here...",
                    **copy_kw,
                )
                stats_out = gr.Markdown(label="Latency & RTF Stats")
                segments_out = gr.Textbox(
                    label="Timestamped segments",
                    lines=6,
                    interactive=False,
                )

        run_btn.click(
            fn=transcribe_audio,
            inputs=[audio_in, language, beam_size, use_vad, vad_threshold, min_speech_ms],
            outputs=[transcript_out, stats_out, segments_out],
        )

    return demo


if __name__ == "__main__":
    # Preload model at startup so the first user request excludes cold-load latency.
    get_model()
    demo = build_demo()
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        share=os.environ.get("GRADIO_SHARE", "").lower() in {"1", "true", "yes"},
    )
