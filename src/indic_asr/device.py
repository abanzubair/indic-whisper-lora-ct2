"""Shared device detection & memory helpers for Intel XPU, NVIDIA CUDA, and CPU."""

from __future__ import annotations

from typing import Any


def has_xpu(torch_mod: Any) -> bool:
    return bool(hasattr(torch_mod, "xpu") and torch_mod.xpu.is_available())


def has_cuda(torch_mod: Any) -> bool:
    return bool(torch_mod.cuda.is_available())


def detect_device(torch_mod: Any, requested: str = "auto") -> str:
    """Return 'cuda', 'xpu', or 'cpu'."""
    if requested != "auto":
        return requested
    if has_cuda(torch_mod):
        return "cuda"
    if has_xpu(torch_mod):
        return "xpu"
    return "cpu"


def device_name(torch_mod: Any, device: str) -> str:
    if device == "cuda" and has_cuda(torch_mod):
        return str(torch_mod.cuda.get_device_name(0))
    if device == "xpu" and has_xpu(torch_mod):
        return str(torch_mod.xpu.get_device_name(0))
    return "cpu"


def supports_bf16(torch_mod: Any, device: str) -> bool:
    if device == "cuda" and has_cuda(torch_mod):
        return bool(torch_mod.cuda.is_bf16_supported())
    if device == "xpu" and has_xpu(torch_mod):
        fn = getattr(torch_mod.xpu, "is_bf16_supported", None)
        return bool(fn()) if callable(fn) else False
    return False


def preferred_dtype(torch_mod: Any, device: str) -> Any:
    if device in {"cuda", "xpu"}:
        return torch_mod.bfloat16 if supports_bf16(torch_mod, device) else torch_mod.float16
    return torch_mod.float32


def synchronize(torch_mod: Any, device: str) -> None:
    if device == "cuda" and has_cuda(torch_mod):
        torch_mod.cuda.synchronize()
    elif device == "xpu" and has_xpu(torch_mod):
        torch_mod.xpu.synchronize()


def reset_peak_memory(torch_mod: Any, device: str) -> None:
    if device == "cuda" and has_cuda(torch_mod):
        torch_mod.cuda.reset_peak_memory_stats()
    elif device == "xpu" and has_xpu(torch_mod):
        fn = getattr(torch_mod.xpu, "reset_peak_memory_stats", None)
        if callable(fn):
            fn()


def peak_memory_mb(torch_mod: Any, device: str) -> float:
    if device == "cuda" and has_cuda(torch_mod):
        return float(torch_mod.cuda.max_memory_allocated() / (1024**2))
    if device == "xpu" and has_xpu(torch_mod):
        fn = getattr(torch_mod.xpu, "max_memory_allocated", None)
        if callable(fn):
            return float(fn() / (1024**2))
    return 0.0
