"""Compile and launch the raw CUDA INT8 dequant twin of Kernel A."""

from __future__ import annotations

from pathlib import Path

import torch

_EXT = None
ROOT = Path(__file__).resolve().parents[2]


def load_extension(build_dir: str | None = None):
    global _EXT
    if _EXT is not None:
        return _EXT
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA dequant requires a GPU")
    from torch.utils.cpp_extension import load

    kwargs = {
        "name": "int8kv_cuda_dequant",
        "sources": [str(ROOT / "csrc" / "dequant_int8.cu")],
        "extra_cuda_cflags": ["-O3"],
        "verbose": False,
    }
    if build_dir:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
        kwargs["build_directory"] = build_dir
    _EXT = load(**kwargs)
    return _EXT


def dequant_int8_cuda(quantized: torch.Tensor, scales: torch.Tensor, build_dir: str | None = None):
    ext = load_extension(build_dir)
    return ext.dequant_int8(quantized, scales)
