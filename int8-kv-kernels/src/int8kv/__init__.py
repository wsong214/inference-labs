"""INT8 KV decode kernels for the inference-labs cache layout."""

from .metrics import compare_outputs
from .quantize import dequantize_int8, quantize_labcache

__all__ = ["compare_outputs", "dequantize_int8", "quantize_labcache"]
