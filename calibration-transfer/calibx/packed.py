"""Export the probe recipes to vLLM checkpoint formats without fitting observers."""

from __future__ import annotations

import torch

from .quant import EPS, FP8_MAX, int_params
from .types import GROUPS

FP8_CONFIG = {"quant_method": "fp8", "activation_scheme": "static",
              "ignored_layers": ["lm_head"]}
AWQ_CONFIG = {"quant_method": "awq", "bits": 4, "group_size": 128,
              "zero_point": True, "version": "gemm", "modules_to_not_convert": ["lm_head"]}


def fp8_payload(weight, act_max):
    weight = weight.float()
    amax = torch.as_tensor(act_max, device=weight.device, dtype=torch.float32)
    if amax.numel() != 1 or not torch.isfinite(amax).all() or (amax < 0).any():
        raise ValueError("Expected a finite scalar FP8 activation range")
    weight_scale = weight.abs().amax().clamp(min=EPS) / FP8_MAX
    return {
        "weight": (weight / weight_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn),
        "weight_scale": weight_scale.reshape(1),
        "input_scale": amax.clamp(min=EPS).reshape(1) / FP8_MAX,
    }


def pack_awq_nibbles(values):
    if values.shape[-1] % 8:
        raise ValueError("AWQ GEMM output dimensions must be divisible by eight")
    order = [0, 2, 4, 6, 1, 3, 5, 7]
    shifts = torch.arange(0, 32, 4, device=values.device)
    lanes = values.reshape(*values.shape[:-1], -1, 8)[..., order].to(torch.int64)
    return (lanes << shifts).sum(dim=-1).to(torch.int32).contiguous()


def awq_payload(weight, scale_dtype=None):
    output, width = weight.shape
    groups = weight.float().reshape(output, width // 128, 128)
    scale, zero = int_params(groups, 4)
    q = (torch.round(groups / scale) + zero).clamp_(0, 15)
    return {
        "qweight": pack_awq_nibbles(q.reshape(output, width).T),
        "qzeros": pack_awq_nibbles(zero.squeeze(-1).T),
        "scales": scale.squeeze(-1).T.to(scale_dtype or weight.dtype).contiguous(),
    }


def transform_parameters(model, state, method):
    if method not in {"fp8", "awq"} or state.method != {"fp8": "fp8_static", "awq": "awq_w4"}[method]:
        raise ValueError("Calibration and packed formats must agree")
    if len(state.blocks) != model.n_blocks:
        raise ValueError("Calibration block count does not match the target")
    params = model.hf.state_dict()
    for i, block in enumerate(state.blocks):
        prefix = f"model.layers.{i}."
        if method == "awq":
            for group, name in (("qkv", "input_layernorm.weight"),
                                ("gate_up", "post_attention_layernorm.weight"),
                                ("down", "mlp.up_proj.weight")):
                key = prefix + name
                value = params[key]
                divisor = block[group]["scale"].to(value.device)
                if group == "down":
                    divisor = divisor[:, None]
                params[key] = (value.float() / divisor).to(value.dtype)
        for group, names in GROUPS.items():
            for name in names:
                key = prefix + name
                weight = params.pop(f"{key}.weight")
                if method == "fp8":
                    spec = block[group]
                    if not torch.all(spec["scale"] == 1):
                        raise ValueError("Packed FP8 implements the unsmoothed probe recipe")
                    payload = fp8_payload(weight, spec["act_max"])
                else:
                    if group in block:
                        scale = block[group]["scale"].to(weight.device)
                        weight = weight.float() * scale
                    payload = awq_payload(weight, model.dtype)
                params.update({f"{key}.{suffix}": tensor.cpu() for suffix, tensor in payload.items()})
    return params
