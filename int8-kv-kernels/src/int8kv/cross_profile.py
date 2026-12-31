"""One-step torch.profiler captures on kv-cache, quantization, and speculative decoding."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

from .profile import profile_steps

REPO = Path(__file__).resolve().parents[3]


def profile_quant_linear(out_dir: Path) -> dict:
    sys.path.insert(0, str(REPO / "quantization" / "src"))
    from quantlab.quant import QuantLinear

    linear = nn.Linear(896, 896, bias=True).cuda().half()
    quant = QuantLinear.from_linear(linear, bits=8).cuda()
    x = torch.randn(1, 896, device="cuda", dtype=torch.float16)

    def cached():
        quant(x)

    def forced_unpack():
        quant._cached_weight = None
        weight = quant.dequantized_weight(x.dtype)
        torch.nn.functional.linear(x, weight, quant.bias)

    def fp16():
        linear(x)

    cached()
    return {
        "cached_dense": profile_steps(cached, out_dir / "quant_cached"),
        "forced_unpack": profile_steps(forced_unpack, out_dir / "quant_unpack"),
        "fp16_linear": profile_steps(fp16, out_dir / "quant_fp16"),
    }


def profile_speculative(out_dir: Path) -> dict:
    sys.path.insert(0, str(REPO / "speculative-decoding"))
    from transformers import AutoModelForCausalLM
    from src.config import DRAFT_MODEL_ID, TARGET_MODEL_ID
    from src.models import encode_prompt, load_draft_tokenizer, load_tokenizer
    from src.decode import generate_hf_assisted, generate_target_greedy

    device = torch.device("cuda")
    tokenizer = load_tokenizer()
    draft_tok = load_draft_tokenizer()
    # transformers 4.51 uses torch_dtype; the speculative lab loader passes dtype.
    target = AutoModelForCausalLM.from_pretrained(TARGET_MODEL_ID, torch_dtype=torch.float16).to(device).eval()
    draft = AutoModelForCausalLM.from_pretrained(DRAFT_MODEL_ID, torch_dtype=torch.float16).to(device).eval()
    encoded = encode_prompt(tokenizer, "Name three uses of a KV cache.", device)

    def target_only():
        generate_target_greedy(target, tokenizer, encoded, max_new_tokens=4)

    def draft_verify():
        generate_hf_assisted(target, draft, tokenizer, draft_tok, encoded, max_new_tokens=4, draft_length=4)

    return {
        "target_only": profile_steps(target_only, out_dir / "spec_target"),
        "draft_verify": profile_steps(draft_verify, out_dir / "spec_draft_verify"),
    }
