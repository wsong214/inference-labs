"""End-to-end Qwen2.5-0.5B decode using LabCache plus Kernel A or Kernel B."""

from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from .baselines import kernel_a_then_sdpa, pytorch_dequant_sdpa
from .timing import synchronize

KV_CACHE_DIR = Path(__file__).resolve().parents[3] / "kv-cache"
if str(KV_CACHE_DIR) not in sys.path:
    sys.path.insert(0, str(KV_CACHE_DIR))

from kv_cache import CacheLayout, LabCache  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def load_model(device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, torch_dtype=torch.float16, attn_implementation="sdpa",
    )
    model.to(device)
    model.eval()
    return tokenizer, model


def cache_layout(model, total_tokens: int) -> CacheLayout:
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    return CacheLayout(
        layers=cfg.num_hidden_layers,
        heads=cfg.num_key_value_heads,
        head_dim=head_dim,
        total_tokens=total_tokens,
        sinks=4,
    )


def _sdpa(module, query, key, value, attention_mask):
    if key.shape[1] != query.shape[1]:
        key = key.repeat_interleave(module.num_key_value_groups, dim=1)
        value = value.repeat_interleave(module.num_key_value_groups, dim=1)
    return F.scaled_dot_product_attention(
        query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False,
        scale=module.scaling,
    )


def install_attention(model, mode: str, dequant_fn=None, decode_fn=None, num_splits: int = 1):
    """Patch Qwen2 attention. mode is baseline, kernel_a, kernel_b, or compile."""
    compiled = None
    if mode == "compile":
        compiled = torch.compile(pytorch_dequant_sdpa, fullgraph=False)

    model._int8kv_mode = mode
    for layer in model.model.layers:
        attn = layer.self_attn

        def forward(
            hidden_states,
            position_embeddings,
            attention_mask,
            past_key_value=None,
            cache_position=None,
            _attn=attn,
            **kwargs,
        ):
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, _attn.head_dim)
            query_states = _attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            key_states = _attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            value_states = _attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
            if past_key_value is not None:
                cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
                key_states, value_states = past_key_value.update(
                    key_states, value_states, _attn.layer_idx, cache_kwargs
                )
            seq_q = query_states.shape[-2]
            if (
                mode == "kernel_b"
                and seq_q == 1
                and isinstance(past_key_value, LabCache)
                and past_key_value.quantized
            ):
                key_i8, value_i8, key_s, value_s = past_key_value.int8_views(_attn.layer_idx)
                query = query_states[0, :, 0, :]
                out = decode_fn(
                    query, key_i8, key_s, value_i8, value_s,
                    _attn.num_key_value_groups, num_splits=num_splits,
                )
                attn_output = out[None, :, None, :].transpose(1, 2)
            else:
                if (
                    mode in ("kernel_a", "compile")
                    and isinstance(past_key_value, LabCache)
                    and past_key_value.quantized
                    and key_states.dtype == torch.int8
                ):
                    raise RuntimeError("Kernel A path expects LabCache to dequantize unless return_int8 is set")
                if mode == "kernel_a" and isinstance(past_key_value, LabCache) and past_key_value.quantized:
                    key_i8, value_i8, key_s, value_s = past_key_value.int8_views(_attn.layer_idx)
                    key_fp = dequant_fn(key_i8, key_s)[None]
                    value_fp = dequant_fn(value_i8, value_s)[None]
                    attn_output = _sdpa(_attn, query_states, key_fp, value_fp, attention_mask).transpose(1, 2)
                elif mode == "compile" and isinstance(past_key_value, LabCache) and past_key_value.quantized and seq_q == 1:
                    key_i8, value_i8, key_s, value_s = past_key_value.int8_views(_attn.layer_idx)
                    out = compiled(
                        query_states[0, :, 0, :], key_i8, key_s, value_i8, value_s,
                        _attn.num_key_value_groups,
                    )
                    attn_output = out[None, :, None, :].transpose(1, 2)
                else:
                    attn_output = _sdpa(
                        _attn, query_states, key_states, value_states, attention_mask
                    ).transpose(1, 2)
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            return _attn.o_proj(attn_output), None

        attn.forward = forward


def prepare_cache(model, strategy: str, total_tokens: int, mode: str, device):
    cache = LabCache(cache_layout(model, total_tokens), strategy, device)
    if strategy == "compression" and mode in ("kernel_a", "kernel_b", "compile"):
        cache.return_int8 = True
    return cache


@torch.inference_mode()
def prefill(model, cache, input_ids, chunk: int = 128):
    from benchmark import forward as kv_forward

    for piece in input_ids.split(chunk, dim=1):
        hidden = kv_forward(model, cache, piece)
    return hidden


@torch.inference_mode()
def decode_ms_per_token(model, cache, prompt_ids, decode_ids, warmup: int = 4):
    cache.return_int8 = False
    hidden = prefill(model, cache, prompt_ids)
    if cache.quantized and getattr(model, "_int8kv_mode", "baseline") in ("kernel_a", "kernel_b", "compile"):
        cache.return_int8 = True
    # Teacher-force the provided decode stream so every strategy sees the same tokens.
    stream = decode_ids

    for tok in stream[:warmup]:
        token = tok
        hidden = None
        positions, mask = cache.prepare(1)
        hidden = model.model(
            input_ids=token, past_key_values=cache, cache_position=positions,
            attention_mask=mask, use_cache=True,
        ).last_hidden_state
        cache.finish()
    synchronize()
    start = perf_counter()
    steps = 0
    for tok in stream[warmup:]:
        positions, mask = cache.prepare(1)
        hidden = model.model(
            input_ids=tok, past_key_values=cache, cache_position=positions,
            attention_mask=mask, use_cache=True,
        ).last_hidden_state
        cache.finish()
        steps += 1
    synchronize()
    elapsed = perf_counter() - start
    return {
        "decode_ms_per_token": elapsed * 1000 / steps,
        "timed_steps": steps,
        "warmup_steps": warmup,
    }
