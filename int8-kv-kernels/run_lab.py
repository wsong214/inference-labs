"""Run the Lab 2 GPU protocol. Refuses to invent timings when CUDA is missing."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(REPO / "kv-cache"))

from int8kv.bench import (  # noqa: E402
    correctness_kernel_a,
    correctness_kernel_b,
    quantization_error_row,
    run_microbenchmarks,
)
from int8kv.cross_profile import profile_quant_linear, profile_speculative  # noqa: E402
from int8kv.e2e import (  # noqa: E402
    decode_ms_per_token,
    install_attention,
    load_model,
    prepare_cache,
)
from int8kv.profile import device_properties, ncu_kernel_b, nsight_probe, profile_steps  # noqa: E402
from int8kv.shapes import (  # noqa: E402
    E2E_DECODE_STEPS,
    E2E_PROMPTS,
    L40S_ALL_IN_USD_PER_HOUR,
    REVISION,
    SERVING_GPU,
)
from int8kv.timing import measure_copy_bandwidth_gbs  # noqa: E402


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Lab 2 GPU measurements need one CUDA device. This process will not invent results."
        )


def profile_kv_decode(model, tokenizer, out_dir: Path, mode: str, dequant_fn=None, decode_fn=None):
    device = torch.device("cuda")
    prompt = torch.randint(0, tokenizer.vocab_size, (1, 256), device=device)
    token = torch.randint(0, tokenizer.vocab_size, (1, 1), device=device)
    cache = prepare_cache(model, "compression", 320, mode, device)
    cache.return_int8 = False
    from benchmark import forward

    for piece in prompt.split(64, dim=1):
        forward(model, cache, piece)
    if mode in ("kernel_a", "kernel_b"):
        cache.return_int8 = True

    def step():
        positions, mask = cache.prepare(1)
        model.model(
            input_ids=token, past_key_values=cache, cache_position=positions,
            attention_mask=mask, use_cache=True,
        )
        cache.finish()

    return profile_steps(step, out_dir / f"kv_{mode}")


def run_e2e(model, tokenizer, out_dir: Path) -> list[dict]:
    from int8kv.triton_kernels import decode_attention_int8, dequant_int8

    device = torch.device("cuda")
    rows = []
    modes = (
        ("baseline", None, None),
        ("kernel_a", dequant_int8, None),
        ("kernel_b", None, decode_attention_int8),
        ("compile", None, None),
    )
    for prompt_len in E2E_PROMPTS:
        prompt = torch.randint(0, tokenizer.vocab_size, (1, prompt_len), device=device)
        decode = torch.randint(0, tokenizer.vocab_size, (1, E2E_DECODE_STEPS), device=device)
        for mode, dequant_fn, decode_fn in modes:
            # Reload a fresh module patch each time from the same weights.
            install_attention(model, mode if mode != "baseline" else "baseline", dequant_fn, decode_fn)
            cache = prepare_cache(model, "compression", prompt_len + E2E_DECODE_STEPS + 8, mode, device)
            try:
                stats = decode_ms_per_token(model, cache, prompt, decode, warmup=4)
                rows.append({"prompt_tokens": prompt_len, "mode": mode, **stats})
            except Exception as exc:
                rows.append({
                    "prompt_tokens": prompt_len, "mode": mode,
                    "error": str(exc), "decode_ms_per_token": None,
                })
    (out_dir / "e2e.json").write_text(json.dumps(rows, indent=2) + "\n")
    failed = [row for row in rows if row.get("error")]
    if failed:
        raise RuntimeError(f"end-to-end decode failed for {len(failed)} cells: {failed[0]['error']}")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "l40s")
    parser.add_argument("--skip-e2e", action="store_true")
    parser.add_argument("--skip-cross-profile", action="store_true")
    args = parser.parse_args()
    require_cuda()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    report = {
        "model_revision": REVISION,
        "device": device_properties(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    report["nsight_probe"] = nsight_probe(out / "nsight")
    report["copy_bandwidth"] = measure_copy_bandwidth_gbs()
    copy_gbs = report["copy_bandwidth"]["copy_gbs"]

    report["correctness_a"] = correctness_kernel_a()
    report["correctness_b"] = correctness_kernel_b()
    report["quantization_error"] = quantization_error_row()
    report["microbench"] = run_microbenchmarks(copy_gbs, out)

    if not args.skip_e2e:
        tokenizer, model = load_model(torch.device("cuda"))
        report["e2e"] = run_e2e(model, tokenizer, out)
        install_attention(model, "baseline")
        report["kv_profile"] = {
            "baseline": profile_kv_decode(model, tokenizer, out / "profiler", "baseline"),
        }
        from int8kv.triton_kernels import decode_attention_int8, dequant_int8
        install_attention(model, "kernel_a", dequant_int8, None)
        report["kv_profile"]["kernel_a"] = profile_kv_decode(
            model, tokenizer, out / "profiler", "kernel_a", dequant_int8, None
        )
        install_attention(model, "kernel_b", None, decode_attention_int8)
        report["kv_profile"]["kernel_b"] = profile_kv_decode(
            model, tokenizer, out / "profiler", "kernel_b", None, decode_attention_int8
        )
        if not args.skip_cross_profile:
            report["quant_profile"] = profile_quant_linear(out / "profiler")
            report["spec_profile"] = profile_speculative(out / "profiler")

    probe_ok = bool(report["nsight_probe"].get("ncu_launch", {}).get("ok"))
    if probe_ok:
        pythonpath = os.pathsep.join([
            str(ROOT / "src"), str(REPO / "kv-cache"),
            str(REPO / "speculative-decoding"), str(REPO / "quantization" / "src"),
        ])
        report["ncu_kernel_b"] = ncu_kernel_b(out / "nsight", pythonpath)
    else:
        report["ncu_kernel_b"] = {
            "attempted": False,
            "note": "Nsight stopped at the probe; Kernel B ncu capture was not run.",
        }

    elapsed_h = (time.time() - started) / 3600
    report["elapsed_hours"] = elapsed_h
    report["gpu"] = SERVING_GPU
    report["hourly_usd"] = L40S_ALL_IN_USD_PER_HOUR
    report["approx_usd"] = elapsed_h * L40S_ALL_IN_USD_PER_HOUR
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({
        "out": str(out),
        "elapsed_hours": elapsed_h,
        "approx_usd": report["approx_usd"],
        "copy_gbs": copy_gbs,
    }, indent=2))


if __name__ == "__main__":
    main()
