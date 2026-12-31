# Lab 2: INT8 KV decode kernels

Hiring signal: CUDA/Triton, transformer internals, numerical correctness, profiling, memory-bandwidth reasoning.

**Research question.** On one L40S, for Qwen2.5-0.5B decode shapes, how much of the INT8 KV slowdown is materializing FP16 K/V, and can a Triton decode kernel that dequantizes in registers recover bandwidth without changing the stored cache? The GPU moved from L4 to L40S after L4 workers stayed queued.

The existing `kv-cache/` study stores K and V as INT8 with one FP16 scale per head vector, then `LabCache.update()` rewrites the visible cache as FP16 on every step. This lab keeps that storage format and attacks the rewrite.

## What ships

- **Kernel A.** Triton fused INT8 dequant: INT8 `[Hkv, S, D]` × FP16 scales → FP16.
- **Kernel B.** Decode-only attention (`seq_q = 1`) with GQA, online softmax in FP32, and INT8 K/V dequantized in registers. Optional split-KV.
- **CUDA dequant twin.** Raw `__global__` Kernel A compiled with `torch.utils.cpp_extension`.
- CPU clones of the same math, float32 references, and correctness tests.
- Benchmark protocol: measured copy bandwidth, 96 MB L2 read flush, cold and hot timings, `triton.testing.do_bench`, CUDA events, CUDA graphs on short S.
- End-to-end 0.5B decode at 4,064 and 8,160 prompt tokens.
- Cross-project `torch.profiler` on `kv-cache/`, `quantization/`, and `speculative-decoding/`.

Prefill stays on dequant + SDPA. Out of scope: paged KV, FlashAttention prefill, backward, 7B weights, A100, rewriting vLLM.

## CPU tests (no GPU, no Modal)

```sh
cd int8-kv-kernels
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.51.3 numpy
PYTHONPATH=src python -m unittest discover -s tests -v
```

`kv-cache/tests/test_cache.py` must still pass after the backward-compatible `LabCache.return_int8` hook.

## GPU run on Modal

Needs Modal credentials (`modal token set` or `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET`). One L40S, `cpu=4`, `memory=32768`, region unset. Planning rate **$2.44/h** all-in. The function returns and the container stops. Do not deploy a warm app.

```sh
cd int8-kv-kernels
python -m pip install -r requirements.txt
modal run modal_lab.py --run-id l40s
```

Results land on Volume `int8-kv-kernels` under the run id. Download with:

```sh
modal volume get int8-kv-kernels /l40s results/l40s-2026-12-31
```

The 31 Dec 2026 L40S artifacts are in `results/l40s-2026-12-31/`. Do not mix them with the older `results/l40s/` tree.

## Correctness rules

1. Kernel vs the same INT8 tensors: dequant in float32, then attention in float32.
2. Quantization error vs original FP16 KV is reported separately. INT8 is lossy.

Report max abs error, RMSE, and cosine similarity. Max relative error is computed only on elements with `|ref| >= 1e-3`. `assert_close` with `atol=2e-2`, `rtol=2e-2` is a gate, not the reported metric.

## Status

See [writeup.md](writeup.md). L40S numbers from 31 Dec 2026 are in `results/l40s-2026-12-31/`. Hot Kernel A dequant reached 42.6% of measured 630.91 GB/s copy bandwidth at S=8160. Kernel B matched the float32 INT8 reference and was slower than dequant-then-SDPA on 0.5B decode.
