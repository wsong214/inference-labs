# Lab 2 write-up

Measured on one Modal L40S on 31 Dec 2026. Run `ap-ZyMHgeGCDZTtjMbxQhYRkq`. Artifacts: `results/l40s-2026-12-31/` and `results/modal-l40s.json`. The older `results/l40s/` tree is from 30 Dec and is not this run.

Do not cite the T4 figures in `kv-cache/POST.md` as Lab 2 results. Those numbers are the motivation: INT8 decode was 31.68 ms/token vs full FP16 25.11 and eviction 22.36 at 8,160 tokens on a T4.

## Setup

- GPU: NVIDIA L40S, SM 8.9, 142 SMs, 96 MiB L2
- Stack: torch 2.7.1+cu126, CUDA 12.6, Triton
- Model: `Qwen/Qwen2.5-0.5B-Instruct` revision `7ae557604adf67be50417f59c2c2f167def9a775`
- Copy bandwidth: 256 MiB `uint8` copy, 30 repeats, **630.91 GB/s** (read and write counted)
- Elapsed 0.0359 h, about $0.09 at $2.44/h
- Timing cited below is hot `triton.testing.do_bench` median. Cold rows include a 96 MB L2 read flush inside the timed callable, so cold GB/s is not reported.

Nsight stopped at the probe: `ncu` failed with `LibraryNotLoaded`, and `nsys` was not installed. Kernel B `ncu` capture was not run.

## Correctness

GPU checks compare each kernel to a float32 reference on the same INT8 tensors. `assert_close` with `atol=2e-2`, `rtol=2e-2` is the gate. Lengths: 1, 2, 7, 64, 65, 127, 128, 1024, 4096, 8160.

| Check | Worst max abs | RMSE | Cosine |
| --- | ---: | ---: | ---: |
| Kernel A vs INT8 FP32 dequant | 0.00192 | ~0.00021 | ≥ 0.99999988 |
| Kernel B vs INT8 FP32 attention | 0.00095 | ≤ 0.00020 | ≥ 0.99999988 |
| Kernel B, all-zero V | 0 | 0 | 1.0 |
| Kernel B vs INT8 FP32 at S=1024 | 5.98e-5 | 1.09e-5 | 1.0 |
| INT8 attention vs original FP16 KV at S=1024 | 0.00158 | 0.00048 | 0.99996 |

Quantization vs original FP16 KV is reported separately. INT8 is lossy. The gated max relative error on that comparison is 0.55.

## Hot kernel times

Percent of copy bandwidth uses the measured 630.91 GB/s, not the 864 GB/s datasheet peak.

### Kernel A dequant (K and V)

| S | median ms | GB/s | % of copy |
| ---: | ---: | ---: | ---: |
| 64 | 0.00614 | 8.08 | 1.28% |
| 256 | 0.00717 | 27.71 | 4.39% |
| 1024 | 0.00918 | 86.52 | 13.71% |
| 4096 | 0.01536 | 206.93 | 32.80% |
| 8160 | 0.02355 | 268.86 | 42.61% |

CUDA dequant twin at S=8160: 0.02765 ms, 229.03 GB/s, 36.30% of copy.

### Kernel B decode attention

| S | median ms | GB/s | % of copy |
| ---: | ---: | ---: | ---: |
| 64 | 0.00614 | 3.33 | 0.53% |
| 256 | 0.01229 | 5.79 | 0.92% |
| 1024 | 0.03981 | 6.88 | 1.09% |
| 4096 | 0.14438 | 7.51 | 1.19% |
| 8160 | 0.27955 | 7.72 | 1.22% |

Hot attention baselines at S=8160: PyTorch dequant+SDPA 0.0973 ms, Kernel A then SDPA 0.0901 ms, `torch.compile` dequant+SDPA 0.0707 ms. Kernel B is slower than those three paths on this shape.

CUDA graphs on Kernel B at S=1/16/64: eager ~0.085–0.088 ms, graph replay ~0.010 ms. Short sequences are launch-bound.

## End-to-end decode

Teacher-forced Qwen2.5-0.5B decode, 28 timed steps, includes `lm_head`.

| Prompt tokens | baseline | Kernel A + SDPA | Kernel B | compile |
| ---: | ---: | ---: | ---: | ---: |
| 4064 | 15.26 ms/tok | 20.29 | 18.34 | 20.11 |
| 8160 | 15.44 | 20.29 | 18.54 | 20.57 |

All four modes completed. At 8,160 tokens, Kernel B is 3.10 ms/token slower than the current INT8 baseline, and Kernel A is 4.84 ms/token slower. Kernel A e2e time is almost unchanged from 4k to 8k.

## Profiler

`torch.profiler` tables and Chrome traces in `results/l40s-2026-12-31/profiler/` record CUDA time. The JSON summaries in `report.json` store `cuda_time_total_us: 0` because the exporter reads the wrong field. Use the `.txt` tables or Chrome traces.

KV decode profile is 3 steps after a 256-token prompt, not the 4k/8k e2e lengths:

| Mode | Self CUDA total | Attention kernel |
| --- | ---: | --- |
| baseline INT8 dequant + SDPA | 11.395 ms | flash split-KV 0.427 ms + combine 0.189 ms, 72 calls |
| Kernel A + SDPA | 11.418 ms | `_dequant_kernel` 0.189 ms, 144 calls; flash still present |
| Kernel B | 10.899 ms | `_decode_kernel` 0.625 ms, 72 calls, 8.68 µs/call |

GEMV dominates all three traces (~3.13 ms). Kernel B removes flash attention and adds `_decode_kernel`. CUDA time is similar; e2e is slower, so the gap is outside the attention kernel itself.

Quantization microprofile: cached INT8 linear CUDA 9.73 µs vs forced unpack 40.93 µs vs FP16 linear 9.57 µs. Speculative profile: target-only CUDA 78.6 ms vs draft-verify 126.9 ms over 3 steps.

## Answer

On this L40S run, Kernel A dequant reaches 42.6% of measured copy bandwidth at S=8160 when the cache is hot. Kernel B keeps INT8 KV in registers and matches the float32 INT8 reference, and it does not recover bandwidth or beat dequant-then-SDPA on 0.5B decode. End-to-end, the current INT8 baseline is still the fastest of the four measured modes.

Resume line that matches these numbers: “Wrote Triton INT8 KV dequant and decode-attention kernels for a GQA cache; Kernel A reached 43% of measured L40S copy bandwidth at S=8160, Kernel B matched a float32 INT8 reference, and 0.5B decode stayed slower than the lab’s dequant-then-SDPA path (18.54 vs 15.44 ms/token at 8k).”
