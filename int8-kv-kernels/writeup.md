# Lab 2 write-up

This note will hold the measured L40S results: where fused INT8 attention wins, where dequant+SDPA or `torch.compile` wins, and why the old path paid for an FP16 rewrite.

## Status

The kernels, CPU correctness tests, Modal runner, and benchmark protocol are in this directory. **No Modal job has been run.** This environment has no Modal credentials and no local GPU, so there are no kernel times, bandwidth percentages, profiler splits, or end-to-end ms/token numbers to report.

Nsight has not been probed on an L40S in this write-up. If a later run shows that `ncu` works, `run_lab.py` captures one Kernel B report at S=8160. If the probe fails, the report records that Nsight stopped at the probe.

Do not cite the T4 figures in `kv-cache/POST.md` as Lab 2 results. Those numbers are the motivation: INT8 decode was 31.68 ms/token vs full FP16 25.11 and eviction 22.36 at 8,160 tokens on a T4, with the INT8 path dequantizing to FP16 before SDPA.

## What to measure on L40S

- Copy bandwidth of a ≥256 MB `torch` copy.
- Kernel A and Kernel B cold/hot GB/s as a percent of that copy bandwidth.
- End-to-end decode ms/token at 4k and 8k for current INT8, Kernel A + SDPA, and Kernel B.
- `torch.profiler` split of quantize, dequant, and attention.

Resume bullet, once those numbers exist: “Wrote a Triton INT8 decode-attention kernel for a GQA KV cache; removed FP16 KV materialization, measured X% of L40S copy bandwidth, and cut decode from Y to Z ms/token at 8k vs the lab’s dequant-then-SDPA path, with float32-reference checks.”
