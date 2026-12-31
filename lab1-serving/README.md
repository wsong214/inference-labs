# Lab 1. 7B serving sweep on one L40S

Run the commands in this README from `lab1-serving`.

This lab asks which change makes Qwen2.5-7B-Instruct cheaper to serve on one L40S: BF16, FP8, AWQ INT4, or prefix caching on a shared prefix. It also records whether the limit is prefill, decode bandwidth, queueing, or KV-cache capacity, and compares a short SGLang BF16 slice against vLLM. The serving GPU moved from L4 to L40S after L4 workers stayed queued; every serving cell uses that same L40S type.

The streaming `/v1/completions` client, token-event TTFT, `ignore_eos`, NVML samples, and incomplete-run exclusion follow [`llm-serving/`](../llm-serving/). Chunked prefill stays on and is logged; that budget sweep already lives in `llm-serving/`. INT8 KV internals stay in [`kv-cache/`](../kv-cache/).

## Pins

| Role | Checkpoint | Revision |
| --- | --- | --- |
| BF16 | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` |
| FP8 | `RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic` | `ac476eaa998e2828f703e2be7d2a36f4cdfa2d4a` |
| AWQ | `Qwen/Qwen2.5-7B-Instruct-AWQ` | `b25037543e9394b818fdfca67ab2a00ecc7dd641` |

Engine: vLLM 0.11.2, tensor parallel 1, `--max-model-len 8192`, `--gpu-memory-utilization 0.90`, `--max-num-seqs 32`, `--max-num-batched-tokens 8192`, KV cache BF16. Prefix caching is off for the precision sweep and the quality gate. Measured cells keep CUDA graphs; `--enforce-eager` is not used.

Hardware request: one Modal L40S, region unset, `cpu=4`, `memory=32768`. Planning rate **$2.44/h** all-in (`$1.99` GPU + 4 cores + 32 GiB). Temperature 0. Seed 2026. The T4 quantization `gpu-small` job is unchanged.

SGLang image pin: `lmsysorg/sglang:v0.5.12.post1-cu130`. The slice logs the installed SGLang version at boot.

Quality items are frozen in `eval/`: 500 GSM8K test ids and 1,000 stratified MMLU test ids, seed 2026. `eval/eval_manifest.json` pins `openai/gsm8k` at `740312add88f781978c0658806c59bc2815b9866` and `cais/mmlu` at `c30699e8356da336a370243923dbaf21066bb9fe`, plus a SHA-256 of each ordered item-id list. The loader refuses to score when the loaded ids do not match. MMLU grading accepts a lone A–D letter or a letter after an explicit answer marker; any other reply is unparsed and wrong.

## What this directory does not contain yet

No GPU numbers are committed here. Modal credentials were not available in the build environment, so the grid has not been run. Do not treat this README as a result.

## CPU tests

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q
```

## Run on Modal

Needs a Modal token (`modal token new`) and, if Hugging Face rate limits bite, a Modal secret named `huggingface-secret`.

```bash
python -m pip install modal
modal run modal_lab.py
```

That entrypoint:

1. Caches the three pinned checkpoints on Volume `lab1-serving-weights`.
2. Starts `quantization/modal_quantization_lab.py`'s `gpu-small` grid on a T4, requesting `cpu=2` and `memory=16384`.
3. Runs vLLM Phase 0, Phase 1, quality, Phase 2, Phase 3, and the BF16 prefix-on comparison on one L40S. Each precision keeps one server up for smoke, the closed-loop grid, and quality.
4. Runs the SGLang smoke and slice on a second L40S image.
5. Writes `lab1-results.zip` and copies T4 quantization rows to `results/quantization-t4/`.

Stop leftover containers:

```bash
modal app stop lab1-serving --yes
modal app stop quantization-lab --yes
```

The existing quantization job can also be run as it stands:

```bash
cd ../quantization
modal run modal_quantization_lab.py
```

## Local GPU

```bash
python -m pip install -r requirements-gpu.txt
python run_lab.py --out runs/local
python analyze.py --run runs/local
```

SGLang needs its own image or install. `run_lab.py --skip-sglang` runs the vLLM phases only.

## Phases

- Phase 0: one short cell per precision, concurrency 1, 8 requests. Hard stop if FP8 is not W8A8, AWQ does not load, prefix caching is not off, or the startup log is missing `GPU KV cache size` or `Maximum concurrency for N tokens`. If vLLM prints KV size and max-model-len concurrency but omits the 256-token line, Lab 1 derives 256-token concurrency as KV tokens / 256.
- Phase 1: BF16 / FP8 / AWQ × concurrency 1 and 8 × short 128/128 and RAG 2000/256 × 3 repeats. Concurrency 32 on short chat only if max concurrency for 256-token sequences is at least 32.
- Phase 5: 500 GSM8K + 1,000 MMLU, greedy, same items, prefix cache off. Report accuracy, paired delta vs BF16, McNemar p, and the 95% CI. Any item error is a hard stop; `quality_summary.json` keeps the raw error count.
- Phase 2: best two Phase 1 configs by short-chat cost per million output tokens. Shared 2,000-token prefix, cache off vs on, concurrency 8, 3 repeats.
- Phase 3: Phase 1 winner, mixed 90/10 short/RAG, Poisson arrivals, 150 requests, two rates, 3 repeats.
- Phase 6: SGLang BF16 short and RAG at concurrency 1 and 8, 2 repeats, then one shared-prefix cache-on cell on both engines.

Goodput profiles, frozen before the grid:

| Profile | Short TTFT | RAG TTFT | TPOT |
| --- | --- | --- | --- |
| Interactive | 500 ms | 2,000 ms | 25 ms |
| Batch | 2,000 ms | 8,000 ms | 40 ms |

Cost uses measured busy-GPU throughput and the $2.44/h all-in L40S rate. Interactive TPOT 25 ms is tight for published L40S BF16 decode (~21 ms) and reachable for FP8 (~14 ms).
