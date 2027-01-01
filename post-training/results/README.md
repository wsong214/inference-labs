# Lab 3 results

GPU training and eval numbers are **not measured** until a Modal run finishes.

This directory will hold:

- `sft_metrics.json` and `dpo_metrics.json` with loss curves, peak memory, and tokens/s
- `generations/{base,sft,dpo}.jsonl`
- `scores.json` with IFEval, GSM8K strict and flexible, MMLU, length, refusal, and repetition
- `pairwise_summary.json` from the Qwen2.5-32B-Instruct-AWQ judge

Do not treat empty files or planned rates as results.
