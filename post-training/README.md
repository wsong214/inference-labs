# Lab 3: LoRA SFT then DPO on Qwen2.5-7B

Run the commands in this README from `post-training`.

The question is whether DPO after a short LoRA SFT run improves instruction following and reasoning, or mainly changes length and polish.

Training starts from [`Qwen/Qwen2.5-7B`](https://huggingface.co/Qwen/Qwen2.5-7B) **base** at revision `d149729398750b98c0af14eb82c78cfe92750796`. ChatML is applied at SFT time. The SFT mix is a license-filtered 6,000-example slice of [`allenai/tulu-3-sft-mixture`](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture). DPO uses 2,000 pairs from [`allenai/ultrafeedback_binarized_cleaned`](https://huggingface.co/datasets/allenai/ultrafeedback_binarized_cleaned). Checkpoints scored: base, SFT, and SFT+DPO.

## Design changes from the written proposal

- DPO learning rate is **5e-6**. The proposal range 5e-7 to 1e-6 is a full-finetune range and is too low for LoRA.
- SFT, DPO, and eval run on one **L40S**. DPO stays off L4 because BF16 7B chosen+rejected may not fit 24 GiB. L40S has 48 GiB, and the smoke DPO peak was 18.7 GiB.
- The 40-prompt pairwise slice is judged by **Qwen2.5-32B-Instruct-AWQ** on an L40S, with order swapped. Human labels are not available. The judge is a style check, not ground truth.
- Dollar caps are treated as planning numbers. Containers still stop when a stage ends.

One seed (42). A 1-point DPO gap is not a real effect. A null GSM8K delta with a moved IFEval or length is a valid result. If DPO raises length-controlled pairwise win rate and IFEval is flat or down, the write-up says style.

## What is measured

| Set | n | Role |
| --- | ---: | --- |
| IFEval | 541 | prompt-strict and instruction-strict |
| GSM8K | 200, seed 42 | collapse and reasoning screen; strict `####` match and flexible last-number match |
| MMLU | 570 (10 per subject) | forgetting screen, 0-shot |
| Length / refusal / 3-gram repeat | all generations | style confound |
| Pairwise | 40 held-out prompts, order swapped | 32B open-model judge |

SFT recipe: LoRA r=16, alpha=32, dropout=0.05, targets q/k/v/o/gate/up/down, BF16, no packing, max length 1024, effective batch 16, lr 2e-4, cosine, 1 epoch. DPO: beta 0.1, lr 5e-6, precomputed reference log-probs, new LoRA on the merged SFT model.

## CPU setup

```sh
python -m pip install -r requirements.txt
python -m unittest tests.test_offline -v
python scripts/prepare_data.py
```

`prepare_data.py` drops No Robots, other non-commercial sources, and sources whose license is unknown. It drops examples that do not fit 1,024 tokens, runs an 8-gram overlap check against IFEval, GSM8K, and MMLU, and writes the pinned eval ids. DPO pairs are kept only when prompt tokens plus each completion fit the trainer limits (`max_prompt_length=512`, `max_length=1024`). The committed slice has 6,000 SFT examples, 3,065,152 packed tokens, and 2,000 DPO pairs.

## Modal

Needs Modal credentials (`MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`, or `~/.modal.toml`).

```sh
python scripts/run_on_modal.py
python scripts/run_on_modal.py --stage smoke
```

The default entrypoint caches weights, runs the 50-step / 20-step smoke, then SFT, DPO, L40S eval, the 32B judge, and CPU scoring. `--stage resume` skips cache, smoke, and SFT, then runs DPO, eval, judge, and score from an existing `sft/merged` checkpoint. Each function sets `scaledown_window=10` and exits when the stage finishes.

If the smoke SFT rate is under 400 tok/s, the full run cuts to 4,000 SFT examples and 1,500 DPO pairs.

Evaluate Base and an existing SFT checkpoint before training DPO. Use fresh output IDs for the smoke and full evaluation.

```sh
modal run modal_lab.py --stage base-sft --source-run-id lab3-maskfix --run-id lab3-base-sft-smoke-01 --examples-per-set 6
modal run modal_lab.py --stage base-sft --source-run-id lab3-maskfix --run-id lab3-base-sft-01
```

The smoke saves sample generations. The full evaluation saves paired generations and CPU scores to `lab3-results` under the requested output ID. Both checkpoints use greedy decoding and the same ChatML stop tokens.


## Results

See [results/README.md](results/README.md). GPU numbers are not filled in until a Modal run completes. This repo does not invent those numbers.

## License

Lab code is MIT, matching the rest of this repository. Vendored IFEval is Apache 2.0; see `third_party/NOTICE`. Tulu-3 and UltraFeedback keep their dataset licenses. No Robots (CC-BY-NC-4.0) is excluded from the SFT slice.
