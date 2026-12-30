# Lab 3 write-up

Status: CPU data prep finished. GPU training and eval are not measured.

## Question

After LoRA SFT, does DPO produce a genuine improvement in instruction following and reasoning, or does it mainly increase verbosity and superficial polish?

## Method

- Base: Qwen2.5-7B, revision `d149729398750b98c0af14eb82c78cfe92750796`, ChatML added at SFT.
- SFT: 6,000 license-filtered Tulu-3 examples, LoRA r=16, lr 2e-4, one epoch, seed 42.
- DPO: 2,000 UltraFeedback pairs, beta 0.1, **lr 5e-6**, new LoRA on the merged SFT model, reference log-probs precomputed.
- Hardware: SFT and eval on L4; DPO on A100-40GB; pairwise judge Qwen2.5-32B-Instruct-AWQ on L40S.
- Eval: IFEval 541, GSM8K 200, MMLU 570, style metrics, 40 pairwise prompts with order swap.

## CPU data prep (measured)

- SFT pool after filters: 703,998 of 939,343 rows. Dropped 9,500 No Robots rows, 9,202 rows with IFEval/GSM8K/MMLU 8-gram overlap, and length/prompt-window failures. Sampled 6,000 with seed 42. Mean length 394 tokens. Packed-token total **3,065,152**. Unknown-license sources are dropped on a fresh prep. The committed 6,000-example slice was rechecked against the Tulu-3 card: PersonaHub subsets are ODC-BY-1.0, Hardcoded is CC-BY-4.0, TableGPT is MIT, and OpenMathInstruct-2 GSM is CC-BY-4.0.
- The Tulu mix still contains `tulu_v3.9_open_math_2_gsm8k_50k` (420 rows in the 6,000). The 8-gram check is the contamination control; this is not a claim that the slice is GSM8K-free by source name.
- DPO pool after filters: 51,311 pairs. Dropped 3,808 score ties and 5,294 over-length pairs. Sampled 2,000. Mean prompt / chosen / rejected tokens: 120 / 387 / 316. A later check of the committed 2,000 pairs found every prompt at most 512 tokens and every prompt-plus-completion length at most 1,021, so the trainer limits would not truncate this slice.
- Eval ids: IFEval 541, GSM8K 200, MMLU 570 across 57 subjects, pairwise 40.

## GPU results

Not measured. Modal credentials were not available in the build environment, so no GPU job was started and no scores are reported here. Approximate spend: **$0**.

When a run finishes, this section should report:

- base vs SFT vs SFT+DPO on IFEval, GSM8K strict and flexible, and MMLU, with paired deltas
- mean output tokens, refusal rate, 3-gram repeat
- pairwise win rate and length-controlled win rate from the 32B judge
- whether the DPO effect is capability, style, or forgetting

A null GSM8K change is allowed. One seed is not a variance estimate.
