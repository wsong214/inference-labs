# Quantization Across Checkpoints

## When does post-training require recalibration?

**Status:** Historical plan as of 2026-12-30, before the GPU runs. The smoke and pilot have since completed. See the [pilot audit](../calibration-transfer/PILOT_AUDIT.md) for the executed design, verified results, and departures from this plan. The protocol below is retained as written.

When a post-trained checkpoint replaces its predecessor, can the deployment pipeline reuse its quantization calibration state? I will test this on Tülu 3 8B by quantizing each target with both its own calibration and calibration from an earlier checkpoint. The deliverables are a reproducible experiment in the inference-labs GitHub repo and a 10-minute read for an inference or ML-systems hiring manager.

RQ1 is a complete project if transfer succeeds, fails broadly, or remains inconclusive within the available budget. RQ2 and RQ3 need evidence of material, localized failure before implementation. The 8B study measures the fraction of calibration work that can be avoided. Repeated checkpoint releases motivate the experiment. Large-model deployments and quantized RL rollouts are applications to test separately.

A near-zero transfer penalty is the outcome this pilot is built to interpret. A sample of the pinned checkpoints found median relative weight change of about 0.12% from SFT to RLVR, with about 70% of sampled BF16 weights unchanged. [What a Weight Update Buys](https://arxiv.org/abs/2610.37719) reports the same scale and also finds that Tülu’s DPO update moves outputs far more than a random update of the same size, so small weight drift does not settle the reuse question. The controls below exist so that a small penalty can be read against the value of calibration, a larger update, and the BF16 shift between checkpoints.

| Question | Decision the experiment informs |
| --- | --- |
| RQ1 · Transferability | Can we reuse source calibration on an updated target within a specified distortion tolerance? |
| RQ2 · Predictability | Can cheap checkpoint statistics identify blocks whose recalibration improves target quality? |
| RQ3 · Efficiency | Can selective recalibration approach native calibration quality while reducing measured calibration work? |

## Prior work and scope

- Cross-precision transfer of learned groupwise scale adjustments has precedent. This study changes the training checkpoint while holding precision and the quantization recipe fixed. [Cross-Precision Transfer, Non-Local Context, and Capacity-Readout Boundaries of Scale Calibration in Low-Bit LLMs](https://arxiv.org/abs/2610.22771)
- Weight-space arithmetic transfers a donor-derived direction that improves quantization robustness. This study transfers fitted calibration state and quantizes the recipient's weights without adding a donor-derived update. [Zero-Shot Quantization via Weight-Space Arithmetic](https://arxiv.org/abs/2604.03420)
- SmolLM3 already has a stage-wise 3-bit quantization analysis. Figure 3 shows degradation falling through SFT and APO. DAQ studies preserving post-training weight updates via data-free quantization. The comparison here is between fresh and reused calibration on the **same** target. [Training Dynamics Impact Post-Training Quantization Robustness, Fig. 3](https://arxiv.org/pdf/2510.06213#page=5) · [DAQ](https://arxiv.org/abs/2603.22324)
- Quaff reports that static scaling fails as outlier magnitudes shift during fine-tuning, even when outlier channel positions stay stable. [Quaff](https://arxiv.org/abs/2505.14742)
- FP8-RL recalibrates FP8 KV-cache scales at every RL step. QuRL applies a one-time scaling before RL because per-step GPTQ is too expensive. Both concern online rollouts. This study transfers offline PTQ state across released checkpoints. [FP8-RL](https://arxiv.org/abs/2601.18150) · [QuRL](https://arxiv.org/abs/2602.13953)
- QuantLRM feeds fine-tuning weight-update signals into channel importance for AWQ-style quantization across SFT, DPO, and RL models. It does not reuse a predecessor’s fitted calibration state on a later checkpoint. [QuantLRM](https://arxiv.org/abs/2602.02581)
- Calibration-sample variation can move quantized quality. The two, and on the primary pair four, calibration fits measure that sensitivity. [How Does Calibration Data Affect the Post-training Pruning and Quantization of Large Language Models?](https://arxiv.org/abs/2311.09755)

The contribution is a controlled measurement of state reuse across released post-training checkpoints and, if warranted, a held-out test of selective recalibration. Priority for this exact experiment remains unverified. Recurrent residual quantization is out of scope: it changes the weight representation across precisions, while this study holds precision fixed.

### What the follow-up literature changes

| Evidence | Consequence for this study |
| --- | --- |
| [HiFloat4](https://arxiv.org/pdf/2607.26515) discusses stale calibration statistics between online RL updates. Quaff studies stable outlier channel positions with shifting magnitudes during parameter-efficient fine-tuning. | The broad staleness hypothesis has precedent. Measure the incremental penalty of transferring specific fitted state between released checkpoints at a fixed precision and on matched inputs. Test whether channel identity and magnitude move together. |
| [The Structure of Quantization Damage](https://arxiv.org/abs/2609.01587) tests precision restoration. [Component Type](https://arxiv.org/abs/2609.26173) finds weak predictive power for reconstruction error in attention quantization. | Precision restoration and refreshing calibration are different interventions. Use block error to nominate candidates, then directly measure how much output KL changes when their calibration is replaced at fixed precision. |
| [QuAR](https://arxiv.org/abs/2610.08358) finds large differences between early and late interventions under input shift in vision transformers. | Include both first and last blocks as baselines. Which depth works best on Tülu remains open. |
| [Calibration data curation](https://arxiv.org/abs/2510.10618) and [target-aware selection](https://arxiv.org/abs/2608.21019) study dependence on calibration data and target behavior. | Match calibration domain token budgets across fits, retain per-domain estimates, and examine changes near decision boundaries. |
| [YAQA, Table 2](https://arxiv.org/abs/2505.22988) reports 4-bit KL of 0.028–0.061 on Llama 3.1 8B Instruct, including LDLQ 0.038 and DiscQuant 0.061. | A transfer excess of a few thousandths of a nat can sit between an absolute floor and a relative floor. The pilot uses one tolerance. |

The reviewed studies leave a specific question open. For a fixed, updated target, how much of the excess distortion from reusing an earlier checkpoint's fitted state can we reverse by refreshing just part of that state? The search cannot establish a first-in-literature claim.

## Weekend pilot

| Item | Specification |
| --- | --- |
| Checkpoints | Base [Llama 3.1 8B](https://huggingface.co/meta-llama/Llama-3.1-8B) at `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b`, [SFT](https://huggingface.co/allenai/Llama-3.1-Tulu-3-8B-SFT/tree/f2a0b46b0cfda21003c6141b1ff837b7e165524d), [DPO](https://huggingface.co/allenai/Llama-3.1-Tulu-3-8B-DPO/tree/a7beb67e33ffd01cc87ac3b46cadc1000985b8db), [RLVR](https://huggingface.co/allenai/Llama-3.1-Tulu-3-8B/tree/666943798adbde0b1aff34626007e26986a3c107). Pin these revisions. |
| Transfers | Primary gate: SFT → RLVR. Larger-update control: base → SFT. Reserve DPO → RLVR for prospective RQ2 validation. SFT → DPO is dropped from the pilot because it is a subset of the primary transition and adds little drift. |
| Methods | Simulated AWQ W4A16 G128 and SmoothQuant-style static W8A8 FP8 E4M3. No-calibration references: AWQ with every scale set to 1, and dynamic per-token FP8 with no static range fit. |
| Fits | Two disjoint calibration subsets for every native fit. Two extra subsets on the primary AWQ pair only, for four primary AWQ fits. |
| Per target | Target BF16, native calibration, source calibration, and the matching no-calibration reference. Share each BF16 reference across methods and fits. |
| Data | Calibration from GSM8K `main/train` and UltraChat `train_sft`, packed to 512 tokens and balanced by token count. Off-policy evaluation from GSM8K `main/test` and UltraChat `test_sft`. On-policy evaluation from frozen RLVR greedy continuations, plus IFEval prompts with frozen RLVR continuations. Details below. |
| Budget | One Modal L40S 48 GB, four physical CPU cores, 32 GiB host memory, about $2.44/hour. Pre-smoke estimate 3.5–5.5 GPU-hours and $8.54–$13.42, including added controls. Cap $15, enforced with a Modal timeout. Runtime is unmeasured. [Modal pricing](https://modal.com/pricing) |
| Deferred scope | Olmo 3 Think, GPTQ, speculative decoding, KV compression, free-running task confirmation, packed runtime benchmarks, and static INT8 SmoothQuant. |

Checkpoint lineage is documented by the releases and reproduction commands, with exact training parent revisions unconfirmed. Inference applies to these released checkpoints and sampled workloads. Tülu configs report vocabulary size 128264. Llama 3.1 8B reports 128256. Encode every condition with the Tülu tokenizer from the pinned SFT revision after checking that the base tokenizer agrees on the evaluation strings. [Checkpoint compatibility notes](tulu-compatibility.md)

### Base-model access

On 2026-12-30, unauthenticated download of `meta-llama/Llama-3.1-8B` returned HTTP 401. The same machine’s existing Hugging Face login could read the gated repo at revision `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b`. Modal runs must attach the existing `huggingface-secret` as `HF_TOKEN`. If that secret cannot read the official repo, use the ungated mirror [unsloth/Meta-Llama-3.1-8B](https://huggingface.co/unsloth/Meta-Llama-3.1-8B) at `e9a141a2091ea561b96483212645a2a05e6f99fc` and record the substitution. If neither source loads, drop base → SFT, keep the SFT → RLVR gate, and mark the larger-update control `not_measured`. Do not paste tokens into logs or the write-up.

### Data

Pin dataset revisions: [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) `740312add88f781978c0658806c59bc2815b9866`, [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) `8049631c405ae6576f93f445c6b8166f76f5505a`, [google/IFEval](https://huggingface.co/datasets/google/IFEval) `966cd89545d6b6acfd7638bc708b98261ca58e84`. Sampling seed 0.

Tülu RLVR trained on [allenai/RLVR-GSM-MATH-IF-Mixed-Constraints](https://huggingface.co/datasets/allenai/RLVR-GSM-MATH-IF-Mixed-Constraints), which includes the GSM8K train split. Evaluation math items therefore come from GSM8K `main/test` (1,319 rows). Calibration math items come from GSM8K `main/train` (7,473 rows). UltraChat is absent from the published Tülu 3 SFT mixture list, which does include No Robots, so UltraChat is the chat source. Do not use `HuggingFaceH4/no_robots` for evaluation.

Format every item with the Tülu chat template. For GSM8K, the user turn is the question and the assistant turn is the worked answer with calculator annotations stripped. For UltraChat, keep the first user turn and the following assistant turn only. Pack calibration streams by concatenating formatted examples until each sequence reaches 512 tokens, then truncate. Each calibration subset contains 16,384 math tokens and 16,384 chat tokens. Two primary subsets are disjoint by source item. The two extra primary AWQ subsets are disjoint from those two and from each other.

On GSM8K `main/test`, the Tülu tokenizer counted a mean of 162 tokens and a median of 154 tokens for question plus answer, with a median answer of 95 tokens. Thirty-two unpacked math examples would therefore supply about 5,200 tokens against up to 16,384 tokens of 512-token chat sequences. Token-balanced packing is required.

Off-policy evaluation uses 64 GSM8K test items and 64 UltraChat `test_sft` items, each capped at 512 tokens. Split that set 64/64, stratified by domain, into a ranking split and a confirmation split. The RQ1 gate uses only the 64 confirmation sequences. On-policy evaluation uses 24 GSM8K test questions, 24 UltraChat `test_sft` prompts, and 16 IFEval prompts. Generate one greedy continuation from the RLVR BF16 target, cap new tokens at 256, freeze the token IDs, and score every condition on those frozen sequences. IFEval has no canonical completion, so it appears only in the on-policy set. All 64 on-policy sequences are the on-policy confirmation set. There is no on-policy ranking split.

Drop any evaluation item whose normalized prompt text duplicates a calibration item. Feed identical token IDs to every condition for a given example. Compute diagnostics on assistant continuation tokens, excluding prompt and padding. Log token counts by domain. Report math and chat separately, and keep base → SFT off the same slope as SFT → RLVR.

### Quantization state

| Method | Reuse from source | Recompute on target |
| --- | --- | --- |
| AWQ W4A16 G128 | Activation-informed per-channel factors and the validated module mapping for applying them | Equivalent weight transforms, groupwise quantization scales, zero points and integer codes |
| SmoothQuant-style static W8A8 FP8 | Channel smoothing factors and static activation scales derived from source post-smoothing activation ranges | Equivalent weight transforms, weight scales and FP8 weight values |
| GPTQ, stretch | Damped inverse-Hessian factors and any associated column ordering | Target codes and weight scales using the transferred factors for quantization error compensation |

**AWQ settings.** Asymmetric W4A16, group size 128, zero point enabled, clipping disabled, `n_grid=20`, `duo_scaling=False`. Scales stay activation-only so transferred state is not mixed with target weight statistics. The [llm-awq reference](https://github.com/mit-han-lab/llm-awq/blob/main/awq/quantize/auto_scale.py) skips `o_proj` when grouped-query shapes differ, and LLM Compressor skips that mapping by default. This pilot includes `o_proj`, with grouped-query scales reduced on the KV dimension and expanded with the `repeat_kv` layout, because that projection is part of the reuse question. Save the chosen grid index and the full 20-point loss curve for every group. Fit each block on BF16 inputs, as the reference code does. The simulated implementation stores `Q(W·s)/s` in the original coordinates so a spliced block is a weight swap.

**FP8 settings.** Keep static FP8 as the second method, and add dynamic per-token FP8 as the no-static-range reference. Use E4M3, per-tensor activation scales, per-channel weight scales, a max observer, and SmoothQuant strength `alpha=0.5`. Smooth every linear projection, including `o_proj` and `down_proj`. Share scales across fused Q/K/V and gate/up groups. Clamp to the finite E4M3 range before the cast. Static INT8 SmoothQuant is the more conventional stale-range test and stays deferred unless the smoke run shows FP8 ranges barely move.

Fit native and source state with the same packed texts within each subset. Zero-recalibration transfer uses no target calibration forwards or target activation statistics. Keep quantization scope, rounding, observers, smoothing hyperparameters and exclusions fixed. The no-calibration references measure what calibration is worth. They are controls, not methods under test for reuse.

Report, on every run, per-projection overlap of the top 1% of input channels by absolute activation maximum and median absolute log magnitude change on those source channels, with a fixed numerical floor. Collect each checkpoint’s own BF16 activations on the ranking split before smoothing. Compare attention output and MLP down projections with Q/K/V and gate/up projections.

### FP8 attribution check

If full FP8 transfer produces material excess KL under the rule below, test one intermediate condition on the affected target. Freeze SFT smoothing factors, apply them to the target, then fit fresh static activation ranges on the same calibration subset in those transformed coordinates. Charge the required target forwards as partial recalibration. Recompute target weight scales throughout.

- Full transfer KL minus intermediate KL measures the benefit of refreshing ranges conditional on source smoothing.
- Intermediate KL minus native KL measures the residual penalty with target-fitted ranges under each smoothing choice.

Report both signed differences on paired prompts. The decomposition depends on refresh order. Exclude diagnostic target observations from the transfer algorithm.

### Preflight and execution

1. Pin the model, tokenizer, dataset, code and environment revisions. Build small offline checks for paired input identity, masked metrics, smoothing equivalence before quantization, calibration serialization, and the absence of observer updates during transfer. Verify that the source-to-target module mappings agree, including the `o_proj` grouped-query mapping.
2. On a separate 16-item development slice, smoke-test SFT and RLVR with each method and both no-calibration references. Check finite logits, actual activation rounding and range saturation in static FP8, quantized weight settings, and repeatability when the same calibration state is reapplied. Record peak device and host memory. Compare timings for source fitting, target fitting, transform and quantization, evaluation, model loading, and any packing. Measure a BF16 numerical noise floor by rerunning the development slice at a different batch size.
3. Forecast the full pilot cost from the measured smoke run and remaining work. If the projection exceeds $15, stop and ask before launching the full grid. Do not silently drop to the primary condition. Set the Modal timeout to the remaining budget at $2.44/hour, with a few minutes reserved for saving outputs. Count Azure only after actual GPU allocation is confirmed.
4. Run conditions sequentially on one GPU under one run ID for the whole pilot. Resume that ID only for the same code and settings. Cache fitted state and stream block summaries and vocabulary-sized logit chunks. Checkpoint outputs after each condition. Mark missing or failed cells explicitly.

Land the work in the top-level `calibration-transfer/` directory. The existing `quantization` lab has no AWQ implementation to extend.

## Endpoints and analysis

**RQ1 primary endpoint.** On each confirmation prompt, average the forward KL from target BF16 to the quantized target over the assistant tokens. Compute KL in FP32 from cached final hidden states. Excess KL is transfer KL minus native KL on identical prefixes. Weight prompts equally within domain and weight the two domains equally. Report both domain estimates as well. Report native and transfer KL alongside the difference and its paired interval. Name the four primary AWQ fits `F1`–`F4`. The gate uses each of those four fits separately. The average across the four fits is descriptive.

**No-calibration value.** On the same confirmation prompts, report native KL minus no-calibration KL. If that gap is small relative to native KL, reuse can look safe even when transferred state is stale. Report this for AWQ scales-to-1 and for dynamic FP8.

**BF16 shift.** Report forward KL from source BF16 to target BF16 on the same confirmation tokens for base → SFT and SFT → RLVR. A near-zero shift means the workload barely exercises what post-training changed.

**Cross-fit calibration noise.** On the primary AWQ target, for each native fit `Fi` and each other fit `Fj`, apply `Fj`’s native scales to the target and compare with `Fi`’s native quantization. The pairwise excess is KL(`Fj` scales on the target) minus KL(`Fi` native quantization) on the same confirmation prompts. Fit `Fi`’s cross-fit calibration-noise excess is the maximum of those three pairwise excesses. This is stale state with no weight change. The transfer penalty on `Fi` has to exceed that fit’s noise excess before it counts as material. Repeat the same four-fit procedure on the on-policy confirmation set when forming the on-policy decision.

**Local drift endpoint.** Feed each native and transferred block the same target BF16 block inputs. For each block, compute output squared error divided by the squared norm of that block’s BF16 residual update, using the same token mask. Compare the two normalized errors and retain propagated end-to-end errors separately. Define positive excess for a block as the positive part of transfer error minus native error. Rank the eight highest blocks on `Fi`’s ranking split and score the share of positive excess on `F{i+1}`’s confirmation split, cycling `F1 → F2 → F3 → F4 → F1`. All four directed checks must be reported. High concentration at a near-zero positive-excess mass provides little evidence.

**Supporting diagnostics.** Report the difference in argmax flip rates relative to target BF16 and signed changes in the logit gap for the fixed BF16 winner and runner-up. Log state drift by module and activation saturation where applicable. Report winner changes by BF16 margin quartile using cutoffs frozen on the ranking split. These are token-level diagnostics. Claims about refusal or preference behavior require a dedicated task evaluation.

Use stratified, paired prompt bootstrap intervals with the same sampled IDs in all conditions. Tokens inside a prompt are not independent. Prompt intervals describe evaluation variability conditional on those fits. Treat blocks and model releases as fixed conditions. Save per-prompt and per-block summaries so intervals and ranks can be recomputed. Use pilot variance to size any confirmation study.

## Decisions after the pilot

Designate **AWQ SFT → RLVR** as the prespecified gate. FP8, base → SFT, no-calibration value, and BF16 shift assess scope. An FP8-only failure does not open RQ2. It motivates a separate confirmation run with its own prespecified test. AWQ was designed to depend little on its calibration sample, so the single AWQ gate is a conservative reuse test. Static activation ranges remain the more plausible place for staleness to appear.

The four primary AWQ fits `F1`–`F4` all enter the gate. For each fit, compute native KL, transfer KL, excess KL, and a 95% paired bootstrap interval on that fit’s confirmation split. The off-policy tolerance on fit `Fi` is **T_i = max(0.001 nats/token, 0.10 × Fi’s native KL)** on the off-policy confirmation split. The on-policy tolerance uses the same formula on that fit’s on-policy native KL: **T_i^on = max(0.001 nats/token, 0.10 × Fi’s on-policy native KL)**. Advancing originally required exceeding both floors, which is exceeding the larger. Reuse on a fit requires the whole interval to sit below that fit’s T. Material on a fit requires the whole interval to sit above that fit’s T. Every remaining per-fit case is inconclusive.

Per-fit off-policy label for `Fi`: reuse if the upper 95% bound is below `T_i`; material if the lower 95% bound is above `T_i`; otherwise inconclusive.

On-policy intervals use a stratified paired prompt bootstrap over the 64 on-policy sequences, with equal prompt weight within domain and equal domain weight across math, chat, and IFEval.

Per-fit on-policy label for `Fi`: reuse if the on-policy upper 95% bound is below `T_i^on`; material if the on-policy lower 95% bound is above `T_i^on` and that fit’s on-policy excess exceeds that fit’s on-policy cross-fit noise; otherwise inconclusive.

Combine the four off-policy labels by unanimity. The combined off-policy decision is reuse if every fit is reuse, material if every fit is material, and inconclusive otherwise, including any mix of labels. Combine the four on-policy labels the same way. Off-policy and on-policy decisions disagree when those two combined labels differ. Localized and diffuse are both the material label for this comparison.

Apply the rules in this order. The first match wins.

1. **Invalid.** Any required primary cell is missing or failed, including any of `F1`–`F4`, a smoke check failed, or the BF16 batch-size noise floor is at least half of the smallest off-policy `T_i`. Stop. Make no RQ1 claim.
2. **Inconclusive.** Any fit’s off-policy 95% excess-KL interval is not entirely below `T_i` and not entirely above `T_i`, or the four off-policy labels are not unanimous, or the combined off-policy and on-policy decisions disagree, or a fit whose off-policy interval is entirely above `T_i` has a point excess that does not exceed that fit’s cross-fit calibration-noise excess. Use remaining budget only after a new forecast. If that forecast exceeds $15, stop and ask.
3. **Reuse within tolerance.** All four fits have an off-policy upper 95% bound below `T_i`, and the combined on-policy decision is also reuse. Finish RQ1. Report the tolerance, the workload, the no-calibration value, and the base → SFT sensitivity result.
4. **Material penalty.** All four fits have an off-policy lower 95% bound above `T_i`, each fit’s excess exceeds that fit’s cross-fit calibration-noise excess, and the combined on-policy decision is also material.
   - **Localized.** Each of the four directed concentration checks is at least 50%, and each scored fit’s positive-excess mass exceeds the noise floor. Advance to the recovery check.
   - **Diffuse.** Otherwise. Finish RQ1, report that damage is not concentrated in the MSE ranking, and keep localization open.

These thresholds are working engineering tolerances, fixed before inspecting evaluation results, and they apply to the teacher-forced diagnostic. Downstream quality has its own acceptance criterion if a deployment recommendation is pursued.

Worked checks, using confirmation excess KL. Unless a check says otherwise, all four fits have the same numbers, the on-policy numbers match the off-policy numbers, and on-policy cross-fit noise is the same as off-policy cross-fit noise.

- Native KL 0.04, excess 0.002, interval 0.0018–0.0022: T = 0.004, interval entirely below T, reuse.
- Native KL 0.005, excess 0.0012, interval 0.0006–0.0018: T = 0.001, interval crosses T, inconclusive.
- All four fits entirely above T, excess larger than cross-fit noise, all four directed concentration checks at least 50%: localized.
- Same material penalty with every directed concentration check at 0.31: diffuse.
- Interval entirely above T but excess no larger than that fit’s cross-fit noise: inconclusive.
- Three fits reuse and one fit material: inconclusive.
- All four fits reuse off-policy, and all four fits material on-policy: inconclusive.

### Direct recovery check before RQ2

On the primary AWQ transfer, construct a hybrid by replacing the selected blocks’ transferred channel scales with cached native target scales. Rebuild affected weights from clean target BF16 at identical W4A16 settings. Keep transforms that share a normalization or input path together. Evaluate four eight-block sets per fit on the confirmation prompts: the cross-fit MSE ranking, blocks 0–7, blocks 24–31, and a uniformly spaced set (indices 1, 5, …, 29). Reuse identical sets when they coincide.

For a set S, compute recovery = (KL_transfer − KL_hybrid(S)) / (KL_transfer − KL_native) using means over the same prompts. Report the numerator in nats/token, a paired bootstrap interval and the signed ratio. Negative recovery means the intervention hurt. Values above one are possible. Suppress the ratio when the denominator interval includes zero.

**Screening rule.** Pursue RQ2 only if the MSE-selected hybrid’s confirmation excess KL versus native has an upper 95% bound below `T_i` on all four primary fits. A 50% recovery fraction is reported, and it does not open RQ2 if the hybrid still misses T. If a fixed baseline meets T on all four fits and the MSE set does not, prioritize the simpler policy for held-out validation. If only a baseline succeeds, validate it on fresh prompts before profiling. If all tested sets fail, report the tested interventions and uncertainty.

This screen uses precomputed native state and the same confirmation split as the concentration check. Independent validation and a timed selective fit are required for claims about savings.

## Conditional RQ2 and RQ3

Develop a ranking rule on **SFT → RLVR**, then freeze it and evaluate on **DPO → RLVR** using new evaluation prompts. Because the two comparisons share the RLVR recipient, this tests transfer to another source for the same target. A second target or ladder is needed to assess generalization across recipients.

If DPO → RLVR shows no material penalty under the same ordered rules, that pair cannot validate recovery. Freeze the ranking anyway, validate it on a fresh prompt split of SFT → RLVR, and mark cross-source validation `untested`. Base → SFT remains the sensitivity control. It is not the held-out selector test.

1. Start with data-free relative block weight drift. Compare it with random rankings over several seeds, uniformly spaced blocks and both first-k and last-k blocks. Track drift separately by projection type before aggregating to blocks. Add a cheap activation probe only if its measured cost fits the calibration budget. Charge any target activation collection used by the selection rule to its compute budget.
2. Measure the end-to-end benefit of replacing each selected block's source state with target-calibrated state while preserving the original precision and quantization scope. Evaluate actual KL recovery versus random and simple selectors at matched block budgets. Shared transforms must be applied consistently within each selected module group.
3. Test small fixed budgets of 2, 4 and 8 blocks with full reuse and full native calibration as endpoints. Add a cheaper full-recalibration baseline that uses one quarter of the calibration tokens or a 5-point AWQ grid. Initially, splicing native state is a quality feasibility test. To measure efficiency, execute a separate procedure that fits only selected blocks and profiles all activation propagation and search work.
4. Report selected blocks as a percentage, calibration FLOPs estimated from executed operations, synchronized calibration GPU-seconds and wall time, and total artifact preparation time. Include predictor time and costs common to both pipelines such as loading and packing. Report incremental target-update cost and amortized cost including the initial source fit. Repeat timing under the same cache and warmup policy. Compare quality against the same tolerance T used for the reuse decision.
5. Validate selected configurations with a supported packed implementation before making deployment claims. Check that the intended effective format and kernel ran, compare quality against the simulated reference, and measure downstream accuracy and runtime separately if discussed. Report measured efficiency at the tested scale. Treat scaling to larger models as a separate experiment.

If GPTQ is later added, record that FP32 Hessians can occupy about 33 GB per fit and will not share this L40S plan without a separate memory check.

## Repository and write-up

Land the experiment in `calibration-transfer/` with pinned dependencies, offline tests, a smoke preset and a documented Modal entry point. Save manifests, input IDs, calibration configuration, per-prompt and per-block summaries, profiling rows and exclusions under the pilot run ID. Publish a reproducible analysis command and a release asset for any large raw outputs. Keep preliminary and estimated numbers labeled and trace every result to its run. Until a GPU run exists, every result cell stays unmeasured.

The 10-minute write-up will lead with the deployment decision and scope, show a transfer penalty plot with intervals, and explain what changed across methods and transitions. Include the no-calibration value and the base → SFT control beside the primary gate. Add a block-level plot where it explains the decision. Include a measured quality–calibration cost curve only if selective recalibration runs. Close with the supported reuse guidance, remaining uncertainty and reproduction instructions.

## Choices recorded for this revision

- Primary gate stays AWQ SFT → RLVR. A dual-method gate would need a multiplicity correction and would change the prespecified test.
- Base → SFT replaces SFT → DPO. The larger update is the sensitivity control the null result needs.
- The two thresholds collapse to T = max(0.001, 0.10 × native KL). The YAQA-scale dead zone then has a decision.
- Static FP8 stays as the second method, with dynamic FP8 as its no-calibration reference. Static INT8 is deferred to keep the weekend grid inside the cap.
- `duo_scaling` is off so transferred AWQ state remains activation-derived.
- `o_proj` is included, departing from the GQA default skip.
- Four AWQ fits run only on the primary pair. All four enter the gate. The rest of the grid stays at two fits and is descriptive.
- On-policy disagreement uses the same T formula on on-policy native KL, the same per-fit interval rule, and unanimity across the four fits. The combined off-policy and on-policy labels must match.
- Budget overruns stop and ask, matching the repo rule.
