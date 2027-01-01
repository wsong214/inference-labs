Quantization Across Checkpoints: Novelty Stress-Test & Literature Review

This document evaluates the novelty, closest adjacent literature, methodological blind spots, and follow-up search strategy for an empirical study of post-training quantization (PTQ) calibration transfer across sequential LLM post-training checkpoints (SFT -> DPO -> RLVR).

1. Direct Threat Check: Novelty & Remaining Gaps

No paper in the reviewed literature directly transfers fitted PTQ calibration state—such as AWQ scales, SmoothQuant smoothing or activation scales, or GPTQ Hessians—across sequential post-training checkpoints (SFT -> DPO -> RLVR) or evaluates selective block-level recalibration after weight updates. The core empirical question and experimental design remain novel.

The four closest adjacent works, along with the specific gaps that remain open for this project, are detailed below.

Cross-Precision Scale Transfer on Fixed Weights

Reusing Calibration Gains across Model Representations (Xu Cao & Wenxuan Xiao, 2026; arXiv:2610.22771v1) extracts positive group-wise scale updates from a calibrated source representation and installs them into a recipient representation of the same pretrained model without recipient-side optimization. On Qwen3-1.7B (FP/GPTQ INT3), bidirectional transfer retains 76.9–90.5% of text-loss calibration improvement, and on a Llama-3.2-3B control where the four calibrated projections' native tensors remain identical, transfer retains 98.6–99.3%.

The remaining gap is that this work varies precision or representation on fixed weights (or holds calibrated projection weights identical), whereas the proposed study holds the quantization precision and recipe fixed and varies the post-training checkpoint (SFT -> DPO -> RLVR), where the calibrated weights themselves have been updated.

Selective Late-Block Recalibration Under Input Shift

QuAR: Test-Time Adaptation of Quantized ViTs via Single-Pass Quantizer-Aligned Recalibration (Hyeongheon Cha, Young D. Kwon, & Sung-Ju Lee, 2026; arXiv:2610.08358v1) performs selective block recalibration—targeting late blocks 8–11 across 16 interfaces plus the head input—via single-pass per-channel affine recalibration of activations entering frozen quantizers. Crucially, QuAR demonstrates that recalibrating early blocks (0–3), middle blocks (4–7), or all 12 blocks collapses accuracy below no-adaptation (32.12%, 43.29%, and 31.93% vs. 47.68% on W6A6 ImageNet-C), while late-block recalibration reaches 53.42% (full QuAR 54.36%).

The remaining gap is that QuAR addresses test-time input distribution shift on frozen-weight Vision Transformers by shifting test activations back toward source moments, rather than handling weight updates across LLM post-training checkpoints or refitting PTQ weight-quantization state (AWQ, SmoothQuant, or GPTQ).

Outlier Spatial Stability During Online Fine-Tuning

Quaff: Quantized Parameter-Efficient Fine-Tuning under Outlier Spatial Stability Hypothesis (Hong Huang & Dapeng Wu, 2025; arXiv:2505.14742v1) formalizes the Outlier Spatial Stability Hypothesis (OSSH), showing that activation outlier channels retain stable spatial positions during fine-tuning while their magnitudes fluctuate. Because of these magnitude shifts, static SmoothQuant-style scaling degrades, motivating online momentum scaling exclusively for invariant outlier channels.

The remaining gap is that Quaff operates online during PEFT fine-tuning (retaining <5% full-precision outlier weights) rather than transferring or selectively recalibrating offline PTQ state across full-parameter SFT -> DPO -> RLVR checkpoints.

Online RL Rollout Calibration Staleness

HiFloat4 Format for End-To-End Reinforcement Learning Post-Training of Large Language Models (arXiv [ID uncertain]) explicitly observes that static PTQ calibration (smoothing, scaling, clamping) goes stale from RL step t to t+1 and notes that SmoothQuant performs poorly in FP4 RL. QaRL: Rollout-Aligned Quantization-Aware RL for Fast and Stable Training under Training–Inference Mismatch (Hao Gu et al., 2026; arXiv:2604.07853v1) aligns learner and quantized rollout precision during RL training.

The remaining gap is that both works target online RL rollout acceleration (via sparse residual branches or QAT/STE alignment) rather than offline PTQ calibration transfer across released checkpoints.

2. Categorized Literature Summary

To contextualize how existing work informs each research question, the table below organizes the relevant papers into three functional categories: calibration reuse and staleness, selective recalibration and drift predictors, and evaluation metrics and calibration data curation. Unverified metadata or statistics are marked as [uncertain].

Category / Title	Authors & Year	Venue / arXiv ID	RQ / Angle	Key Empirical Finding
Calibration Reuse, Staleness & Outlier Stability
Reusing Calibration Gains across Model Representations	Xu Cao, Wenxuan Xiao (2026)	arXiv:2610.22771v1	RQ1 (Transferability)	Bidirectional FP/GPTQ-INT3 transfer on Qwen3-1.7B retains 76.9–90.5% of text-loss improvement; Llama-3.2-3B control retains 98.6–99.3%.
Quaff	Hong Huang, Dapeng Wu (2025)	arXiv:2505.14742v1	RQ1, RQ2 (SmoothQuant & OSSH)	Outlier channels keep stable spatial indices while magnitudes fluctuate; targeted momentum scaling yields 1.73x speedup, 30% memory savings, +0.6% GPQA on Phi-3.
HiFloat4 Format for E2E RL Post-Training	[uncertain] ([uncertain])	arXiv ([uncertain])	RQ1 (RL calibration staleness)	Static PTQ calibration goes stale at step t+1; SmoothQuant performs poorly in FP4 RL; Rollout-ResQ-S2:4 narrows Qwen2.5-3B GSM8K gap to BF16 to -1.39 (vs. -3.59 naive HiF4).
QaRL	Hao Gu et al. (2026)	arXiv:2604.07853v1	RQ1 (RL quantization mismatch)	Quantized rollouts drop Qwen3-8B math from 51.8% to 43.9%; QaRL TBPO recovers to 48.9% (+5.5 on Qwen3-30B-A3B MoE).
D-QReLO	Junlin Li et al. (2026)	arXiv:2604.16940v1	RQ1 (SFT delta scale)	Large-scale SFT amplifies delta magnitudes (avg abs 0.0024), breaking BitDelta/Delta-CoMe; D-QReLO retains ~94% performance (+7.83% over Delta-CoMe).
Selective Recalibration, Sensitivity & Drift Predictors
QuAR (Test-Time Adaptation of Quantized ViTs)	Hyeongheon Cha, Young D. Kwon, Sung-Ju Lee (2026)	arXiv:2610.08358v1	RQ2, RQ3 (Selective block recalibration)	On W6A6 ViT-B ImageNet-C, late blocks (8–11) reach 53.42% (full QuAR 54.36% vs. 47.68% No Adapt), while early (0–3), middle (4–7), or all 12 blocks collapse to 32.12%, 43.29%, 31.93%; downstream gain K_{>\ell} falls ~4.4x early-to-late.
The Structure of Quantization Damage in LLMs	Jundong Hu, Shekar Ramachandran (2026)	arXiv:2609.01587v2 (AXIOM)	RQ2, RQ3 (Localizer failure)	Across 9 models, circuit drift (r=+0.05 controlled), boundary site (\le 13\% recovery in 6/9 models), and weight-std/reconstruction error fail to predict recoverable layers; recovering 75% of gap takes ~half the layers in 8/9 models (Qwen3-8B is concentrated).
Towards Superior Quantization Accuracy (SensiBoost & KurtBoost)	Feng Zhang et al. (2025)	arXiv:2503.06518v1	RQ2, RQ3 (Sensitivity & kurtosis)	Layer sensitivity patterns persist across model families and fine-tuned variants; SensiBoost/KurtBoost cut PPL up to 9% on 3-bit Llama-3-8B with ~2% extra memory.
Component Type, Not Reconstruction Error, Predicts Attention Quantization Sensitivity	Kasun Dewage, Marianna Pensky, Suranadi De Silva (2026)	Preprint ([venue/arXiv ID uncertain])	RQ2 (Predictors)	Reconstruction error has R^2=0.044 with \Delta\text{PPL}, whereas component type (W_V vs. W_K/W_Q) explains 38–51% of variance ([numbers from synthesis source]).
Beyond Scalar Sensitivity (CASA)	Akihiro Yoshida, Yuma Ichikawa (2026)	Preprint ([venue/arXiv ID uncertain])	RQ2 (Proxy distortion bound)	Proves optimal scalar sensitivity proxies incur multiplicative distortion up to \sqrt{\kappa(\mathbf{A})\kappa(\mathbf{B})} (10^1–10^{13} in LLMs).
D2Quant	[uncertain] (2026)	arXiv:2602.02546v1	RQ2 (Activation shift)	Identifies systematic mean shift at post-attention LayerNorm from attention quantization; 57.22 vs. 54.05 avg 2-bit accuracy on Qwen3-8B.
Metrics, Objectives & Calibration Data
Model-Preserving Adaptive Rounding (YAQA)	Albert Tseng et al. [uncertain] (2025)	arXiv:2505.22988v1	RQ1 (KL vs. PPL)	Forward D_{\text{KL}} to FP model distinguishes models with identical PPL; YAQA-A reduces INT4 Llama 3.1 8B Instruct D_{\text{KL}} from 0.038 (LDLQ) to 0.028.
G2PTQ	[uncertain] (2026)	arXiv:2609.31009v1	RQ1 (Block MSE + Final KL)	Combines intermediate block-wise MSE with final-block KL, refreshing 1st/2nd-order stats per block; halves W2A16 KL vs. GPTAQ (1.83 to 0.90).
REAL-Q	Qian Zhang et al. (2026)	arXiv:2609.00049v1	RQ1 (Hessian staleness / KL)	Frozen Hessians suffer "information misalignment"; layer-wise MSE gradients have near-zero cosine alignment with true E2E KL gradient; cuts W4A16 KL up to ~49%.
Alignment-Aware Quantization (AAQ)	[uncertain] ([year uncertain])	arXiv:2511.07842v3	RQ1 (Safety vs. PPL)	Standard W4A4 PTQ erases RLHF safety (57.2 vs. 62.6 FP16) despite low PPL; AAQ recovers Safety to 60.1.
Target-Aware Calibration Data Selection (DPQ)	Zhen Yang et al. (2026)	arXiv:2608.21019v1	Pilot Setup (Calibration data)	Calibration composition matters more than size s; DPQ-r75 cuts SQuAD2 boundary-acc deviation from 0.4553 to 0.2125 and JSD from 0.0387 to 0.0158; partially transfers to AWQ (mean rank 1.97).
Preserving LLM Capabilities through Calibration Data Curation (COLA)	[uncertain] ([year uncertain])	arXiv:2510.10618v1	Pilot Setup (Domain & sizing)	Calibration saturates at <1K (hundreds of samples), but domain mismatch can cause larger drops than changing compression methods; MathQA boosts math +5.92 pp for quantization.

3. Methodological Recommendations for the Pilot Design

The literature reveals five specific blind spots in standard PTQ evaluation pipelines that directly affect RQ1, RQ2, RQ3, and the pilot calibration setup.

3.1 Avoid Relying Solely on Weight-Delta Norms or Local Reconstruction MSE (RQ2)

The Structure of Quantization Damage in LLMs shows that circuit drift, boundary computation sites, weight standard deviation, and local reconstruction error all fail to predict which layers actually recover accuracy when protected; on Qwen3-8B, reconstruction error is even negatively related to recovery. Similarly, Component Type, Not Reconstruction Error, Predicts Attention Quantization Sensitivity reports that reconstruction error has R^2=0.044 with \Delta\text{PPL}, whereas component type (W_V vs. W_K/W_Q) explains 38–51% of variance.

Recommended Action: Include component-type (W_V, down_proj, post-LayerNorm vs. un-normalized inputs) and block depth / downstream gain (K_{>\ell}) alongside weight and activation drift statistics, and validate all predictors against causal per-block recalibration.

3.2 Include a "Late-Blocks-Only" Baseline in RQ3

QuAR demonstrates that recalibrating early (0–3) or middle (4–7) blocks—or all blocks—can collapse accuracy below no-adaptation because upstream adjustments are re-quantized and amplified through downstream frozen quantizers (K_{>\ell} is ~4.4x larger early than late), whereas late-block recalibration attenuates residual error.

Recommended Action: Compare drift-ranked top-k block selection against a simple last-k-blocks baseline and an early-k-blocks negative control to test whether selective recalibration of early layers compounds error through downstream stale-calibrated blocks.

3.3 Disaggregate SmoothQuant-Style Static W8A8 FP8 Drift

Quaff shows that while outlier channel indices stay spatially stable during fine-tuning, their magnitudes fluctuate—breaking static SmoothQuant scaling. Additionally, QuAR (Table 40) finds that pre-quant interfaces without a preceding LayerNorm (attn.proj, mlp.fc2) suffer ~6.5x larger code-distribution drift (0.365 vs. 0.056) than post-LayerNorm interfaces (attn.qkv, mlp.fc1), and D2Quant highlights systematic mean shifts at post-attention LayerNorm.

Recommended Action: Measure (a) channel smoothing factor s transfer alone (recomputing post-smoothing FP8 activation scales on the target checkpoint) versus (b) transferring both s and static activation scales. Add per-channel moment MAD or L1 code-histogram distance at attn.proj and mlp.fc2 as a diagnostic.

3.4 Stress-Test the 64-Sequence Calibration Subset for Domain Sensitivity

A pilot using two disjoint 64-sequence subsets (capped at 512 tokens) evaluated on 64 math and 64 general sequences is vulnerable to domain mismatch. COLA shows that calibration domain mismatch (such as general text vs. MathQA/CodeQA) can cause larger capability drops than changing the quantization algorithm itself, and DPQ shows that calibration composition matters more than size s.

Recommended Action: Ensure the 64-sequence calibration subsets are domain-stratified (matching the math + general evaluation mix) rather than purely generic pretraining text, and note that 128 sequences is a common baseline in recent PTQ evaluations if variance across the two 64-sequence repeats proves high.

3.5 Add an Alignment and Option-Margin Check Alongside Forward KL

YAQA and G2PTQ strongly validate teacher-forced forward KL and block-wise output MSE over perplexity alone. However, AAQ shows that standard PTQ can silently erode RLHF alignment even at low perplexity, and DPQ shows that quantization distorts option-probability margins and Jensen–Shannon divergence (JSD).

Recommended Action: Track option-margin \Delta / JSD (as in DPQ) or a lightweight refusal/alignment probe on SFT -> DPO -> RLVR to catch preference-boundary drift that general text KL might under-weight.

4. Refined Search Queries for Follow-Up Verification

If any corner of the design—such as FP8 static activation scale drift, GPTQ inverse-Hessian reuse, or Tülu 3 8B stage-wise benchmarks—requires further verification before locking the full protocol, the following six narrow queries target the remaining edge cases:

1. "activation scale" OR "smoothing factor" "post-training" OR "DPO" OR "RLVR" quantization transfer — Checks for any late-2026 SmoothQuant/FP8 transfer work across alignment stages.
2. "AWQ" "salient channels" OR "scaling factors" "fine-tuning" OR "checkpoint" reuse — Checks specifically for AWQ scale reuse across weight updates.
3. "GPTQ" "inverse Hessian" OR "Cholesky" reuse OR stale "fine-tuned" OR "checkpoint" — Targets the optional GPTQ stretch goal.
4. "selective recalibration" OR "partial recalibration" "transformer blocks" quantization LLM — Checks for LLM-specific analogs to QuAR's selective late-block recalibration.
5. "FP8" "static activation" scale drift "fine-tuning" OR "RL" LLM — Targets static W8A8 FP8 activation range staleness specifically.
6. "Tülu 3" OR "Tulu 3" quantization "SFT" "DPO" "RLVR" — Checks whether stage-wise PTQ has been benchmarked on the Tülu 3 8B checkpoint chain.
