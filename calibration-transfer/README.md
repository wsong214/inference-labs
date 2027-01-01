# Reusing quantization calibration across LLM checkpoints

Run commands from `calibration-transfer`. This study asks whether a deployment pipeline can reuse the calibration state from an earlier checkpoint when it quantizes updated model weights.

## Executive summary

Post-training largely preserved the activation channel rankings used by AWQ in the Tülu 3 8B checkpoints I tested. The largest excess KL appeared in a single-domain AWQ stress probe, where the recipe, calibration token count, and evaluation domain differed from the mixed-domain FP8 probes. Reusing Base calibration cut packed vLLM preparation time by **47.5–87.5%** with zero target calibration. The full Tülu benchmark found a nominal **+2.35 percentage point** GSM8K gain for AWQ transfer in one calibration fit, while the paired IFEval intervals still allow drops of roughly three points.

## Where transfer held up

I kept the recipient weights fixed. The native arm fitted calibration on those weights, and the transfer arm used the donor’s fitted state. Both arms quantized the same recipient and scored the same continuation tokens. Forward KL measures how far each quantized distribution moves from the BF16 recipient distribution. **Excess KL** subtracts native KL from transfer KL, so it isolates the incremental effect of calibration reuse. KL is averaged over scored tokens within each prompt and then over prompts.

![Excess teacher-forced KL by probe and corrupt-state control](docs/figures/fig1_kl_invariance.png)

The mixed-domain Base transfers stayed close to fresh calibration. On Tülu, static FP8 added 0.00021 and 0.00065 nats/token across the two fits. Reducing AWQ weights to three bits raised native KL to about 0.36, while transfer changed it by +0.00221 and −0.00527. That contrast matters when diagnosing quantization quality: a large absolute error can come from the recipe even when donor calibration reproduces the native result.

The largest positive transfer penalties appeared when Tülu was calibrated on one domain and evaluated on the other. Math-only AWQ added +0.00555 and +0.00321 on chat. Chat-only AWQ added −0.00033 and +0.00587 on math. On Olmo, the largest positive mismatch penalty was +0.00159. The variation across fits and checkpoints is why I treat these as failure probes. The experiment does not establish a universal multiplier or show that mixed calibration beats every single-domain fit.

## What stayed stable

![AWQ activation salience and scalar FP8 activation range drift](docs/figures/fig2_mechanistic_drift.png)

Tülu Base → RLVR AWQ salience vectors had a median cosine similarity of **0.996** and a median top-1% channel Jaccard overlap of **0.822**. The cosine measures direction. Jaccard asks whether the same channels are near the top of the ranking and is the more direct check on outlier membership. Salience vectors still moved in magnitude, with **9.1%** median relative L2 drift. The saved AWQ salience vectors are per-channel mean absolute input activations. The fitted AWQ scales also depend on a selected exponent.

For static FP8, the fitted activation range is a scalar per module group. The median relative scalar drift in the corresponding probes was **4.1%** on Tülu Base → RLVR and **11.5%** on Olmo Base → Think. The figure shows absolute log ratios, with Tülu transitions taken from the pilot for coverage across the ladder. Channel Jaccard is undefined for these scalars. The pilot saved per-channel maxima as a separate proxy, whereas the Olmo probes saved applied AWQ scales and did not save raw salience vectors. These measurements support a stability explanation for the small transfer penalties. They do not establish which changes caused them.

## Packed vLLM validation

![Measured packed preparation time and full-benchmark test accuracy](docs/figures/fig3_packed_vllm_validation.png)

I exported real quantized checkpoints, then loaded them with vLLM on an L40S. The transfer path reused donor calibration and still transformed and serialized the recipient weights. The prep timer includes target calibration, transformation, and checkpoint serialization. It excludes model downloads, engine startup, inference, and the original donor fit. For an already calibrated donor, preparation fell from **13.79 to 6.79 s** for Tülu FP8, **41.60 to 5.22 s** for Tülu AWQ, and **13.68 to 7.18 s** for Olmo FP8.

The full Tülu run reused those packed checkpoints. It used the same greedy prompt protocol across conditions, with all **1,319 GSM8K** and **541 strict IFEval** prompts. Prep in this table is work performed in the full-benchmark run. Paired bootstrap intervals resample prompt IDs and are conditional on the saved calibration fit.

| Tülu condition | Packed CUDA kernel | Prep this run | GSM8K / strict IFEval accuracy | Transfer − native, 95% CI (percentage points) | BF16 agreement, GSM8K / IFEval |
| --- | :---: | ---: | --- | --- | --- |
| BF16 | Reference | 0 s | 77.79% / 75.23% | — | 100% / 100% |
| Static FP8 native | Y | 0 s, cached | 76.88% / 73.57% | — | 82.94% / 91.68% |
| Static FP8 transfer | Y | 0 s, cached | 77.71% / 73.38% | +0.83 [−1.21, +2.88] / −0.18 [−2.96, +2.59] | 83.32% / 88.91% |
| AWQ native | Y | 0 s, cached | 69.67% / 73.94% | — | 73.54% / 86.88% |
| AWQ transfer | Y | 0 s, cached | 72.02% / 73.38% | +2.35 [+0.08, +4.62] / −0.55 [−3.33, +2.22] | 74.91% / 88.17% |

GSM8K agreement compares parsed numeric answers. Two unparsed answers count as an agreement, which occurred on **82–91 of 1,319 prompts** per packed condition. This convention affects only agreement, and each unparsed answer still scores as incorrect for accuracy. Strict IFEval agreement compares the vector of per-instruction pass/fail outcomes. The JSON also reports agreement intervals and binary correctness agreement. The nominal single-fit GSM8K difference favored transferred AWQ, while both AWQ conditions scored below BF16. The other three transfer-versus-native accuracy intervals include zero. These are estimates with uncertainty, and no downstream equivalence margin was established.

## Method and verification

| Probe | Design |
| --- | --- |
| P1 | Tülu mixed-domain static W8A8 FP8. Compare Base and SFT calibration with fresh RLVR calibration. |
| P2 | Tülu mixed-domain AWQ W3A16 G128, changing bit width while retaining the scaling-only recipe. |
| P3 | Tülu AWQ W4A16 G128. Fit on math and score on chat, then reverse the domains. |
| P4 | Olmo Base → Think with mixed-domain AWQ W4A16 and static FP8, plus cross-domain AWQ W4A16. |

The simulated probes use two fits and a frozen pool of 128 reference prompts per family. The mismatch directions use the relevant domain slice. Native and transfer conditions within a probe use the same calibration texts and scored token IDs. For AWQ I transfer the fitted channel scales and recompute groupwise weight quantization on the recipient. For static FP8 I transfer activation ranges and recompute weight scales from the recipient. The saved FP8 recipe uses no smoothing. Self-transfer and corrupt-state conditions check whether the scorer detects changes when the fitted state is replayed or deliberately perturbed.

The packed runs used vLLM **0.31.0**. Saved verification JSON records the effective quantization method, device memory footprint after engine load, and CUDA kernel names from profiled inference. Static FP8 ran CUTLASS GEMMs with FP8 operands on SM89, and packed AWQ ran Marlin GEMMs. The engine log separately records model-loading memory. Total device usage after load includes the KV cache, so it cannot establish weight format by itself. The launcher requires matching CUDA trace evidence before scoring.

Exact checkpoint revisions come from the saved probe manifests. Each name denotes the released checkpoint used in the study.

| Role | Hugging Face repository | Revision |
| --- | --- | --- |
| Tülu Base mirror | `unsloth/Meta-Llama-3.1-8B` | `e9a141a2091ea561b96483212645a2a05e6f99fc` |
| Tülu SFT | `allenai/Llama-3.1-Tulu-3-8B-SFT` | `f2a0b46b0cfda21003c6141b1ff837b7e165524d` |
| Tülu DPO | `allenai/Llama-3.1-Tulu-3-8B-DPO` | `a7beb67e33ffd01cc87ac3b46cadc1000985b8db` |
| Tülu RLVR | `allenai/Llama-3.1-Tulu-3-8B` | `666943798adbde0b1aff34626007e26986a3c107` |
| Olmo Base | `allenai/Olmo-3-1025-7B` | `a81bae42db3975be1671e27b9c9a56da1a9f980f` |
| Olmo Think | `allenai/Olmo-3-7B-Think` | `d97e442d7cc678210054dbcc9b440894d62c89a4` |

## Limits and controls

- **Corrupt-state sensitivity varies by recipe.** Olmo AWQ corruption moved KL from 0.02624 to 0.03521, close to plain rounding at 0.03230. Olmo static FP8 corruption moved KL from 0.00536 to 0.25766. The AWQ control establishes a smaller detectable change in this setup.
- **Olmo GSM8K depends on answer formatting.** On the 200-prompt split, strict `####` accuracy was 36.5% BF16, 38.0% native FP8, and 41.5% transferred FP8. Accepting boxed numeric answers in a separate sensitivity check gave 82.5%, 86.0%, and 86.0%. The 3,072-token cap was reached by 49, 54, and 49 outputs respectively. The full-benchmark table is Tülu only.
- **Prompt intervals do not cover all sources of variation.** The packed results use a single saved calibration fit per condition. The two simulated families and the saved workloads give a limited view of other models, updates, and calibration distributions. The final packed single-domain queue was interrupted and is excluded from the results table.
- **Absolute savings remain modest at this scale.** The measured savings range from about 6.5 to 36.4 seconds per prepared checkpoint. Larger models or frequent RL rollout refreshes are candidate uses where avoided target calibration could matter more. Those workflows are unmeasured here.

## Reproduce on CPU

From this directory, use the existing project environment for tests and a Python environment with Matplotlib and NumPy already available for rendering. Neither command needs a GPU or model downloads.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q
python -W error scripts/generate_figures.py
```

The plotting script reads the tracked [evidence bundle](results/README.md) and writes three 300-DPI PNGs. A fresh checkout can render the figures without access to the original run directories or raw model responses.

- **Simulated probes:** [Tülu P1 manifest](results/probe-p1-01/manifest.json), [P2 manifest](results/probe-p2-01/manifest.json), [P3 manifest](results/probe-p3-01/manifest.json), [Olmo P4 manifest](results/probe-p4-01/p4b/manifest.json), and [condition means](results/probe_condition_means.json).
- **Drift:** [Mechanistic drift JSON](results/phase4-validation-01/mechanistic_drift/summary.json).
- **Packed validation:** [Prep timings and 200-prompt results](results/phase4-validation-01/validation_summary.json), [full Tülu benchmark results and intervals](results/phase4-final-02/p1/summary.json), [scoring and prep evidence](results/phase4-final-02/p1/scoring_and_prep.json), [example Tülu FP8](results/phase4-final-02/p1/fp8-transfer/verification.json), [Tülu AWQ](results/phase4-final-02/p1/awq-transfer/verification.json) and [Olmo FP8](results/phase4-validation-01/stage-3/a02/transfer/verification.json) verification records.
