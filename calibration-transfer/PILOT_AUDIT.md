# Calibration-transfer pilot audit

The saved `pilot-01` results reproduce the aggregate finding that SFT calibration met the implemented reuse tolerance for simulated AWQ on Tülu 3 8B RLVR. Added teacher-forced forward KL was −0.000128 nats/token (95% interval [−0.002324, +0.002069], tolerance +0.006778). A +0.001 absolute tolerance remains inconclusive. The run departed from the [original protocol](../notes/checkpoint-calibration-project-plan.md), so its aggregate verdict does not resolve the protocol's confirmation gate.

## What ran

| Item | Original plan | Saved pilot |
| --- | --- | --- |
| Checkpoint pairs | SFT → RLVR primary, Base → SFT stress control, DPO → RLVR reserved | All three sources went to RLVR. Base used the pinned Unsloth mirror named as a fallback. Base → SFT is unmeasured, and DPO → RLVR is exploratory. |
| Quantizers | Simulated AWQ W4A16 G128 with `o_proj` scaling, plus SmoothQuant-style static FP8 | AWQ disabled `o_proj` scaling. Secondary recipes were SmoothQuant INT8 and unsmoothed static FP8 with per-tensor weight scaling. |
| Calibration | Four fits on primary AWQ, two elsewhere. Packed 512-token streams with 16,384 tokens per domain and fit. GSM8K and UltraChat. | Four fits throughout. Individually truncated examples from GSM8K and No Robots, with an 8,192-token minimum per domain and fit (8,197–8,337 tokens in the saved inputs). |
| Evaluation | 128 reference examples split equally between ranking and confirmation. Frozen target generations from 24 math, 24 chat and 16 IFEval prompts. | 64 GSM8K and 64 No Robots reference examples with no designated ranking/confirmation split. Frozen RLVR generations from 32 math and 32 chat prompts. No IFEval. The original plan flagged No Robots as a Tülu SFT mixture source, so a dataset test split alone does not establish model-training independence. |
| Reuse decision | Separate off-policy and on-policy gates, fit-specific tolerances, unanimous verdicts | One estimate with equal domain weights over all four groups and a Student t interval combining fit variation and stratified prompt bootstrap variance. The upper endpoint must fall below the aggregate tolerance. |
| Material-penalty and recovery rules | Lower endpoint above tolerance, calibration-noise checks and localization before recovery | Material if the estimate exceeds tolerance and the lower endpoint exceeds zero. No cross-fit native calibration-noise gate. The runner saved a BF16 batch-size comparison (mean KL 0.000584 on 64 examples) without applying the planned invalidation gate. No pair triggered pilot recovery. Block rankings pooled the other fits instead of using the planned directed fit rotation. |

The existing [write-up](WRITEUP.md) describes the nine comparisons. AWQ cleared the aggregate tolerance for all three sources, and native calibration lowered KL by 24.6% versus plain rounding. Static FP8 also cleared for all three sources. The SmoothQuant INT8 native baseline had KL 1.304, so its transfer verdicts describe incremental distortion on top of an already high baseline. The pilot leaves packed behavior, free-running quality, and end-to-end preparation savings unmeasured.

## Retrospective fit check

As a sensitivity check, I recomputed fit-specific penalties separately for reference continuations and frozen RLVR generations. I used all available paired prompts in each group, equal math and chat weights, and 20,000 paired bootstrap draws stratified by domain with NumPy seed 0. The tolerance in each row is max(0.001, 10% of that row's native KL). All values are in nats/token.

| Fit | Reference penalty [95% interval] | Reference tolerance | Frozen-generation penalty [95% interval] | Frozen-generation tolerance |
| --- | ---: | ---: | ---: | ---: |
| F1 | −0.001844 [−0.003758, −0.000010] | 0.007782 | +0.000034 [−0.001455, +0.001541] | 0.005924 |
| F2 | −0.001836 [−0.003709, −0.000070] | 0.007681 | −0.000105 [−0.001353, +0.001083] | 0.005938 |
| F3 | +0.002114 [+0.000603, +0.003601] | 0.007535 | +0.000746 [−0.000341, +0.001793] | 0.005882 |
| F4 | −0.000205 [−0.002373, +0.002020] | 0.007668 | +0.000075 [−0.001381, +0.001423] | 0.005818 |

All eight upper endpoints clear their corresponding tolerances on the available workload. The planned gate remains unevaluated because the planned UltraChat and IFEval data and confirmation split are absent. A new experiment would be needed to evaluate that protocol, including its exact controls.

## Verification and provenance

- The manifest records 1,717 seconds on an NVIDIA L40S, source hash `4e8651533466ca14` and configuration fingerprint `f98bd1c7789c2220`. The current runner source hash matches. It covers the Python files in `calibx/` only.
- All 65 saved cells report success. All 48 native and transfer cells contain the expected 192 example IDs and domains with matching scored lengths within each native/transfer pair. Saved calibration example IDs are disjoint across fits and from evaluation IDs.
- Running `.venv/bin/python -m calibx.analysis <copy-of-pilot-01>` regenerated `report.md` and `summary.json` byte for byte. The offline suite passed 129 tests. This verifies the saved analysis locally. The Modal account and billing were outside this audit.
- The original run remains in the ignored `runs/pilot-01/` directory. Publishing the pilot still requires a reviewed artifact bundle from which a fresh checkout can reproduce the results.
