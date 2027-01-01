# AWQ calibration across Tülu 3 checkpoints

Can a deployment pipeline reuse AWQ calibration when upgrading to Tülu 3 8B RLVR? In this pilot, **reusing SFT calibration met the implemented aggregate tolerance for added output distortion**. On the same RLVR weights, the estimated transfer penalty was **−0.00013 nats/token**, with a **95% interval of [−0.00232, +0.00207]**. The upper endpoint cleared the pilot tolerance of **+0.00678**. An absolute tolerance of **+0.001** would leave the primary comparison inconclusive.

The verdict uses the implemented aggregate endpoint. The [pilot audit](PILOT_AUDIT.md) records changes from the original protocol and checks sensitivity to analyzing each fit and workload separately.

## What I measured

I quantized the released RLVR checkpoint with its own calibration and with calibration fitted on SFT, DPO, or a Llama 3.1 8B Base mirror. For AWQ W4A16, I reused the source channel scales and recomputed the groupwise quantization parameters from the target weights. The work used simulated quantization. I also tested SmoothQuant INT8 and unsmoothed static FP8.

The experiment used four disjoint calibration fits and 192 paired evaluation examples. These comprised 64 held-out math references, 64 held-out chat references, and 32 frozen RLVR generations each for math and chat. Each condition used the same token histories. The endpoint was teacher-forced forward KL from the BF16 RLVR checkpoint. I averaged over scored tokens within each example and weighted the four domains equally. The interval combines a stratified prompt bootstrap variance estimate with variation across calibration fits.

I measured the added distortion as transferred KL minus native KL. The implemented tolerance was the larger of 0.001 nats/token and 10% of native KL. A comparison cleared the tolerance when the upper endpoint of its 95% interval was below that threshold. The SFT AWQ comparison was primary. The other comparisons are exploratory, with individual intervals.

## Pilot results

| Method | Calibration source | Native KL | Added KL | 95% interval | Reuse tolerance | Decision |
| --- | --- | ---: | ---: | --- | ---: | --- |
| AWQ W4A16 | **SFT** | 0.06778 | −0.00013 | [−0.00232, +0.00207] | 0.00678 | Clears |
| AWQ W4A16 | DPO | 0.06778 | −0.00032 | [−0.00175, +0.00112] | 0.00678 | Clears |
| AWQ W4A16 | Base | 0.06778 | +0.00050 | [−0.00261, +0.00361] | 0.00678 | Clears |
| SmoothQuant INT8 | SFT | 1.30403 | +0.01374 | [−0.05308, +0.08056] | 0.13040 | Clears |
| SmoothQuant INT8 | DPO | 1.30403 | +0.01173 | [−0.02662, +0.05009] | 0.13040 | Clears |
| SmoothQuant INT8 | Base | 1.30403 | +0.05774 | [−0.08299, +0.19848] | 0.13040 | Inconclusive |
| Static FP8 | SFT | 0.01030 | +0.000115 | [−0.000622, +0.000852] | 0.001030 | Clears |
| Static FP8 | DPO | 0.01030 | −0.000101 | [−0.000576, +0.000373] | 0.001030 | Clears |
| Static FP8 | Base | 0.01030 | −0.000122 | [−0.000967, +0.000723] | 0.001030 | Clears |

KL quantities are in nats per scored token. Run `pilot-01` finished all 65 cells without failures. Self-transfer reproduced native KL, and deliberately corrupted calibration increased KL for each method. The recorded runner time was 1,717 seconds on an NVIDIA L40S, equivalent to about $1.16 at the configured compute rate before ancillary charges.

- **AWQ calibration had measurable value.** Native fitting reduced KL from 0.08993 with plain rounding to 0.06778, a 24.6% reduction. The primary transfer retained that benefit within the pilot tolerance. Base also cleared the tolerance despite roughly 23 times the relative weight drift of SFT. That makes Base an informative stress case within this lineage.
- **The activation results depend on the recipe.** Static FP8 cleared the aggregate reuse threshold for every source, and the dynamic FP8 reference had slightly lower observed KL at 0.00961. Static INT8 had 1.30 native KL, versus 0.01498 for the unsmoothed dynamic INT8 reference. Unsmoothed static INT8 stayed at roughly 1.32–1.34, so the large gap persisted with smoothing removed. The INT8 transfer verdicts describe incremental damage on top of that high native distortion.
- **Selective recalibration had no trigger.** No pair met the material-penalty rule. The pilot therefore completed without recovery interventions. The base grid answers the transfer question. It supplies no measured evidence about the quality or cost of selective recalibration.

## What I would do next

1. **Close the pilot around SFT → RLVR AWQ.** Publish the bounded claim with its tolerance, four fits, and 192 paired examples. Keep the Base and DPO results as exploratory comparisons. Package the manifest, configuration, timing and paired rows in a reviewed release asset so the write-up can be reproduced from a fresh checkout.
2. **Run one packed AWQ confirmation if the goal is a deployment claim.** On the same RLVR revision, compare native and SFT-transferred calibration using the same W4A16 format and backend. Keep plain rounding and BF16 as quality references. First verify that the packed artifact reproduces the simulated comparison within a fixed parity tolerance. Then evaluate held-out free-running task accuracy and record the time for calibration, packing, and validation. Fix the task-quality margin before observing outcomes and size the evaluation for that margin. The existing trace gives a scale for the opportunity. Target activation collection and AWQ fitting averaged about 33.5 measured seconds per fit in this harness, before packing and validation. A follow-up needs to measure the actual difference in end-to-end preparation time.
3. **Defer the layer-selection work.** Reopen it only if a new transition or workload produces a meaningful and repeatable transfer penalty. If the goal shifts to generalization across recipients, test a different held-out target. Every pilot transfer here ended at the same RLVR checkpoint.

The result applies to simulated AWQ on the pinned Tülu lineage and the measured workload. It establishes a bound on added teacher-forced distortion at the chosen tolerance. Free-running quality, packed-kernel behavior, and deployment savings remain unmeasured.

## Reproduction

The local artifacts are in `runs/pilot-01/`, which is ignored by Git. The manifest records the model and environment revisions, source hash `4e8651533466ca14`, and configuration fingerprint `f98bd1c7789c2220`. With those artifacts available, regenerate the analysis from this directory without a GPU.

```sh
.venv/bin/python -m calibx.analysis runs/pilot-01
```
