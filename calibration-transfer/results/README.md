# Evidence bundle

These files are the inputs and supporting evidence for the project README and its figures. Run `python -W error scripts/generate_figures.py` from the project directory with Matplotlib and NumPy available.

- `kl_probe_summary.json` contains the plotted transfer and corrupt-state contrasts. The probe manifests identify the checkpoints, workload, and conditions. `probe_condition_means.json` summarizes the original per-prompt KL records needed to verify the text, with a SHA-256 digest of each source.
- `phase4-validation-01/` contains the drift, measured prep, and small packed-validation summaries. `protocol.json` preserves the timing breakdown and Olmo generation cap from the original evaluation records.
- `phase4-final-02/p1/` contains the full-benchmark paired summaries and per-condition kernel-verification records, including trace kernel names and the prompt-token hash. `scoring_and_prep.json` records the counts of jointly unparsed GSM8K answers and the checkpoint reuse timings.

The bundle supports regenerating the figures and checking the reported numbers. Recomputing benchmark confidence intervals from individual predictions or rerunning model inference requires the original experiment artifacts. Raw responses, checkpoints, engine startup logs, and profiler traces are outside this bundle.
