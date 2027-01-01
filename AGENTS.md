# inference-labs

A public collection of small, reproducible LLM inference experiments. Each project answers one question with measured results and a short write-up. [README.md](README.md) indexes the projects.

## Working in a project

- Each top-level directory is an independent project. Run commands from inside it and give it its own `.venv` on Python 3.12, which CI uses. Projects pin different versions and reuse module names such as `benchmark` and `workload`.
- Before changing a project, read its `README.md` for the setup, metric definitions, and launch commands.
- Keep changes inside one project. If a change touches code another project imports or launches, keep the old default behavior and run both test suites.
- Follow the project's existing layout, style, and test runner. There is no shared root package, formatter, or linter.
- Some dependency versions are copied into the Modal launcher, the Colab notebook, or `.github/workflows/cpu-tests.yml`. Update every copy together. When adding a source file that GPU code imports, add it to any explicit file list in the launcher or notebook.

## Model selection and delegating to subagents

### Default models and reasoning effort

- **Default new threads to cheaper models** (`gemini-helium`) for routine implementation, searches, file reads, and test runs.
- Reserve top-tier models (`gpt-6.2-sol`, `gpt-6.3-astra`, `grok-4.7`) only for planning, tricky debugging, experiment design, paid GPU decisions, and final review.
- **Keep orchestrator reasoning effort modest** (`low` or `medium`) for coordination turns instead of `high`, `xhigh`, or `max`.

### Strict orchestrator rules (top-tier models)

When running a top-tier model as orchestrator in T3 Code:

- **Do not** read large files, run broad searches, or iterate on edits/tests directly.
- **Delegate** reading large files, broad searches, routine edits, and test loops to `antigravity*` (`gemini-helium`) via `delegate_task` with `thought_level: "low"` (research/summaries) or `"medium"` (edits/tests).
- Ask delegated children to return **short summaries + changed file paths** (and test pass/fail status), never full file dumps or raw logs.
- Reserve the orchestrator strictly for **scoping, architecture decisions, paid GPU runs, experiment design, publishing results, and final review**.
- Tell each subagent which project directory to work in, which test command to run, and which `AGENTS.md` rules apply.

If you are a subagent, do the work yourself and do not delegate further.

### `providerInstanceId` accounts to spread load across

If `~/.t3/helium/policy.md` exists, read it once per thread. Prefer `~/.t3/helium/helium pick --effort <low|medium>` to choose an available account automatically, or rotate manually across the enrolled accounts below so no single account's quota is exhausted first:

- `antigravity_2`
- `antigravity_3`
- `antigravity_4`
- `antigravity_antigravity_vw4`
- `antigravity_antigravity_vw5`

Do not use bare `antigravity` (not enrolled in `~/.t3/helium/config.json`). If a picked account is parked or hits quota/auth limits, report it via `helium fail` (or skip it) and fall back to another healthy account in the list.

## Tests

Run the affected project's CPU tests before handing back. Keep these tests offline, with no GPU or model download.

| Project | `python -m pip install -r` | Test |
| --- | --- | --- |
| `kv-cache` | `requirements.txt` | `python -m unittest discover -s tests -v` |
| `llm-serving` | `requirements-test.txt` | `python -m pytest -q` |
| `quantization` | `requirements.txt pytest` | `python -m pytest -q lab/tests` |
| `speculative-decoding` | `requirements.txt` | `python -m unittest tests.test_offline` |

For other projects, use the command in the project's README. Keep GPU-only imports lazy so the CPU suite still loads, and skip GPU tests without CUDA. Mock launchers in tests so a machine with Modal credentials cannot start a paid job.

## Paid GPU runs

Cloud GPU credit is limited.

1. Launch a paid run only when the task asks for one. Otherwise stop after the CPU tests and report the exact launch command and an estimated cost.
2. Run the smoke or pilot configuration first. Project the full cost from its measured time, and stop to ask if the projection exceeds the stated budget.
3. Use a fresh run ID or output path. Reuse one only to resume the same code and settings.
4. After a failure or interruption, recover partial results and confirm with `modal app list` that nothing is still running. Stop leftovers with `modal app stop <app> --yes`.

For new launchers, use ephemeral `modal run` with a timeout sized to the job. Checkpoint long runs to a Modal volume under a run ID, and refuse to resume when the source or settings changed. Keep model servers on loopback. For Hugging Face auth, attach the existing Modal secret `huggingface-secret` and expose it as `HF_TOKEN`.

## Experiment design

- Fix the primary metric, baseline, and any decision threshold before looking at results.
- Compare conditions on the same frozen inputs and seeds. Analyze paired differences per prompt or request, and give sample counts and uncertainty. Call a wide interval inconclusive.
- Pin model and dataset revisions to commit hashes and pin engine versions.
- Record what actually ran: GPU, dtype, backend or kernel, and effective server settings. If a method falls back to another, label the row with the method used or mark it `not_measured`.
- Time after warmup with device synchronization, vary condition order across repeats, and keep setup cost separate. Base speedup claims on measured end-to-end time. Report proxies such as acceptance rate and compression ratio as separate metrics, and label simulated or unpacked quantization as such.
- Check correctness before timing. Report mismatches, failures, and excluded trials.

## Results

- Every reported result must trace to a real run saved in the repo or a release asset. Until then, say it is not measured. Keep mock, smoke, and estimated values out of result tables.
- Send new runs to `runs/<run-id>/`, which is gitignored. Some older entrypoints default to overwriting committed results, so check the output path first.
- Save raw per-trial rows, the summary, and run metadata (model revision, hardware, versions, seeds, settings) together. Generate summaries and figures from the raw rows.
- Treat committed results as a record. Publish a new run in its own directory, or archive the old one before replacing it. Leave recorded source hashes and metadata as they were.
- When publishing a run, update every place that cites it: the project README, the write-up, and any status file under `results/`.
- Write CSVs with LF line endings (`lineterminator="\n"`). A few older CSVs were committed with CRLF and can show as modified in a fresh checkout. Leave those out of unrelated commits.
- Before publishing traces, remove GPU UUIDs, local paths, startup logs, and credentials. Releases are tagged `<project>/vX.Y.Z` and hold large raw traces.

## Write-ups

Match the existing voice: first person, plain, and specific. Lead with the question and the measured answer, report negative results directly, and end with limits. Scope claims to the model, workload, hardware, and implementation tested. Cite only papers and numbers you have checked.

## Adding a project

Create a top-level directory with a short descriptive kebab-case name. Include a `README.md` that opens by saying to run commands from that directory, its own requirements, CPU tests, a smoke mode, and a `results/README.md` stating what has been measured. Split `requirements-test.txt` from `requirements-gpu.txt` when GPU dependencies cannot install on CPU. Add the project and its test command to the root README and a job to `.github/workflows/cpu-tests.yml`.

## Project notes

### `kv-cache`

- `kv_cache.py` depends on the Transformers 4.51 cache API. Keep that pin.
- The published T4 results record hashes of the five files in `SOURCE_FILES` in `modal_lab.py`. Edit those files only for a real change, and use a new `--run-id` afterward.
- After editing source files, refresh `kv-cache-lab.zip`, the Colab fallback bundle. It holds the project's tracked files under a `kv-cache/` prefix. Stage the changes, then from the repo root run `git archive --format=zip -o kv-cache/kv-cache-lab.zip $(git write-tree) kv-cache ':!kv-cache/kv-cache-lab.zip'`.

### `llm-serving`

- `LLM Serving Lab Colab.ipynb` is generated and embeds the sources. Edit `build_colab.py` or the sources, then run `python build_colab.py`.
- Raw traces live in release assets. The README has the commands to regenerate the published analysis on CPU.
- vLLM needs x86-64 Linux and CUDA. The Modal image needs `nvcc` because FlashInfer compiles kernels at startup.

### `quantization`

- `scripts/run_lab.py` and `scripts/plot_pareto.py` write to `results/` by default. Pass `--out` (and `--csv` for the plot).
- `modal_quantization_lab.py` always resumes from the root of the `quantization-lab-results` volume and keeps rows already measured for that model. After changing the experiment, point it at a fresh output directory on the volume. It downloads to the gitignored `results/modal-t4/` and exits 0 after a remote failure if any checkpoint exists.
- `experiments/` holds archived runs. Keep them unchanged.
- RTN rows unpack weights before the matmul, so their speed is not comparable to packed kernels.

### `speculative-decoding`

- `modal_lab.py` runs the full sweep with no smoke mode or checkpointing and overwrites `results/` and `figures/`. `scripts/check_correctness.py` also overwrites its CSV. Archive the current run first. For local sweeps, `scripts/run_experiment.py --csv runs/<run-id>/raw_runs.csv` keeps output separate.
- `scripts/fill_writeup_from_csv.py` replaces the whole write-up with an older template that lacks total time, the conclusion, and the limits. Edit `writeup/lab_writeup.md` directly.
- `raw_runs_run1.csv` and `recomputed_summary.csv` belong to the first run. Report total time alongside decode rate.
- Keep every timed call greedy with repetition penalty 1.0, because Qwen's generation config enables sampling.

## Pull requests

In the PR description, list the CPU tests run, state whether a GPU run happened and its approximate cost, and note any departure from the plan.
