# Lab 2 results

Measured L40S artifacts from 31 Dec 2026 are in `l40s-2026-12-31/`:

- `report.json` — full run report
- `microbench.json` — kernel and baseline timings
- `e2e.json` — 0.5B decode ms/token
- `profiler/` — `torch.profiler` tables, event dumps, and Chrome traces

`modal-l40s.json` is the Modal entrypoint payload for the same run. Cite hot `do_bench` numbers from the write-up. Cold rows include the L2 flush in the timed region.

`results/l40s/` and `results/l40s-rerun/` are older 30 Dec downloads. Do not treat them as the 31 Dec run.
Their lightweight `microbench.json` and `e2e.json` summaries are retained in those directories, along with the older `modal-smoke.json` payload. The nested `l40s/l40s/` and `l40s-rerun/l40s/` summaries are identical downloads; the large older profiler traces remain in the original local worktree and are not included here. The smoke and incomplete rows are not published benchmark results.
