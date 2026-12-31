# Lab 4. Agent evaluation harness

Hiring signal: tool calling, sandboxing, deterministic grading, failure injection, cost per successful task, abstention, and a failure taxonomy.

**Question.** Does verifier-plus-retry beat ReAct by enough to pay for its tokens, once a compute-matched extra-step control is in the table?

This directory is self-contained. Run commands from `agent-eval`.

## Frozen setup

| Item | Value |
| --- | --- |
| Model | `Qwen/Qwen3-8B-AWQ` |
| Revision | `4da05a8edb55c6046cce958586c33b61da07bb79` |
| Engine | vLLM 0.11.2 |
| Tool parser | `--enable-auto-tool-choice --tool-call-parser hermes` |
| Thinking | off (`enable_thinking: false`) |
| Context | `--max-model-len 8192` (raised from 4096 so stuffed prompts and 6-step traces fit) |
| Output cap | 512 new tokens per call (raised from 192) |
| GPU | one L40S, `cpu=4`, `memory=32768` |
| Planning rate | $2.44/h all-in (L40S $1.99 + 4 cores + 32 GiB) |
| Prefix cache | on |
| Planning concurrency | 8, fallback 4 if the boot log `Maximum concurrency` is below 8 |

The 8192 / 512 caps stay only when the boot log shows `Maximum concurrency` of at least 8. Otherwise the runner drops to concurrency 4.

The Python tool does **not** run in-process. Each call starts a fresh restricted interpreter, applies CPU/memory/file limits, uses a private temp directory, and enters a user+network namespace when the kernel allows `unshare --user --net`. If `unshare` is unavailable, the restricted interpreter still runs.

## Suite

168 tasks, 24 per category:

1. Single-document lookup
2. Multi-hop search plus calculation
3. SQL aggregation and comparison
4. Ambiguous request where clarification is correct
5. Unanswerable request where abstention is correct
6. Tool failure or contradictory documents
7. Multi-step cascade

World: fictional Cedar Ridge Athletic League, seed 2026. Gold answers are programmatic.

Policies: `closed_book`, `stuffed`, `react`, `react_extra`, `verifier_retry`.

## CPU tests

```sh
cd agent-eval
python -m pip install -r requirements.txt
PYTHONPATH=. python -m pytest -q
```

CI runs the same suite from `.github/workflows/lab4-tests.yml`.

Rebuild the frozen suite:

```sh
PYTHONPATH=. python -c "from eval.generate_tasks import write_suite; write_suite('data')"
```

## One-command eval

Against a local OpenAI-compatible server:

```sh
PYTHONPATH=. python -m eval.run --policy react --limit 20 --base-url http://127.0.0.1:8000/v1
```

`--mock` runs a CPU stand-in. Mock output is a harness check, not a model result.

## Modal

Requires `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`, or `~/.modal.toml`. The function attaches the Modal secret `huggingface-secret`. `--phase all` measures the pilot, sets `react_extra` to the verifier mean token budget, then runs the main grid. `--phase main` refuses to start without `--extra-token-budget`.

```sh
python -m pip install modal
modal run modal_lab.py --phase smoke
modal run modal_lab.py --phase all
```

The Modal function starts vLLM, runs the selected phase, then terminates the server. It does not publish a URL. Stop leftover apps with `modal app stop agent-eval-lab4` if a run is interrupted.

Dollar caps from the proposal are planning figures. This lab still stops containers when the job ends.

## Human labels

Programmatic grades are the success metric. After real traces exist, sample 50 traces for a person to label:

```sh
PYTHONPATH=. python -m eval.labeling --traces runs/.../traces_react.jsonl --out labeling/sample-50.jsonl
```

See [labeling/PROTOCOL.md](labeling/PROTOCOL.md). Do not fill that file with model-made labels.

## Results

The 31 Dec 2026 L40S run finished. Main-grid successes: stuffed 104/168, ReAct 87/168, `react_extra` 86/168, verifier-plus-retry 86/168. Cascade is 0/24 for every policy. Injection is 4/40 for ReAct and verifier-plus-retry. Details, costs, and the cascade diagnosis are in [results/report.md](results/report.md). Source files are under [results/2026-12-31-0957-l40s/all/](results/2026-12-31-0957-l40s/all/).
