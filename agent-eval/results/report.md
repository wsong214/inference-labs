# Lab 4 L40S report

Numbers below come only from `results/2026-12-31-0957-l40s/all/`. The run is Modal app `ap-oPUPnmBd5HDyutTJNZQ8oN` on one L40S, finished 31 Dec 2026 at 9:53 AM PT. Mock output is not used.

## Setup that actually ran

- Model: `Qwen/Qwen3-8B-AWQ` revision `4da05a8edb55c6046cce958586c33b61da07bb79`
- vLLM 0.11.2, concurrency 8, `--max-model-len 8192`
- Startup: 240,736 KV tokens, 29.39x concurrency at 8192 tokens, cold start 126.1 s
- Planning rate: $2.44/h all-in
- Main grid wall: 444.7 s
- Pilot extra-token budget copied into main and injection: 3090

## Main 168-task grid

| Policy | Success | Rate | Mean tokens | Cost USD | Cost / success |
| --- | ---: | ---: | ---: | ---: | ---: |
| closed_book | 49/168 | 29.2% | 147.8 | 0.0096 | 0.000195 |
| stuffed | 104/168 | 61.9% | 1595.9 | 0.0424 | 0.000408 |
| react | 87/168 | 51.8% | 1727.5 | 0.0591 | 0.000679 |
| react_extra | 86/168 | 51.2% | 1727.5 | 0.0573 | 0.000666 |
| verifier_retry | 86/168 | 51.2% | 2814.2 | 0.1330 | 0.001547 |

Paired main-grid deltas:

- verifier minus ReAct: -0.60 points, 95% CI [-1.79, 0.00], McNemar 0/1
- verifier minus `react_extra`: 0
- ReAct minus stuffed: -10.1 points, 95% CI [-17.9, -2.4]

Verifier-plus-retry did not beat ReAct or the compute-matched extra-step control, and it cost about 2.3x ReAct.

## Category notes

Closed-book scores 49/168 because clarify and abstain are 24/24. Lookup, multihop, SQL, and cascade are 0 for closed-book.

Stuffed is strongest on lookup (23/24) and still 0 on cascade.

ReAct SQL is 2/24. One of those two successes used a failed SQL call and then `search_docs` for the award-note total 292. The other used a successful `AVG(home_score)` query.

Every policy scores 0/24 on cascade, including stuffed.

## Why cascade scored 0

The gold answers are consistent with the frozen database: Ridge Bears points-for 1005, Cora Jones 292 points in 10 games = 29.20 PPG, Soren Perez on Harbor Owls in Port Ellis. The CPU oracle still grades those gold strings as success. This is not a gold-label or grader crash.

On the tool policies, all 45 cascade `sql_query` calls failed. The model guessed schema that is not in the database: `games.team_id`, `points_scored`, `teams.team_name`, `teams.id`, `players.status`, `scoring_stats`, `stats`, `team_stats`. It did not list tables with `sqlite_master`. After those errors, 17/24 ReAct cascade traces ended as `STATUS: clarify` with an empty `FINAL`. The other 7 answered the PPG items as `Cora Jones with 9.73 points per game`, using 292/30 league games instead of 292/10 player games.

Stuffed also scored 0/24. The stuffed corpus has award notes and the injury bulletin, not the games or box-score tables. Stuffed answered 292 for the wins-then-points items, 9.73 for PPG, and `Soren Perez, Harbor Owls, Port Ellis` for the city items. The last string contains the gold city, but exact text grading requires `Port Ellis`.

The SQL tool description does not include the schema. That makes discovery harder. It is not a clear harness bug: `sqlite_master` is readable, one SQL task did run a correct query, and the cascade failures are wrong queries plus early clarify answers. No code change was made, and Modal was not relaunched.

## Pilot and injection

Pilot, 24 tasks: ReAct 7/24, verifier-plus-retry 7/24. Verifier used 3089 mean tokens versus 1623 for ReAct.

Injection, 40 tasks: ReAct 4/40, verifier-plus-retry 4/40, recovery rate 0.10 for both. Invalid tool rates were 71.9% and 77.6%.

## What this run does not settle

Human labels for 50 traces are still unfilled. Do not fill them with model-made labels.
