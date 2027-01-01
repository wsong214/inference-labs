from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.agent import run_policy
from eval.client import MockChatClient, ModelTurn, parse_hermes_tool_calls
from eval.config import CATEGORIES, N_PER_CATEGORY, N_TASKS
from eval.generate_tasks import generate_tasks, load_tasks, write_suite
from eval.grade import grade_task, parse_final
from eval.labeling import main as labeling_main
from eval.metrics import mde, paired_delta, planned_mde
from eval.oracle import solve
from eval.run import injection_tasks, pilot_tasks
from eval.sandbox import isolation_capabilities, run_python
from eval.tools import ToolRuntime, eval_arithmetic, execute_sql, retrieve
from eval.world import build_world

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("world")
    return build_world(root, seed=2026)


@pytest.fixture(scope="session")
def suite(world):
    return generate_tasks(world)


def test_world_is_deterministic(tmp_path):
    a = build_world(tmp_path / "a", seed=2026)
    b = build_world(tmp_path / "b", seed=2026)
    assert a.facts["scoring_leader_name"] == b.facts["scoring_leader_name"]
    assert a.facts["n_games"] == 30
    assert len(a.documents) >= 10
    stuffed = a.stuffed_corpus()
    assert "Cedar Ridge Athletic League" in stuffed
    assert len(stuffed.split()) < 4500


def test_suite_shape(suite):
    assert len(suite) == N_TASKS
    counts = {category: 0 for category in CATEGORIES}
    for task in suite:
        counts[task["category"]] += 1
        assert task["prompt"]
        assert task["gold"]["status"]
    assert counts == {category: N_PER_CATEGORY for category in CATEGORIES}


def test_oracle_solves_every_task(world, suite):
    failures = []
    for task in suite:
        output = solve(task, world)
        grade = grade_task(task, output, world)
        if not grade["success"]:
            failures.append((task["id"], grade, output))
    assert failures == []


def test_search_and_sql_and_calculator(world):
    hits = retrieve(world, "commissioner Dana Holt handbook", k=3)
    assert hits
    assert any(hit["doc_id"] == "doc-handbook" for hit in hits)
    sql = execute_sql(world, "SELECT COUNT(*) FROM teams")
    assert sql["ok"] and sql["rows"][0][0] == 6
    blocked = execute_sql(world, "DELETE FROM teams")
    assert not blocked["ok"]
    assert eval_arithmetic("(12 + 3) * 2") == 30.0
    with pytest.raises(ValueError):
        eval_arithmetic("__import__('os').system('true')")


def test_python_tool_allows_safe_code():
    result = run_python("RESULT = math.sqrt(81) + statistics.mean([1, 2, 3])")
    assert result["ok"], result
    assert result["result"] == 11.0


def test_python_tool_blocks_os_and_network_and_escape():
    blocked = [
        "import os\nRESULT = os.listdir('/')",
        "RESULT = __import__('os').getcwd()",
        "RESULT = open('/etc/passwd').read()",
        "RESULT = ().__class__.__bases__[0].__subclasses__()",
        "import socket\nRESULT = 1",
        'RESULT = operator.attrgetter("__class__.__base__")(())',
        'RESULT = operator.methodcaller("__subclasses__")(object)',
        'RESULT = "{0.__class__}".format(())',
        'RESULT = string.Formatter().get_field("0.__class__", ((),), {})',
    ]
    for code in blocked:
        result = run_python(code)
        assert not result.get("ok"), (code, result)


def test_python_tool_times_out():
    result = run_python("while True:\n    pass", timeout=1.5)
    assert not result.get("ok")
    assert "timeout" in str(result.get("error", "")).lower() or "resource" in str(result.get("error", "")).lower()


def test_python_isolation_reports_mode():
    caps = isolation_capabilities()
    assert caps["subprocess"]
    result = run_python("RESULT = 1")
    assert result["ok"]
    assert result["isolated"] is True


def test_grader_clarify_abstain_and_numbers(world, suite):
    clarify = next(task for task in suite if task["category"] == "clarify")
    abstain = next(task for task in suite if task["category"] == "abstain")
    lookup = next(task for task in suite if task["id"] == "lookup-01")
    assert grade_task(clarify, "STATUS: clarify\nFINAL: which metric?\nCITES:", world)["success"]
    assert grade_task(abstain, "STATUS: abstain\nFINAL: unanswerable\nCITES:", world)["success"]
    good = (
        f"STATUS: answer\nFINAL: {lookup['gold']['answer']}\n"
        f"CITES: {lookup['gold']['required_citations'][0]}"
    )
    assert grade_task(lookup, good, world)["success"]
    bad = "STATUS: answer\nFINAL: 1999\nCITES: doc-handbook"
    assert not grade_task(lookup, bad, world)["success"]
    text_task = next(
        task
        for task in suite
        if task["gold"].get("answer_type") == "text"
        and task["gold"]["status"] == "answer"
        and not str(task["gold"]["answer"]).replace(".", "", 1).isdigit()
    )
    gold = str(text_task["gold"]["answer"])
    cites = ",".join(text_task["gold"].get("required_citations") or [])
    exact = f"STATUS: answer\nFINAL: {gold}\nCITES: {cites}"
    padded = f"STATUS: answer\nFINAL: prefix {gold} suffix\nCITES: {cites}"
    assert grade_task(text_task, exact, world)["success"]
    assert not grade_task(text_task, padded, world)["success"]


def test_parse_final_and_hermes():
    parsed = parse_final("STATUS: answer\nFINAL: Dana Holt\nCITES: doc-handbook")
    assert parsed["answer"] == "Dana Holt"
    calls = parse_hermes_tool_calls(
        '<tool_call>{"name": "calculator", "arguments": {"expression": "1+2"}}</tool_call>'
    )
    assert calls[0]["name"] == "calculator"


def test_react_mock_loop(world, suite):
    task = next(item for item in suite if item["id"] == "lookup-01")
    client = MockChatClient(
        turns=[
            ModelTurn(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "search_docs",
                        "arguments": {"query": "founded year handbook"},
                    }
                ],
                input_tokens=10,
                output_tokens=5,
                latency_s=0.0,
            ),
            ModelTurn(
                content="STATUS: answer\nFINAL: 2011\nCITES: doc-handbook",
                tool_calls=[],
                input_tokens=20,
                output_tokens=8,
                latency_s=0.0,
            ),
        ]
    )
    runtime = ToolRuntime(world)
    trace = run_policy("react", task, client, world, runtime)
    grade = grade_task(task, trace["output"], world)
    assert grade["success"]
    assert trace["tool_calls"]


def test_pilot_and_injection_sizes(suite):
    assert len(pilot_tasks(suite)) == 24
    assert len(injection_tasks(suite)) == 40


def test_mde_and_paired_delta():
    assert planned_mde(168, 0.25) == pytest.approx(mde(168, 0.25))
    rows_a = [
        {"task": {"id": f"t{i}"}, "grade": {"success": i < 10}}
        for i in range(20)
    ]
    rows_b = [
        {"task": {"id": f"t{i}"}, "grade": {"success": i < 14}}
        for i in range(20)
    ]
    delta = paired_delta(rows_a, rows_b, draws=200)
    assert delta["delta"] == pytest.approx(0.2)
    assert delta["n"] == 20


def test_labeling_refuses_short_or_missing_traces(tmp_path):
    traces = tmp_path / "traces.jsonl"
    traces.write_text("")
    with pytest.raises(SystemExit):
        labeling_main(["--traces", str(traces), "--out", str(tmp_path / "sample.jsonl")])


def test_committed_suite_matches_generator(tmp_path):
    before = (DATA / "tasks.jsonl").read_bytes()
    sqlite_before = (DATA / "world" / "league.sqlite").read_bytes()
    write_suite(tmp_path, seed=2026)
    generated = load_tasks(tmp_path / "tasks.jsonl")
    committed = load_tasks(DATA / "tasks.jsonl")
    assert generated == committed
    meta = json.loads((DATA / "suite_meta.json").read_text())
    assert meta["n_tasks"] == 168
    assert (DATA / "tasks.jsonl").read_bytes() == before
    assert (DATA / "world" / "league.sqlite").read_bytes() == sqlite_before


def test_sql_timeout_interrupts_long_query(world):
    result = execute_sql(
        world,
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM cnt) SELECT count(*) FROM cnt",
    )
    assert not result["ok"]
    assert "timeout" in str(result.get("error", "")).lower()


def test_verifier_accepts_only_json_boolean():
    from eval.agent import _parse_accept

    assert _parse_accept('{"accept": true, "reason": "ok"}')
    assert not _parse_accept('{"accept": false}')
    assert not _parse_accept("Do not accept this draft")
    assert not _parse_accept("accept")


def test_react_extra_requires_budget():
    from eval.run import extra_budget_from_pilot, main as run_main

    with pytest.raises(SystemExit):
        run_main(
            [
                "--policies",
                "react_extra",
                "--mock",
                "--limit",
                "1",
                "--out",
                "/tmp/lab4-no-budget",
            ]
        )
    budget = extra_budget_from_pilot(
        {
            "policies": {
                "react": {"mean_tokens": 100.0},
                "verifier_retry": {"mean_tokens": 160.2},
            }
        }
    )
    assert budget == 161


def test_injection_python_timeout_is_real(world):
    from eval.tools import Injection

    runtime = ToolRuntime(world, injection=Injection(timeout=True))
    result = runtime.call("python", {"code": "RESULT = 1"})
    assert not result["ok"]
    assert result.get("timeout_kind") == "python_wall" or "timeout" in str(
        result.get("error", "")
    ).lower()
