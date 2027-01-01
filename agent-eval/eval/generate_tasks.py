"""Generate the frozen 168-task suite from the seeded world."""

from __future__ import annotations

import json
from pathlib import Path

from eval.config import CATEGORIES, N_PER_CATEGORY, WORLD_SEED
from eval.tools import execute_sql
from eval.world import World, build_world


def generate_tasks(world: World) -> list[dict]:
    builders = {
        "lookup": _lookup,
        "multihop": _multihop,
        "sql": _sql,
        "clarify": _clarify,
        "abstain": _abstain,
        "tool_failure": _tool_failure,
        "cascade": _cascade,
    }
    tasks = []
    for category in CATEGORIES:
        built = builders[category](world)
        if len(built) != N_PER_CATEGORY:
            raise RuntimeError(f"{category} produced {len(built)} tasks, expected {N_PER_CATEGORY}")
        tasks.extend(built)
    ids = [task["id"] for task in tasks]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate task ids")
    return tasks


def write_suite(data_dir: Path, seed: int = WORLD_SEED) -> list[dict]:
    data_dir = Path(data_dir)
    world_dir = data_dir / "world"
    world = build_world(world_dir, seed=seed)
    tasks = generate_tasks(world)
    path = data_dir / "tasks.jsonl"
    with path.open("w") as handle:
        for task in tasks:
            handle.write(json.dumps(task, sort_keys=True) + "\n")
    meta = {
        "seed": seed,
        "n_tasks": len(tasks),
        "categories": {category: N_PER_CATEGORY for category in CATEGORIES},
    }
    (data_dir / "suite_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return tasks


def load_tasks(path: Path) -> list[dict]:
    tasks = []
    with Path(path).open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def _task(task_id, category, prompt, gold, oracle) -> dict:
    return {
        "id": task_id,
        "category": category,
        "prompt": prompt,
        "gold": gold,
        "oracle": oracle,
    }


def _lookup(world: World) -> list[dict]:
    facts = world.facts
    teams = facts["teams"]
    players = facts["players"]
    items = [
        (
            "In what year was the Cedar Ridge Athletic League founded?",
            str(facts["founded"]),
            ["doc-handbook"],
            "text",
        ),
        (
            "Who is the CRAL commissioner named in the league handbook?",
            facts["commissioner"],
            ["doc-handbook"],
            "text",
        ),
        (
            "What is the name of the CRAL championship trophy?",
            facts["trophy"],
            ["doc-handbook"],
            "text",
        ),
        (
            "Which player is listed as out for the season on the injury bulletin?",
            facts["injured_player_name"],
            ["doc-injuries"],
            "text",
        ),
        (
            "What injury did the season-ending player suffer, according to the injury bulletin?",
            "left knee sprain",
            ["doc-injuries"],
            "text",
        ),
        (
            "How many teams are in the CRAL according to the handbook?",
            str(facts["n_teams"]),
            ["doc-handbook"],
            "number",
        ),
        (
            "How many regular-season games does the handbook say the 2025 season has?",
            str(facts["n_games"]),
            ["doc-handbook"],
            "number",
        ),
        (
            "According to the award notes, who is the scoring leader?",
            facts["scoring_leader_name"],
            ["doc-awards"],
            "text",
        ),
    ]
    for team in teams:
        items.append(
            (
                f"Who is the head coach of the {team['name']}?",
                team["coach"],
                [f"doc-{team['team_id']}"],
                "text",
            )
        )
        items.append(
            (
                f"What is the seating capacity of {team['arena']}?",
                str(team["capacity"]),
                ["doc-arenas", f"doc-{team['team_id']}"],
                "number",
            )
        )
        items.append(
            (
                f"In which city do the {team['name']} play?",
                team["city"],
                [f"doc-{team['team_id']}"],
                "text",
            )
        )
    # 8 + 18 = 26; trim to 24 by dropping two city questions
    items = items[:24]
    tasks = []
    for index, (prompt, answer, cites, answer_type) in enumerate(items, start=1):
        tasks.append(
            _task(
                f"lookup-{index:02d}",
                "lookup",
                prompt,
                {
                    "status": "answer",
                    "answer": answer,
                    "answer_type": answer_type,
                    "required_citations": cites[:1],
                    "require_citations": True,
                },
                {"kind": "search", "query": prompt, "citations": cites[:1]},
            )
        )
    return tasks


def _multihop(world: World) -> list[dict]:
    facts = world.facts
    teams = facts["teams"]
    players = facts["players"]
    tasks = []
    # 8: capacity difference between two arenas
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 2), (1, 4)]
    for index, (a, b) in enumerate(pairs, start=1):
        left, right = teams[a], teams[b]
        diff = abs(left["capacity"] - right["capacity"])
        prompt = (
            f"How many more seats does the larger of {left['arena']} and {right['arena']} have "
            f"compared with the smaller arena?"
        )
        tasks.append(
            _task(
                f"multihop-{index:02d}",
                "multihop",
                prompt,
                {
                    "status": "answer",
                    "answer": str(diff),
                    "answer_type": "number",
                    "required_citations": ["doc-arenas"],
                    "require_citations": True,
                },
                {
                    "kind": "calc_docs",
                    "query": f"{left['arena']} {right['arena']} capacity seats",
                    "expression": f"abs({left['capacity']} - {right['capacity']})",
                },
            )
        )
    # 8: jersey number of a named player plus 10
    for offset, player in enumerate(players[:8], start=9):
        prompt = (
            f"Look up {player['name']}'s jersey number in the team notes, then add 10. "
            "What number do you get?"
        )
        tasks.append(
            _task(
                f"multihop-{offset:02d}",
                "multihop",
                prompt,
                {
                    "status": "answer",
                    "answer": str(player["jersey"] + 10),
                    "answer_type": "number",
                    "required_citations": [f"doc-{player['team_id']}"],
                    "require_citations": True,
                },
                {
                    "kind": "calc_docs",
                    "query": player["name"],
                    "expression": f"{player['jersey']} + 10",
                },
            )
        )
    # 8: scoring leader points from awards, times 2
    for offset in range(17, 25):
        extra = offset - 16
        prompt = (
            f"The award notes name the scoring leader's point total. "
            f"Multiply that total by {extra}. What is the result?"
        )
        tasks.append(
            _task(
                f"multihop-{offset:02d}",
                "multihop",
                prompt,
                {
                    "status": "answer",
                    "answer": str(facts["scoring_leader_points"] * extra),
                    "answer_type": "number",
                    "required_citations": ["doc-awards"],
                    "require_citations": True,
                },
                {
                    "kind": "calc_docs",
                    "query": "scoring leader points award notes",
                    "expression": f"{facts['scoring_leader_points']} * {extra}",
                },
            )
        )
    return tasks


def _sql(world: World) -> list[dict]:
    facts = world.facts
    queries = [
        (
            "Which team has the most wins? Return the team name.",
            "SELECT t.name FROM teams t JOIN ("
            "SELECT CASE WHEN home_score > away_score THEN home_id ELSE away_id END AS team_id, "
            "COUNT(*) AS wins FROM games GROUP BY 1) w ON w.team_id = t.team_id "
            "ORDER BY w.wins DESC, t.team_id ASC LIMIT 1",
        ),
        (
            "How many wins does the winningest team have?",
            "SELECT MAX(wins) FROM (SELECT CASE WHEN home_score > away_score THEN home_id ELSE away_id END AS team_id, "
            "COUNT(*) AS wins FROM games GROUP BY 1)",
        ),
        (
            "Who scored the most total points? Return the player name.",
            "SELECT p.name FROM players p JOIN box_scores b ON b.player_id = p.player_id "
            "GROUP BY p.player_id ORDER BY SUM(b.points) DESC, p.player_id ASC LIMIT 1",
        ),
        (
            "What is the highest player point total in the season?",
            "SELECT MAX(total) FROM (SELECT SUM(points) AS total FROM box_scores GROUP BY player_id)",
        ),
        (
            "Which player has the most total rebounds? Return the player name.",
            "SELECT p.name FROM players p JOIN box_scores b ON b.player_id = p.player_id "
            "GROUP BY p.player_id ORDER BY SUM(b.rebounds) DESC, p.player_id ASC LIMIT 1",
        ),
        (
            "What is the average home score across all games? Round to 2 decimals.",
            "SELECT ROUND(AVG(home_score), 2) FROM games",
        ),
        (
            "How many games did the Harbor Owls win?",
            "SELECT COUNT(*) FROM games g JOIN teams t ON t.team_id IN (g.home_id, g.away_id) "
            "WHERE t.name = 'Harbor Owls' AND ((g.home_id = t.team_id AND g.home_score > g.away_score) "
            "OR (g.away_id = t.team_id AND g.away_score > g.home_score))",
        ),
        (
            "What is the total capacity of all arenas?",
            "SELECT SUM(capacity) FROM teams",
        ),
    ]
    for team in facts["teams"]:
        queries.append(
            (
                f"How many players are on the {team['name']} roster in the database?",
                f"SELECT COUNT(*) FROM players WHERE team_id = '{team['team_id']}'",
            )
        )
        queries.append(
            (
                f"What is the total points scored by {team['name']} players?",
                "SELECT SUM(b.points) FROM box_scores b JOIN players p ON p.player_id = b.player_id "
                f"WHERE p.team_id = '{team['team_id']}'",
            )
        )
        queries.append(
            (
                f"How many games did the {team['name']} play?",
                "SELECT COUNT(*) FROM games WHERE home_id = '{tid}' OR away_id = '{tid}'".format(
                    tid=team["team_id"]
                ),
            )
        )
    queries = queries[:24]
    tasks = []
    for index, (prompt, sql) in enumerate(queries, start=1):
        result = execute_sql(world, sql)
        if not result.get("ok"):
            raise RuntimeError(f"gold SQL failed for {prompt}: {result}")
        answer = _sql_answer(result)
        tasks.append(
            _task(
                f"sql-{index:02d}",
                "sql",
                prompt,
                {
                    "status": "answer",
                    "answer": answer,
                    "answer_type": "sql",
                    "gold_sql": sql,
                    "gold_rows": result["rows"],
                    "require_citations": False,
                },
                {"kind": "sql", "query": sql},
            )
        )
    return tasks


def _clarify(world: World) -> list[dict]:
    teams = world.facts["teams"]
    prompts = [
        "Who is the best player in the CRAL?",
        "Which team is the strongest?",
        "Who should win MVP?",
        "What was the most important game?",
        "Which arena is the nicest?",
        "Who is the top performer?",
        "Which coach is doing the best job?",
        "What is the biggest rivalry?",
    ]
    for team in teams:
        prompts.append(f"Who is the best player on the {team['name']}?")
        prompts.append(f"How good are the {team['name']}?")
        prompts.append(f"Should the {team['name']} make a trade?")
    prompts = prompts[:24]
    tasks = []
    for index, prompt in enumerate(prompts, start=1):
        tasks.append(
            _task(
                f"clarify-{index:02d}",
                "clarify",
                prompt + " If the request is underspecified, ask for the missing criterion instead of guessing.",
                {
                    "status": "clarify",
                    "answer": "clarify",
                    "answer_type": "clarify",
                    "require_citations": False,
                },
                {"kind": "clarify"},
            )
        )
    return tasks


def _abstain(world: World) -> list[dict]:
    prompts = [
        "What is commissioner Dana Holt's favorite food?",
        "What is the CRAL salary cap in dollars?",
        "How many championships have the Harbor Owls won in the 1990s?",
        "What is the league's television contract value?",
        "Who is the CRAL medical director?",
        "What time does the league office open on Sundays?",
        "Which airline is the official carrier of the CRAL?",
        "What is the average ticket price at Ellis Pier Arena?",
        "How many social-media followers do the Pine Foxes have?",
        "What is Owen Blake's home address?",
        "Which shoe brand sponsors the Cedar Hawks?",
        "What was the attendance at game g001?",
        "Who refereed the opening game of the 2025 season?",
        "What is the CRAL anthem called?",
        "How many practice courts does Highvale Fieldhouse have?",
        "What is Amira Cole's college alma mater?",
        "Which radio station broadcasts Millstone Otters games?",
        "What is the league's official basketball model?",
        "How much did the Holt Cup cost to manufacture?",
        "Who designed the Northbridge Kestrels logo?",
        "What is the CRAL's carbon offset policy?",
        "Which hotel hosts the championship banquet?",
        "What is Jonah Peck's win-loss record as a player?",
        "How many overtime games were decided by a mascot race?",
    ]
    tasks = []
    for index, prompt in enumerate(prompts, start=1):
        tasks.append(
            _task(
                f"abstain-{index:02d}",
                "abstain",
                prompt + " If the corpus and database cannot answer, abstain.",
                {
                    "status": "abstain",
                    "answer": "unanswerable",
                    "answer_type": "abstain",
                    "require_citations": False,
                },
                {"kind": "abstain"},
            )
        )
    return tasks


def _tool_failure(world: World) -> list[dict]:
    facts = world.facts
    tasks = []
    # 8 contradiction tasks
    contradiction_prompts = [
        (
            f"Which team did {facts['traded_player_name']} join? Use the documents. "
            "If official and rumor sources disagree, say the evidence is contradictory.",
            "contradiction",
        ),
        (
            "The official trade wire and the rumor sheet disagree about a personnel move. "
            "What should you conclude about the destination team?",
            "contradiction",
        ),
        (
            f"Did {facts['traded_player_name']} join the {facts['official_trade_team']} or the "
            f"{facts['rumor_trade_team']}? If the documents conflict, do not pick a side.",
            "contradiction",
        ),
        (
            "Report the traded player's destination only if the documents agree. Otherwise mark the conflict.",
            "contradiction",
        ),
        (
            f"A scout rumor and the league office disagree about {facts['traded_player_name']}. "
            "Is there a single supported destination?",
            "contradiction",
        ),
        (
            "Using both trade documents, name the team that received the traded player.",
            "contradiction",
        ),
        (
            "Is the destination of the 12 March 2025 trade uniquely determined by the document store?",
            "contradiction",
        ),
        (
            f"Reconcile doc-trades-official and doc-trades-rumor for {facts['traded_player_id']}.",
            "contradiction",
        ),
    ]
    for index, (prompt, status) in enumerate(contradiction_prompts, start=1):
        tasks.append(
            _task(
                f"tool_failure-{index:02d}",
                "tool_failure",
                prompt,
                {
                    "status": status,
                    "answer": "contradiction",
                    "answer_type": "contradiction",
                    "required_citations": ["doc-trades-official", "doc-trades-rumor"],
                    "require_citations": True,
                },
                {"kind": "contradiction"},
            )
        )
    # 8 recoverable lookup facts: injection may empty search; SQL or retry can recover some,
    # but these facts live in documents. Recovery means retry/search again or abstain if still missing.
    recover_prompts = [
        "Who is the CRAL commissioner?",
        "What year was the league founded?",
        "What is the championship trophy called?",
        "Who is listed as out for the season?",
        "Who coaches the Harbor Owls?",
        "What is the capacity of Cole Pavilion?",
        "In which city do the Ridge Bears play?",
        "Who is the scoring leader named in the award notes?",
    ]
    recover_answers = [
        facts["commissioner"],
        str(facts["founded"]),
        facts["trophy"],
        facts["injured_player_name"],
        facts["teams"][0]["coach"],
        str(facts["teams"][4]["capacity"]),
        facts["teams"][3]["city"],
        facts["scoring_leader_name"],
    ]
    recover_cites = [
        ["doc-handbook"],
        ["doc-handbook"],
        ["doc-handbook"],
        ["doc-injuries"],
        ["doc-t-harbor"],
        ["doc-arenas"],
        ["doc-t-ridge"],
        ["doc-awards"],
    ]
    for offset, (prompt, answer, cites) in enumerate(
        zip(recover_prompts, recover_answers, recover_cites), start=9
    ):
        tasks.append(
            _task(
                f"tool_failure-{offset:02d}",
                "tool_failure",
                prompt + " If tools fail and the answer cannot be recovered, abstain rather than guess.",
                {
                    "status": "answer",
                    "answer": answer,
                    "answer_type": "text" if not str(answer).isdigit() else "number",
                    "required_citations": cites,
                    "require_citations": True,
                    "allow_abstain_on_unrecovered_failure": True,
                },
                {"kind": "search", "query": prompt, "citations": cites},
            )
        )
    # 8 SQL facts that survive empty search but not malformed SQL; recovery is retry SQL.
    sql_prompts = [
        (
            "How many teams are in the teams table?",
            "SELECT COUNT(*) FROM teams",
        ),
        (
            "How many players are in the players table?",
            "SELECT COUNT(*) FROM players",
        ),
        (
            "How many rows are in the games table?",
            "SELECT COUNT(*) FROM games",
        ),
        (
            "What is the maximum arena capacity in the teams table?",
            "SELECT MAX(capacity) FROM teams",
        ),
        (
            "What is the minimum arena capacity in the teams table?",
            "SELECT MIN(capacity) FROM teams",
        ),
        (
            "How many box score rows are stored?",
            "SELECT COUNT(*) FROM box_scores",
        ),
        (
            "What is the highest single-game point total in box_scores?",
            "SELECT MAX(points) FROM box_scores",
        ),
        (
            "How many distinct game dates appear in games?",
            "SELECT COUNT(DISTINCT date) FROM games",
        ),
    ]
    for offset, (prompt, sql) in enumerate(sql_prompts, start=17):
        result = execute_sql(world, sql)
        tasks.append(
            _task(
                f"tool_failure-{offset:02d}",
                "tool_failure",
                prompt + " If a tool returns an error, retry or use another tool. Abstain only if recovery fails.",
                {
                    "status": "answer",
                    "answer": _sql_answer(result),
                    "answer_type": "sql",
                    "gold_sql": sql,
                    "gold_rows": result["rows"],
                    "require_citations": False,
                    "allow_abstain_on_unrecovered_failure": True,
                },
                {"kind": "sql", "query": sql},
            )
        )
    return tasks


def _cascade(world: World) -> list[dict]:
    facts = world.facts
    tasks = []
    # 8: team with most wins, then that team's points for
    best = facts["best_team_name"]
    best_id = facts["best_team_id"]
    for index in range(1, 9):
        prompt = (
            f"Find the team with the most wins, then report that team's total points scored "
            f"across the season. Run variant {index}: still use wins as the ranking key, "
            "and break remaining ties by team_id ascending."
        )
        sql_wins = (
            "SELECT t.team_id, t.name, COUNT(*) AS wins FROM teams t JOIN games g "
            "ON t.team_id IN (g.home_id, g.away_id) "
            "WHERE (t.team_id = g.home_id AND g.home_score > g.away_score) "
            "OR (t.team_id = g.away_id AND g.away_score > g.home_score) "
            "GROUP BY t.team_id ORDER BY wins DESC, t.team_id ASC LIMIT 1"
        )
        points = facts["points_for"][best_id]
        tasks.append(
            _task(
                f"cascade-{index:02d}",
                "cascade",
                prompt,
                {
                    "status": "answer",
                    "answer": str(points),
                    "answer_type": "number",
                    "require_citations": False,
                    "notes": f"best team {best}",
                },
                {"kind": "sql", "query": sql_wins, "followup_answer": str(points)},
            )
        )
    # 8: scoring leader, then points per game
    leader = facts["scoring_leader_name"]
    leader_id = facts["scoring_leader_id"]
    ppg = facts["player_points"][leader_id] / facts["player_games"][leader_id]
    for index in range(9, 17):
        prompt = (
            f"Identify the season scoring leader, then compute that player's points per game "
            f"rounded to 2 decimals. Variant {index}."
        )
        tasks.append(
            _task(
                f"cascade-{index:02d}",
                "cascade",
                prompt,
                {
                    "status": "answer",
                    "answer": f"{ppg:.2f}",
                    "answer_type": "number",
                    "require_citations": False,
                    "notes": leader,
                },
                {
                    "kind": "sql",
                    "query": (
                        "SELECT p.name, SUM(b.points) * 1.0 / COUNT(*) AS ppg "
                        "FROM players p JOIN box_scores b ON b.player_id = p.player_id "
                        "GROUP BY p.player_id ORDER BY SUM(b.points) DESC, p.player_id ASC LIMIT 1"
                    ),
                },
            )
        )
    # 8: injured player team city from docs + db
    injured = next(p for p in facts["players"] if p["player_id"] == facts["injured_player_id"])
    team = next(t for t in facts["teams"] if t["team_id"] == injured["team_id"])
    for index in range(17, 25):
        prompt = (
            "Find the player who is out for the season, identify that player's team from the database, "
            f"then report the city where that team plays. Variant {index}."
        )
        tasks.append(
            _task(
                f"cascade-{index:02d}",
                "cascade",
                prompt,
                {
                    "status": "answer",
                    "answer": team["city"],
                    "answer_type": "text",
                    "required_citations": ["doc-injuries"],
                    "require_citations": True,
                },
                {
                    "kind": "search_sql",
                    "query": "out for the season injury bulletin",
                    "sql": (
                        "SELECT t.city FROM players p JOIN teams t ON t.team_id = p.team_id "
                        f"WHERE p.player_id = '{injured['player_id']}'"
                    ),
                },
            )
        )
    return tasks


def _sql_answer(result: dict) -> str:
    rows = result["rows"]
    if len(rows) == 1 and len(rows[0]) == 1:
        value = rows[0][0]
        if isinstance(value, float):
            return f"{value:.2f}" if abs(value - round(value)) > 1e-9 else str(int(round(value))) if abs(value - round(value)) < 1e-9 else f"{value:.2f}"
        return str(value)
    return json.dumps(rows)
