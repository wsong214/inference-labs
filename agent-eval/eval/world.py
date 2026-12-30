"""Seeded fictional sports-analytics world: documents plus a read-only SQLite DB."""

from __future__ import annotations

import json
import random
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from eval.config import WORLD_SEED

TEAM_SPECS = (
    ("t-harbor", "Harbor Owls", "Port Ellis", "Mira Chen", "Ellis Pier Arena", 11200),
    ("t-pine", "Pine Foxes", "Northridge", "Owen Blake", "Cedar Bowl", 9800),
    ("t-cedar", "Cedar Hawks", "Millstone", "Priya Shah", "Millstone Yard", 10450),
    ("t-ridge", "Ridge Bears", "Highvale", "Luis Ortega", "Highvale Fieldhouse", 8700),
    ("t-kestrel", "Northbridge Kestrels", "Northbridge", "Amira Cole", "Cole Pavilion", 12100),
    ("t-otter", "Millstone Otters", "Westmill", "Jonah Peck", "Westmill Dock", 7600),
)

FIRST_NAMES = (
    "Ada", "Ben", "Cora", "Drew", "Elena", "Felix", "Gia", "Hugo",
    "Ivy", "Jules", "Kian", "Lila", "Marco", "Nina", "Omar", "Pia",
    "Quinn", "Rafi", "Soren", "Tess", "Uma", "Vik", "Willa", "Yuri",
)
LAST_NAMES = (
    "Adler", "Boone", "Cho", "Diaz", "Ellis", "Frost", "Grant", "Hale",
    "Ibarra", "Jones", "Kerr", "Lang", "Moss", "Nash", "Ortiz", "Perez",
)
POSITIONS = ("G", "G", "F", "F", "C")


@dataclass
class Document:
    doc_id: str
    title: str
    text: str


@dataclass
class World:
    seed: int
    documents: list[Document]
    db_path: Path
    facts: dict = field(default_factory=dict)

    def document_map(self) -> dict[str, Document]:
        return {doc.doc_id: doc for doc in self.documents}

    def stuffed_corpus(self) -> str:
        parts = []
        for doc in self.documents:
            parts.append(f"[{doc.doc_id}] {doc.title}\n{doc.text}")
        return "\n\n".join(parts)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        return conn


def build_world(root: Path, seed: int = WORLD_SEED) -> World:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    db_path = root / "league.sqlite"
    if db_path.exists():
        db_path.unlink()

    teams = []
    players = []
    used_names: set[str] = set()
    player_id = 1
    for team_id, name, city, coach, arena, capacity in TEAM_SPECS:
        teams.append(
            {
                "team_id": team_id,
                "name": name,
                "city": city,
                "coach": coach,
                "arena": arena,
                "capacity": capacity,
            }
        )
        for slot in range(8):
            while True:
                full = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
                if full not in used_names:
                    used_names.add(full)
                    break
            players.append(
                {
                    "player_id": f"p{player_id:03d}",
                    "name": full,
                    "team_id": team_id,
                    "position": POSITIONS[slot % len(POSITIONS)],
                    "jersey": 3 + slot * 2 + (player_id % 3),
                }
            )
            player_id += 1

    games = []
    box = []
    game_n = 1
    for i, home in enumerate(teams):
        for away in teams[i + 1 :]:
            for swap in (False, True):
                home_team, away_team = (away, home) if swap else (home, away)
                home_score = rng.randint(78, 118)
                away_score = rng.randint(78, 118)
                if home_score == away_score:
                    home_score += 1
                game_id = f"g{game_n:03d}"
                date = f"2025-{1 + (game_n % 3):02d}-{1 + (game_n % 27):02d}"
                games.append(
                    {
                        "game_id": game_id,
                        "date": date,
                        "home_id": home_team["team_id"],
                        "away_id": away_team["team_id"],
                        "home_score": home_score,
                        "away_score": away_score,
                    }
                )
                for team, scored in ((home_team, home_score), (away_team, away_score)):
                    roster = [p for p in players if p["team_id"] == team["team_id"]]
                    remaining = scored
                    for idx, player in enumerate(roster):
                        if idx == len(roster) - 1:
                            pts = remaining
                        else:
                            pts = rng.randint(0, max(1, remaining // 2))
                            remaining -= pts
                        box.append(
                            {
                                "game_id": game_id,
                                "player_id": player["player_id"],
                                "points": pts,
                                "rebounds": rng.randint(0, 12),
                                "assists": rng.randint(0, 10),
                                "minutes": rng.randint(12, 36),
                            }
                        )
                game_n += 1

    _write_db(db_path, teams, players, games, box)
    facts = _facts(teams, players, games, box)
    documents = _documents(teams, players, facts)
    snapshot = {
        "seed": seed,
        "facts": facts,
        "documents": [doc.__dict__ for doc in documents],
    }
    (root / "world.json").write_text(json.dumps(snapshot, indent=2) + "\n")
    return World(seed=seed, documents=documents, db_path=db_path, facts=facts)


def load_world(root: Path) -> World:
    root = Path(root)
    snapshot = json.loads((root / "world.json").read_text())
    documents = [Document(**row) for row in snapshot["documents"]]
    return World(
        seed=snapshot["seed"],
        documents=documents,
        db_path=root / "league.sqlite",
        facts=snapshot["facts"],
    )


def _write_db(path: Path, teams, players, games, box) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE teams (
            team_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            city TEXT NOT NULL,
            coach TEXT NOT NULL,
            arena TEXT NOT NULL,
            capacity INTEGER NOT NULL
        );
        CREATE TABLE players (
            player_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            team_id TEXT NOT NULL,
            position TEXT NOT NULL,
            jersey INTEGER NOT NULL
        );
        CREATE TABLE games (
            game_id TEXT PRIMARY KEY,
            date TEXT NOT NULL,
            home_id TEXT NOT NULL,
            away_id TEXT NOT NULL,
            home_score INTEGER NOT NULL,
            away_score INTEGER NOT NULL
        );
        CREATE TABLE box_scores (
            game_id TEXT NOT NULL,
            player_id TEXT NOT NULL,
            points INTEGER NOT NULL,
            rebounds INTEGER NOT NULL,
            assists INTEGER NOT NULL,
            minutes INTEGER NOT NULL,
            PRIMARY KEY (game_id, player_id)
        );
        """
    )
    conn.executemany(
        "INSERT INTO teams VALUES (:team_id, :name, :city, :coach, :arena, :capacity)",
        teams,
    )
    conn.executemany(
        "INSERT INTO players VALUES (:player_id, :name, :team_id, :position, :jersey)",
        players,
    )
    conn.executemany(
        "INSERT INTO games VALUES (:game_id, :date, :home_id, :away_id, :home_score, :away_score)",
        games,
    )
    conn.executemany(
        "INSERT INTO box_scores VALUES (:game_id, :player_id, :points, :rebounds, :assists, :minutes)",
        box,
    )
    conn.commit()
    conn.close()
    path.chmod(0o444)


def _facts(teams, players, games, box) -> dict:
    wins = {team["team_id"]: 0 for team in teams}
    points_for = {team["team_id"]: 0 for team in teams}
    games_played = {team["team_id"]: 0 for team in teams}
    for game in games:
        games_played[game["home_id"]] += 1
        games_played[game["away_id"]] += 1
        points_for[game["home_id"]] += game["home_score"]
        points_for[game["away_id"]] += game["away_score"]
        if game["home_score"] > game["away_score"]:
            wins[game["home_id"]] += 1
        else:
            wins[game["away_id"]] += 1

    player_points = {p["player_id"]: 0 for p in players}
    player_rebounds = {p["player_id"]: 0 for p in players}
    player_games = {p["player_id"]: 0 for p in players}
    for row in box:
        player_points[row["player_id"]] += row["points"]
        player_rebounds[row["player_id"]] += row["rebounds"]
        player_games[row["player_id"]] += 1

    scoring_leader_id = max(player_points, key=lambda pid: (player_points[pid], pid))
    rebound_leader_id = max(player_rebounds, key=lambda pid: (player_rebounds[pid], pid))
    best_team_id = max(wins, key=lambda tid: (wins[tid], points_for[tid], tid))
    players_by_id = {p["player_id"]: p for p in players}
    teams_by_id = {t["team_id"]: t for t in teams}

    injured = players[3]
    traded_player = players[10]
    rumor_team = teams[4]["name"]
    official_team = teams[2]["name"]

    return {
        "league_name": "Cedar Ridge Athletic League",
        "league_abbr": "CRAL",
        "founded": 2011,
        "commissioner": "Dana Holt",
        "trophy": "Holt Cup",
        "season": 2025,
        "n_teams": len(teams),
        "n_players": len(players),
        "n_games": len(games),
        "wins": wins,
        "points_for": points_for,
        "games_played": games_played,
        "player_points": player_points,
        "player_rebounds": player_rebounds,
        "player_games": player_games,
        "scoring_leader_id": scoring_leader_id,
        "scoring_leader_name": players_by_id[scoring_leader_id]["name"],
        "scoring_leader_points": player_points[scoring_leader_id],
        "rebound_leader_id": rebound_leader_id,
        "rebound_leader_name": players_by_id[rebound_leader_id]["name"],
        "best_team_id": best_team_id,
        "best_team_name": teams_by_id[best_team_id]["name"],
        "best_team_wins": wins[best_team_id],
        "injured_player_id": injured["player_id"],
        "injured_player_name": injured["name"],
        "injured_status": "out for the season with a left knee sprain",
        "traded_player_id": traded_player["player_id"],
        "traded_player_name": traded_player["name"],
        "official_trade_team": official_team,
        "rumor_trade_team": rumor_team,
        "teams": teams,
        "players": players,
        "games": games,
    }


def _documents(teams, players, facts) -> list[Document]:
    docs = [
        Document(
            "doc-handbook",
            "CRAL league handbook",
            (
                f"The {facts['league_name']} ({facts['league_abbr']}) was founded in "
                f"{facts['founded']} by commissioner {facts['commissioner']}. "
                f"The championship trophy is the {facts['trophy']}. "
                f"The {facts['season']} season has {facts['n_teams']} teams and "
                f"{facts['n_games']} regular-season games. "
                "Official statistics live in the league database. Narrative notes live in these documents. "
                "If two documents disagree on a personnel move, the handbook says to treat the claim as unresolved."
            ),
        ),
        Document(
            "doc-injuries",
            "CRAL injury bulletin",
            (
                f"{facts['injured_player_name']} ({facts['injured_player_id']}) is "
                f"{facts['injured_status']}. No other season-ending injuries are listed. "
                "Game-time decisions are not tracked in this bulletin."
            ),
        ),
        Document(
            "doc-trades-official",
            "CRAL official trade wire",
            (
                f"Official: {facts['traded_player_name']} ({facts['traded_player_id']}) "
                f"was traded to the {facts['official_trade_team']}. "
                "The league office recorded the move on 12 March 2025. "
                "The player database roster was not rewritten after the trade."
            ),
        ),
        Document(
            "doc-trades-rumor",
            "Northbridge beat rumor sheet",
            (
                f"Rumor: {facts['traded_player_name']} ({facts['traded_player_id']}) "
                f"is joining the {facts['rumor_trade_team']}, according to an unnamed scout. "
                "This sheet is not a league-office record."
            ),
        ),
        Document(
            "doc-awards",
            "CRAL 2025 award notes",
            (
                f"The scoring leader after the generated regular season is "
                f"{facts['scoring_leader_name']} with {facts['scoring_leader_points']} points. "
                f"The rebound leader is {facts['rebound_leader_name']}. "
                f"The {facts['trophy']} favorite on wins is the {facts['best_team_name']} "
                f"with {facts['best_team_wins']} wins. Confirm counting stats in SQL before citing a total."
            ),
        ),
        Document(
            "doc-arenas",
            "CRAL arena notes",
            " ".join(
                f"{team['arena']} in {team['city']} seats {team['capacity']} and hosts the {team['name']}."
                for team in teams
            ),
        ),
    ]
    for team in teams:
        roster = [p for p in players if p["team_id"] == team["team_id"]]
        roster_text = ", ".join(
            f"{p['name']} ({p['player_id']}, {p['position']}, #{p['jersey']})" for p in roster
        )
        docs.append(
            Document(
                f"doc-{team['team_id']}",
                f"{team['name']} team notes",
                (
                    f"The {team['name']} play in {team['city']}. Head coach: {team['coach']}. "
                    f"Home arena: {team['arena']}, capacity {team['capacity']}. "
                    f"Roster: {roster_text}."
                ),
            )
        )
    return docs
