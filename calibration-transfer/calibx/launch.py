"""Pure-Python helpers for the Modal launcher. No modal or torch imports."""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from pathlib import Path

from .config import PRESETS

RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
LAUNCH_PRESETS = ("smoke", "pilot")
USD_PER_HOUR = 2.44
MAX_BUDGET_USD = 30.0
MIN_TIMEOUT_S = 1
MAX_TIMEOUT_S = 24 * 60 * 60


def validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
        raise ValueError("run id must match [A-Za-z0-9_-]{1,64}")
    return run_id


def validate_preset(preset: str) -> str:
    if preset not in LAUNCH_PRESETS:
        raise ValueError("preset must be smoke or pilot")
    return preset


def validate_budget(budget: float) -> float:
    try:
        value = float(budget)
    except (TypeError, ValueError) as exc:
        raise ValueError("budget must be a number") from exc
    if not math.isfinite(value) or not (0.0 < value <= MAX_BUDGET_USD):
        raise ValueError("budget must satisfy 0 < budget <= 30")
    return value


def resolve_budget(preset: str, budget: float | None) -> float:
    validate_preset(preset)
    if budget is None:
        return validate_budget(PRESETS[preset].budget_usd)
    return validate_budget(budget)


def launch_config_dict(preset: str, budget: float) -> dict:
    cfg = PRESETS[validate_preset(preset)]
    return replace(cfg, budget_usd=validate_budget(budget)).to_dict()


def parse_requirements(path: str | Path, _seen: set[Path] | None = None) -> list[str]:
    """Parse a requirements file, resolving ``-r`` includes relative to that file."""
    req_path = Path(path).resolve()
    seen = set() if _seen is None else _seen
    if req_path in seen:
        return []
    seen.add(req_path)
    packages: list[str] = []
    for raw in req_path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("-r ") or line.startswith("--requirement"):
            include = line.split(None, 1)[1].strip()
            packages.extend(parse_requirements(req_path.parent / include, seen))
            continue
        if line.startswith("-r") and not line.startswith("-r "):
            packages.extend(parse_requirements(req_path.parent / line[2:].strip(), seen))
            continue
        if line.startswith("-"):
            raise ValueError(f"unsupported requirements directive: {line}")
        packages.append(line)
    return packages


def timeout_seconds(
    budget_usd: float,
    elapsed_seconds: float = 0.0,
    usd_per_hour: float = USD_PER_HOUR,
) -> int:
    """Hard timeout from remaining budget: budget_usd / usd_per_hour hours, minus elapsed."""
    budget_usd = validate_budget(budget_usd)
    if usd_per_hour <= 0:
        raise ValueError("usd_per_hour must be positive")
    elapsed = max(0.0, float(elapsed_seconds or 0.0))
    remaining = budget_usd / usd_per_hour * 3600.0 - elapsed
    if remaining < MIN_TIMEOUT_S:
        raise ValueError("no budget remains for this run id")
    return min(MAX_TIMEOUT_S, int(remaining))


def worst_case_usd(timeout_s: int, usd_per_hour: float = USD_PER_HOUR) -> float:
    return float(timeout_s) / 3600.0 * usd_per_hour


def elapsed_from_manifest(manifest: dict | None) -> float:
    if not manifest:
        return 0.0
    try:
        return max(0.0, float(manifest.get("elapsed") or 0.0))
    except (TypeError, ValueError):
        return 0.0


def elapsed_from_run_dir(run_dir: str | Path) -> float:
    path = Path(run_dir) / "manifest.json"
    if not path.is_file():
        return 0.0
    try:
        return elapsed_from_manifest(json.loads(path.read_text()))
    except (OSError, json.JSONDecodeError):
        return 0.0


def should_download_result_file(relpath: str) -> bool:
    """Keep every result file except those under a cache/ directory."""
    path = str(relpath).replace("\\", "/").lstrip("/")
    if not path or path.endswith("/"):
        return False
    parts = [part for part in path.split("/") if part and part != "."]
    if not parts or ".." in parts:
        return False
    return "cache" not in parts


def relative_to_run(volume_path: str, run_id: str) -> str | None:
    validate_run_id(run_id)
    path = str(volume_path).replace("\\", "/").lstrip("/")
    prefix = run_id + "/"
    if path == run_id:
        return None
    if path.startswith(prefix):
        return path[len(prefix) :]
    return path


def download_targets(volume_paths: list[str], run_id: str) -> list[tuple[str, str]]:
    """Return (volume_path, local_relative_path) pairs to download."""
    targets = []
    for volume_path in volume_paths:
        rel = relative_to_run(volume_path, run_id)
        if rel is None or not should_download_result_file(rel):
            continue
        targets.append((volume_path, rel))
    return targets


def volume_download_targets(entries, run_id: str) -> list[tuple[str, str]]:
    """Select regular files from a Modal volume listing before filtering paths."""
    # Modal uses IntEnum, whose string representation can be a bare number.
    return download_targets([entry.path for entry in entries if entry.type.name == "FILE"], run_id)


def require_complete_run(runs_root: str | Path, run_id: str) -> Path:
    validate_run_id(run_id)
    run_dir = Path(runs_root) / run_id
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"local runs/{run_id} is missing manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"local runs/{run_id} has an unreadable manifest.json") from exc
    status = manifest.get("status")
    if status != "complete":
        raise ValueError(f"local runs/{run_id} status is {status!r}, expected 'complete'")
    return run_dir


def forecast_usd(forecast: dict) -> float | None:
    if not isinstance(forecast, dict):
        return None
    for key in ("usd", "cost_usd"):
        if key in forecast and forecast[key] is not None:
            try:
                value = float(forecast[key])
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                return value
    return None


def smoke_forecast(run_dir: Path, cfg_dict: dict) -> dict:
    from .analysis import forecast

    manifest = json.loads((run_dir / "manifest.json").read_text())
    if manifest.get("config", {}).get("preset") != "smoke" or not manifest.get("env", {}).get("gpu"):
        raise ValueError("pilot requires a GPU smoke manifest")
    for name in ("data.json", "timing.jsonl"):
        if not (run_dir / name).is_file():
            raise ValueError(f"missing smoke artifact: {name}")
    result = forecast(run_dir, cfg_dict)
    for stage in ("load", "fit", "collect_stats", "eval:transfer", "eval:native"):
        value = result["by_stage"].get(stage, 0)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"missing or invalid smoke measurements for {stage}")
    return result


def check_forecast_budget(forecast: dict, budget_usd: float) -> float | None:
    cost = forecast_usd(forecast)
    if cost is None or cost <= 0:
        raise ValueError("a positive finite cost forecast is required")
    if cost > budget_usd:
        raise ValueError(f"forecast ${cost:.4f} exceeds budget ${budget_usd:.4f}")
    return cost


def validate_pilot_gate(
    preset: str,
    runs_root: str | Path,
    smoke_run: str | None,
    budget_usd: float,
    cfg_dict: dict,
) -> dict | None:
    """For pilot, require a complete local smoke run with a usable forecast."""
    validate_preset(preset)
    if preset != "pilot":
        return None
    if not smoke_run:
        raise ValueError("pilot requires --smoke-run <id>")
    run_dir = require_complete_run(runs_root, smoke_run)
    forecast = smoke_forecast(run_dir, cfg_dict)
    if not isinstance(forecast, dict):
        raise ValueError("forecast() must return a dict")
    check_forecast_budget(forecast, budget_usd)
    return forecast


def validate_launch_args(
    run_id: str,
    preset: str = "smoke",
    budget: float | None = None,
    smoke_run: str | None = None,
) -> dict:
    run_id = validate_run_id(run_id)
    preset = validate_preset(preset)
    budget_usd = resolve_budget(preset, budget)
    if smoke_run:
        validate_run_id(smoke_run)
    return {
        "run_id": run_id,
        "preset": preset,
        "budget_usd": budget_usd,
        "smoke_run": smoke_run or None,
        "cfg_dict": launch_config_dict(preset, budget_usd),
    }
