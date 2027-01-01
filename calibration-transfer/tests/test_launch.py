"""Offline tests for Modal launcher helpers. Does not import modal."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from calibx.launch import (
    USD_PER_HOUR,
    check_forecast_budget,
    download_targets,
    elapsed_from_run_dir,
    forecast_usd,
    parse_requirements,
    require_complete_run,
    resolve_budget,
    should_download_result_file,
    timeout_seconds,
    validate_budget,
    validate_launch_args,
    validate_pilot_gate,
    validate_preset,
    validate_run_id,
    worst_case_usd,
)

ROOT = Path(__file__).resolve().parents[1]


def test_launch_module_does_not_import_modal_or_torch():
    import calibx.launch as launch

    source = Path(launch.__file__).read_text()
    assert "import modal" not in source
    assert "import torch" not in source
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    probe = subprocess.run(
        [sys.executable, "-c", "import sys, calibx.launch; assert 'modal' not in sys.modules; assert 'torch' not in sys.modules"],
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert probe.returncode == 0, probe.stderr


@pytest.mark.parametrize("run_id", ["a", "smoke-1", "Pilot_02", "A" * 64, "0"])
def test_validate_run_id_accepts(run_id):
    assert validate_run_id(run_id) == run_id


@pytest.mark.parametrize("run_id", ["", "has space", "slash/id", "a" * 65, "id!", None, 12])
def test_validate_run_id_rejects(run_id):
    with pytest.raises(ValueError):
        validate_run_id(run_id)


def test_validate_preset_and_budget():
    assert validate_preset("smoke") == "smoke"
    assert validate_preset("pilot") == "pilot"
    with pytest.raises(ValueError):
        validate_preset("tiny")
    assert validate_budget(15) == 15.0
    assert validate_budget(30) == 30.0
    for bad in (0, -1, 30.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            validate_budget(bad)


def test_resolve_budget_defaults_to_preset():
    assert resolve_budget("smoke", None) == 2.0
    assert resolve_budget("pilot", None) == 15.0
    assert resolve_budget("smoke", 4) == 4.0


def test_validate_launch_args():
    plan = validate_launch_args("run1", "smoke", None)
    assert plan["budget_usd"] == 2.0
    assert plan["cfg_dict"]["preset"] == "smoke"
    assert plan["cfg_dict"]["budget_usd"] == 2.0
    with pytest.raises(ValueError):
        validate_launch_args("bad id")


def test_parse_requirements_resolves_include(tmp_path):
    (tmp_path / "requirements.txt").write_text("torch==2.7.1\nnumpy==2.4.6\n# comment\n")
    gpu = tmp_path / "requirements-gpu.txt"
    gpu.write_text("-r requirements.txt\npyarrow==21.0.0\n")
    assert parse_requirements(gpu) == ["torch==2.7.1", "numpy==2.4.6", "pyarrow==21.0.0"]


def test_parse_project_gpu_requirements():
    packages = parse_requirements(ROOT / "requirements-gpu.txt")
    assert "torch==2.7.1" in packages
    assert "transformers==5.14.1" in packages
    assert "pyarrow==21.0.0" in packages
    assert not any(item.startswith("-r") for item in packages)


def test_timeout_seconds_from_budget_and_elapsed():
    assert timeout_seconds(2.44) == 3600
    assert timeout_seconds(2.44, elapsed_seconds=360) == 3240
    assert timeout_seconds(15) == int(15 / USD_PER_HOUR * 3600)
    with pytest.raises(ValueError):
        timeout_seconds(2.44, elapsed_seconds=3600)
    with pytest.raises(ValueError):
        timeout_seconds(2.44, elapsed_seconds=4000)


def test_worst_case_usd_matches_timeout():
    timeout_s = timeout_seconds(15)
    assert worst_case_usd(timeout_s) == pytest.approx(timeout_s / 3600 * USD_PER_HOUR)


def test_elapsed_from_run_dir(tmp_path):
    assert elapsed_from_run_dir(tmp_path) == 0.0
    (tmp_path / "manifest.json").write_text(json.dumps({"elapsed": 12.5, "status": "running"}))
    assert elapsed_from_run_dir(tmp_path) == 12.5


@pytest.mark.parametrize(
    "rel, keep",
    [
        ("manifest.json", True),
        ("cells/a.json", True),
        ("cache/target_ref.pt", False),
        ("cache", False),
        ("drift/x.json", True),
        ("nested/cache/x.pt", False),
        ("../secret", False),
        ("", False),
    ],
)
def test_download_filter(rel, keep):
    assert should_download_result_file(rel) is keep


def test_download_targets_skips_cache():
    paths = [
        "/run1/manifest.json",
        "/run1/cells/a.json",
        "/run1/cache/target_ref.pt",
        "/run1/cache/stats.pt",
        "run1/report.md",
    ]
    got = download_targets(paths, "run1")
    assert got == [
        ("/run1/manifest.json", "manifest.json"),
        ("/run1/cells/a.json", "cells/a.json"),
        ("run1/report.md", "report.md"),
    ]


def test_require_complete_run(tmp_path):
    run_dir = tmp_path / "smoke1"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(json.dumps({"status": "running"}))
    with pytest.raises(ValueError):
        require_complete_run(tmp_path, "smoke1")
    (run_dir / "manifest.json").write_text(json.dumps({"status": "complete"}))
    assert require_complete_run(tmp_path, "smoke1") == run_dir


def test_pilot_requires_smoke_run(tmp_path):
    cfg = {"preset": "pilot"}
    with pytest.raises(ValueError, match="smoke-run"):
        validate_pilot_gate("pilot", tmp_path, None, 15.0, cfg)
    assert validate_pilot_gate("smoke", tmp_path, None, 2.0, cfg) is None


def test_forecast_usd_keys_and_budget():
    assert forecast_usd({"usd": 1.5}) == 1.5
    assert forecast_usd({"cost_usd": 2.5}) == 2.5
    assert forecast_usd({"usd": 1.0, "cost_usd": 9.0}) == 1.0
    assert forecast_usd({"hours": 3}) is None
    check_forecast_budget({"usd": 1.0}, 2.0)
    with pytest.raises(ValueError, match="exceeds"):
        check_forecast_budget({"cost_usd": 3.0}, 2.0)


def test_pilot_gate_uses_forecast(tmp_path, monkeypatch):
    run_dir = tmp_path / "smoke1"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(json.dumps({"status": "complete"}))
    cfg = {"preset": "pilot", "budget_usd": 15.0}

    monkeypatch.setattr("calibx.launch.smoke_forecast", lambda *_: {"usd": 4.0, "note": "ok"})
    forecast = validate_pilot_gate("pilot", tmp_path, "smoke1", 15.0, cfg)
    assert forecast["usd"] == 4.0

    monkeypatch.setattr("calibx.launch.smoke_forecast", lambda *_: {"cost_usd": 20.0})
    with pytest.raises(ValueError, match="exceeds"):
        validate_pilot_gate("pilot", tmp_path, "smoke1", 15.0, cfg)


@pytest.mark.parametrize("forecast", [{}, {"usd": 0}, {"usd": float("nan")}, {"cost_usd": -1}])
def test_invalid_forecast_blocks_pilot(forecast):
    with pytest.raises(ValueError, match="positive finite"):
        check_forecast_budget(forecast, 15)


def test_gate_rejects_non_gpu_or_incomplete_smoke(tmp_path):
    run = tmp_path / "smoke"
    run.mkdir()
    manifest = {"status": "complete", "config": {"preset": "tiny"}}
    (run / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="GPU smoke"):
        validate_pilot_gate("pilot", tmp_path, "smoke", 15, {})
    manifest.update(config={"preset": "smoke"}, env={"gpu": "L40S"})
    (run / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="missing smoke artifact"):
        validate_pilot_gate("pilot", tmp_path, "smoke", 15, {})


def test_volume_listing_filters_numeric_directory_entries():
    from enum import IntEnum
    from types import SimpleNamespace

    from calibx.launch import volume_download_targets

    class EntryType(IntEnum):
        FILE = 1
        DIRECTORY = 2
        SYMLINK = 3

    entries = [
        SimpleNamespace(path="smoke-01/cells", type=EntryType.DIRECTORY),
        SimpleNamespace(path="smoke-01/cells/result.json", type=EntryType.FILE),
        SimpleNamespace(path="smoke-01/cache/model.pt", type=EntryType.FILE),
        SimpleNamespace(path="smoke-01/link", type=EntryType.SYMLINK),
        SimpleNamespace(path="smoke-01/manifest.json", type=EntryType.FILE),
    ]
    assert volume_download_targets(entries, "smoke-01") == [
        ("smoke-01/cells/result.json", "cells/result.json"),
        ("smoke-01/manifest.json", "manifest.json"),
    ]
