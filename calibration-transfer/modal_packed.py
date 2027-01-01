"""Packed downstream validation. Each condition is committed before the next."""

from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import sys
import time

import modal

ROOT = Path(__file__).resolve().parent
RUN_ID = "phase4-validation-01"
HOME = "/cache/huggingface"
MOUNT = "/results"
VLLM_VERSION = "0.31.0"
IFEVAL_CODE = "e6890f85757dd84e27ca6df2dd30651dafad28e0"
SCORER_DIR = "/opt/eval/instruction_following_eval"

app = modal.App("calibx-packed-validation")
volume = modal.Volume.from_name("calibx-results")
hf_cache = modal.Volume.from_name("calibx-hf-cache")
image = (
    modal.Image.from_registry(f"vllm/vllm-openai:v{VLLM_VERSION}", setup_dockerfile_commands=["ENTRYPOINT []"])
    .run_commands(
        'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
        "uv pip install --system transformers==5.14.1 accelerate==1.13.0 pyarrow==21.0.0 "
        "absl-py==2.3.1 langdetect==1.0.9 immutabledict==4.2.1 nltk==3.9.2",
        f"mkdir -p {SCORER_DIR}",
        *(f"curl -fsSL https://raw.githubusercontent.com/google-research/google-research/"
          f"{IFEVAL_CODE}/instruction_following_eval/{file}.py -o {SCORER_DIR}/{file}.py"
          for file in ("evaluation_lib", "instructions_registry", "instructions", "instructions_util")),
        "python -m nltk.downloader -d /opt/nltk_data punkt_tab",
    )
    .env({"HF_HOME": HOME, "PYTHONPATH": "/root:/opt/eval", "NLTK_DATA": "/opt/nltk_data",
          "VLLM_BATCH_INVARIANT": "0", "OMP_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT / "calibx", remote_path="/root/calibx",
                   ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_file(ROOT / "olmo_p4_data.json", remote_path="/root/olmo_p4_data.json")
)


def stage_spec(stage):
    from calibx.probes import make_probe_spec

    if stage == 1:
        return make_probe_spec("p1"), "fp8", "probe-p1-01/cache/base__fp8_static__f0.pt", "pilot-01/data.json"
    if stage == 2:
        return make_probe_spec("p1"), "awq", "pilot-01/cache/base__awq_w4__f0.pt", "pilot-01/data.json"
    if stage == 3:
        return make_probe_spec("p4b"), "fp8", "probe-p4-01/p4b/cache/base__fp8_static__f0.pt", "/root/olmo_p4_data.json"
    raise ValueError("Stage must be 1, 2 or 3")


def prep(target, method, condition, state_path, data_path, out, *, examples=None):
    import torch
    from huggingface_hub import save_torch_state_dict, snapshot_download

    from calibx.data import load_dataset
    from calibx.model import load_model
    from calibx.packed import AWQ_CONFIG, FP8_CONFIG, transform_parameters
    from calibx.probes import AWQ_W4, FP8_STATIC
    from calibx.runner import fit_all
    from calibx.types import CalibState

    source = Path(snapshot_download(target.repo, revision=target.revision))
    times = {"calibration_s": 0.0, "transform_s": 0.0, "packing_s": 0.0,
             "target_calibrated": condition == "native"}
    if condition == "bf16":
        return source, times
    model = load_model(target, "bfloat16", "cuda")
    recipe = FP8_STATIC if method == "fp8" else AWQ_W4
    if condition == "native":
        fit = examples if examples is not None else load_dataset(data_path).calib[0]
        torch.cuda.synchronize()
        start = time.perf_counter()
        states, _, _, _ = fit_all(model, fit, [recipe], target.name, 0, 8192, 0)
        torch.cuda.synchronize()
        times["calibration_s"] = time.perf_counter() - start
        state = states[recipe.name]
    else:
        state = CalibState.load(state_path)
        if state.source != "base" or state.fit != 0:
            raise ValueError("Donor state provenance mismatch")
        times["donor_state"] = str(state_path.relative_to(MOUNT))
        times["donor_state_sha256"] = hashlib.sha256(state_path.read_bytes()).hexdigest()

    torch.cuda.synchronize()
    start = time.perf_counter()
    tensors = transform_parameters(model, state, method)
    torch.cuda.synchronize()
    times["transform_s"] = time.perf_counter() - start
    start = time.perf_counter()
    packed = out / "checkpoint"
    packed.mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "generation_config.json", "chat_template.jinja", "vocab.json", "merges.txt"):
        if (source / name).is_file():
            (packed / name).write_bytes((source / name).read_bytes())
    model.hf.config.quantization_config = FP8_CONFIG if method == "fp8" else AWQ_CONFIG
    model.hf.config.save_pretrained(packed)
    save_torch_state_dict(tensors, packed, max_shard_size="2GB")
    times["packing_s"] = time.perf_counter() - start
    times["checkpoint_tensor_bytes"] = sum(t.numel() * t.element_size() for t in tensors.values())
    return packed, times


@app.function(image=image, gpu="L40S", cpu=4.0, memory=32768, timeout=3600,
              volumes={MOUNT: volume, HOME: hf_cache},
              secrets=[modal.Secret.from_name("huggingface-secret")],
              retries=0, max_containers=1, scaledown_window=2)
def run_stage(stage: int, attempt: str, resume_from: str = ""):
    import gc
    import json

    import torch

    from calibx.packed_eval import frozen_items
    from calibx.probes import source_hash, write_json_atomic, write_jsonl_atomic, read_jsonl

    spec, method, donor, calibration = stage_spec(stage)
    target = spec.checkpoint(spec.target)
    base = Path(MOUNT) / RUN_ID
    destination = base / f"stage-{stage}" / attempt
    destination.mkdir(parents=True, exist_ok=False)
    manifest = {"stage": stage, "attempt": attempt, "status": "running", "method": method,
                "target": target.__dict__, "donor": spec.checkpoint("base").__dict__,
                "source_hash": source_hash(), "completed": []}
    write_json_atomic(destination / "manifest.json", manifest)
    volume.commit()
    timing = []
    resume_path = None
    resume_rows = {}
    try:
        if resume_from:
            resume_path = destination.parent / resume_from
            prior = json.loads((resume_path / "manifest.json").read_text())
            if (prior["source_hash"] != manifest["source_hash"]
                    or prior["target"] != manifest["target"]
                    or prior["stage"] != stage
                    or prior["completed"] != ["bf16"]):
                raise ValueError("Resume requires matching source, target and completed BF16 only")
            resume_rows = {row["condition"]: row for row in read_jsonl(resume_path / "timing.jsonl")}
            manifest["resume_from"] = resume_from
        if stage == 2:
            previous = sorted((base / "stage-1").glob("*/summary.json"))
            if not previous:
                raise ValueError("Stage 2 requires completed Stage 1")
            stage1_path = previous[-1].parent
            items = json.loads((stage1_path / "inputs.json").read_text())
            ref_path = stage1_path / "bf16" / "predictions.jsonl"
        else:
            items = (json.loads((resume_path / "inputs.json").read_text()) if resume_path
                     else frozen_items(include_ifeval=stage == 1))
            if stage == 3:
                for item in items:
                    item["family"] = "olmo"
            ref_path = destination / "bf16" / "predictions.jsonl"
        write_json_atomic(destination / "inputs.json", items)
        plan = ("native", "transfer") if stage == 2 else ("bf16", "native", "transfer")
        for condition in plan:
            condition_out = destination / condition
            condition_out.mkdir()
            out_method = "bf16" if condition == "bf16" else method
            if resume_path and condition == "bf16":
                for file in ("predictions.jsonl", "verification.json", "evaluation.json", "metrics.json", "engine.log"):
                    (condition_out / file).write_bytes((resume_path / condition / file).read_bytes())
                timing.append(resume_rows[condition])
                write_jsonl_atomic(destination / "timing.jsonl", timing)
                manifest["completed"].append(condition)
                write_json_atomic(destination / "manifest.json", manifest)
                volume.commit()
                continue

            if resume_path and condition == "native" and condition in resume_rows:
                checkpoint = resume_path / condition / "checkpoint"
                if not (checkpoint / "config.json").exists():
                    raise ValueError("Prior native checkpoint is incomplete")
                times = resume_rows[condition]
            else:
                checkpoint, times = prep(target, out_method, condition, Path(MOUNT) / donor,
                                         Path(MOUNT) / calibration, condition_out)
            timing.append(dict(times, condition=condition))
            write_jsonl_atomic(destination / "timing.jsonl", timing)
            volume.commit()
            gc.collect()
            torch.cuda.empty_cache()
            with (condition_out / "engine.log").open("w") as log:
                subprocess.run([sys.executable, "-m", "calibx.packed_eval",
                                "--method", out_method, "--checkpoint", str(checkpoint),
                                "--inputs", str(destination / "inputs.json"),
                                "--out", str(condition_out)], check=True, stdout=log,
                               stderr=subprocess.STDOUT)
            reference = {row["id"]: row for row in read_jsonl(ref_path)}
            records = read_jsonl(condition_out / "predictions.jsonl")
            if len(reference) != len(items) or set(reference) != {r["id"] for r in records}:
                raise RuntimeError("Incomplete paired evaluation")
            verification = json.loads((condition_out / "verification.json").read_text())
            reference_verification = json.loads((ref_path.parent / "verification.json").read_text())
            if verification["chat_tokens_sha256"] != reference_verification["chat_tokens_sha256"]:
                raise RuntimeError("Prompt tokens differ across conditions")
            metrics = {}
            for task in sorted({r["task"] for r in records}):
                rows = [r for r in records if r["task"] == task]
                metrics[task] = {
                    "count": len(rows), "accuracy": sum(r["correct"] for r in rows) / len(rows),
                    "agreement": sum(r["answer"] == reference[r["id"]]["answer"] for r in rows) / len(rows),
                    "correctness_agreement": sum(r["correct"] == reference[r["id"]]["correct"]
                                                 for r in rows) / len(rows),
                    "truncated": sum(r["finish_reason"] == "length" for r in rows),
                }
            write_json_atomic(condition_out / "metrics.json", metrics)
            manifest["completed"].append(condition)
            write_json_atomic(destination / "manifest.json", manifest)
            volume.commit()

        write_json_atomic(destination / "summary.json", {
            condition: {
                "metrics": json.loads((destination / condition / "metrics.json").read_text()),
                "verification": json.loads((destination / condition / "verification.json").read_text()),
                "timing": next(row for row in timing if row["condition"] == condition),
            } for condition in plan})
        manifest["status"] = "complete"
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = repr(error)
        raise
    finally:
        write_json_atomic(destination / "manifest.json", manifest)
        volume.commit()
        hf_cache.commit()


def download(stage, attempt):
    root = ROOT / "runs" / RUN_ID
    remote = f"{RUN_ID}/stage-{stage}/{attempt}"
    # Packed checkpoints and profiling traces stay on the volume.
    for item in volume.iterdir(remote, recursive=True):
        relative = Path(item.path).relative_to(RUN_ID)
        if "checkpoint" in relative.parts or "profile" in relative.parts:
            continue
        if relative.suffix not in {".json", ".jsonl", ".log"}:
            continue
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"".join(volume.read_file(item.path)))


@app.local_entrypoint()
def main(stage: int = 1, attempt: str = "a01", resume_from: str = ""):
    import re

    if not re.fullmatch(r"a\d{2}", attempt) or stage not in (1, 2, 3):
        raise ValueError("Use a stage from 1–3 and an attempt such as a01")
    if resume_from and (stage != 3 or not re.fullmatch(r"a\d{2}", resume_from) or resume_from == attempt):
        raise ValueError("Resume an interrupted Stage 3 with a distinct prior attempt")
    try:
        run_stage.remote(stage, attempt, resume_from)
    finally:
        download(stage, attempt)
