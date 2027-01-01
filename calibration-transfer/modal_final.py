"""Sequential full-benchmark and cross-family packed validation."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import gc
import json
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import modal

from modal_packed import HOME, MOUNT, ROOT, hf_cache, image, prep, stage_spec, volume

RUN = "phase4-final-02"
PREVIOUS = "phase4-validation-01"
PACIFIC = ZoneInfo("America/Los_Angeles")
app = modal.App("calibx-packed-final")
image = image.add_local_file(ROOT / "modal_packed.py", remote_path="/root/modal_packed.py")


@dataclass(frozen=True)
class Condition:
    name: str
    method: str
    kind: str
    domain: str = ""
    cached: str = ""


def conditions(priority):
    if priority == 1:
        return [Condition("bf16", "bf16", "bf16")] + [
            Condition(f"{method}-{kind}", method, kind, cached=f"stage-{stage}/{attempt}/{kind}")
            for method, stage, attempt in (("fp8", 1, "a02"), ("awq", 2, "a01"))
            for kind in ("native", "transfer")]
    if priority == 2:
        return [Condition(f"{method}-{domain}-{kind}", method, kind, domain)
                for method in ("fp8", "awq") for domain in ("math", "chat")
                for kind in ("native", "transfer")]
    if priority == 3:
        return [Condition("bf16", "bf16", "bf16"),
                Condition("fp8-native", "fp8", "native"),
                Condition("fp8-transfer", "fp8", "transfer")]
    if priority == 4:
        return [Condition("bf16", "bf16", "bf16")] + [
            Condition(f"fp8-{kind}", "fp8", kind,
                      cached=f"stage-3/{'a01' if kind == 'native' else 'a02'}/{kind}")
            for kind in ("native", "transfer")]
    raise ValueError("Priority must be 1–4")


def fit_donor(checkpoint, examples, method, destination):
    import torch
    from calibx.model import load_model
    from calibx.probes import AWQ_W4, FP8_STATIC
    from calibx.runner import fit_all

    model = load_model(checkpoint, "bfloat16", "cuda")
    recipe = FP8_STATIC if method == "fp8" else AWQ_W4
    torch.cuda.synchronize()
    start = time.perf_counter()
    states, _, _, _ = fit_all(model, examples, [recipe], "base", 0, 8192, 0)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    states[recipe.name].save(destination)
    return elapsed


def summarize(destination, priority, root, plan, rows_by_name):
    from calibx.final_validation import aligned, boxed_fallback, paired_interval

    references = rows_by_name.get("bf16")
    if priority == 2:
        references = read_rows(root / "p1/bf16/predictions.jsonl")
    metrics = []
    for condition in plan:
        rows = rows_by_name[condition.name]
        tasks = sorted({r["task"] for r in rows})
        for task in tasks:
            actual = [r for r in rows if r["task"] == task]
            keys = {r["id"] for r in actual}
            ref = [r for r in references if r["id"] in keys]
            pairs = aligned(actual, ref)
            if any(a["prompt_sha256"] != b["prompt_sha256"] for a, b in pairs):
                raise ValueError("Prompt tokens differ from BF16")
            row = {
                "condition": condition.name, "task": task,
                "accuracy": paired_interval([int(r["correct"]) for r in actual]),
                "bf16_agreement": paired_interval([int(a["answer"] == b["answer"]) for a, b in pairs]),
                "bf16_correctness_agreement": paired_interval([int(a["correct"] == b["correct"]) for a, b in pairs]),
                "truncated": sum(r["finish_reason"] == "length" for r in actual),
            }
            if priority == 4:
                truth = {r["id"]: r["answer"] for r in json.loads((destination / "inputs.json").read_text())}
                row["boxed_accuracy"] = paired_interval([int(boxed_fallback(a) == truth[a["id"]]) for a in actual])
            if condition.kind == "transfer":
                native = [r for r in rows_by_name[condition.name.removesuffix("transfer") + "native"] if r["task"] == task]
                matched = aligned(actual, native)
                row["transfer_minus_native"] = paired_interval([int(t["correct"]) - int(n["correct"]) for t, n in matched])
                reference = {r["id"]: r for r in ref}
                row["transfer_minus_native_bf16_agreement"] = paired_interval([
                    int(t["answer"] == reference[t["id"]]["answer"]) -
                    int(n["answer"] == reference[n["id"]]["answer"]) for t, n in matched])
            if priority == 2:
                mixed = [r for r in read_rows(root / f"p1/{condition.method}-{condition.kind}/predictions.jsonl")
                         if r["task"] == task]
                mixed_pairs = aligned(actual, mixed)
                row["mismatch_minus_mixed"] = paired_interval(
                    [int(a["correct"]) - int(b["correct"]) for a, b in mixed_pairs])
                mixed_native = {r["id"]: r for r in read_rows(
                    root / f"p1/{condition.method}-native/predictions.jsonl") if r["task"] == task}
                if condition.kind == "transfer":
                    native_by_id = {r["id"]: r for r in native}
                    row["mismatch_effect_on_transfer_penalty"] = paired_interval([
                        int(t["correct"]) - int(native_by_id[t["id"]]["correct"])
                        - int(m["correct"]) + int(mixed_native[t["id"]]["correct"])
                        for t, m in mixed_pairs])
            metrics.append(row)
    return metrics


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@app.function(image=image, gpu="L40S", cpu=4.0, memory=32768, timeout=3600,
              volumes={MOUNT: volume, HOME: hf_cache}, retries=0, max_containers=1,
              scaledown_window=2, secrets=[modal.Secret.from_name("huggingface-secret")])
def run_priority(priority: int, seconds: int, deadline: float):
    import torch
    from transformers import AutoTokenizer
    from calibx.data import load_dataset
    from calibx.final_validation import QWEN_BASE, QWEN_TARGET, QWEN_CONTEXT, QWEN_GPU_MEMORY, QWEN_SAMPLE, qwen_examples
    from calibx.packed_eval import frozen_items
    from calibx.olmo_data import TULU_TOKENIZER_REPO, TULU_TOKENIZER_REVISION
    from calibx.probes import write_json_atomic, write_jsonl_atomic, source_hash

    limit = min(time.time() + seconds, deadline)
    root = Path(MOUNT) / RUN
    if priority > 1 and not (root / f"p{priority-1}/summary.json").is_file():
        raise ValueError("Priorities must finish in order")
    destination = root / f"p{priority}"
    if priority == 2 and destination.exists():
        prior = json.loads((destination / "manifest.json").read_text())
        if prior.get("source_hash") != source_hash() or prior.get("priority") != priority:
            raise ValueError("Saved Priority 2 source does not match")
        completed = prior.get("completed", [])
    else:
        destination.mkdir(parents=True, exist_ok=False)
        completed = []
    prior_root = Path(MOUNT) / PREVIOUS
    tulu_spec = stage_spec(1)[0]
    target = QWEN_TARGET if priority == 3 else (
        stage_spec(3)[0].checkpoint("think") if priority == 4 else tulu_spec.checkpoint("rlvr"))
    donor = QWEN_BASE if priority == 3 else (
        stage_spec(3)[0].checkpoint("base") if priority == 4 else tulu_spec.checkpoint("base"))
    manifest = {"priority": priority, "target": vars(target), "donor": vars(donor),
                "source_hash": source_hash(), "completed": [], "status": "running",
                "gpu_seconds_budget": seconds}
    timing = read_rows(destination / "timing.jsonl") if completed else []
    rows = {}
    plan = conditions(priority)
    try:
        if priority == 2:
            items = json.loads((root / "p1/inputs.json").read_text())
        elif priority == 4:
            items = json.loads((prior_root / "stage-3/a02/inputs.json").read_text())
        else:
            items = frozen_items(priority == 1, count=None if priority == 1 else QWEN_SAMPLE)
        if priority == 1 and (sum(i["task"] == "gsm8k" for i in items) != 1319
                              or sum(i["task"] == "ifeval" for i in items) != 541):
            raise ValueError("Unexpected full benchmark counts")
        if completed and json.loads((destination / "inputs.json").read_text()) != items:
            raise ValueError("Saved benchmark inputs differ")
        write_json_atomic(destination / "inputs.json", items)
        manifest["completed"] = list(completed)
        write_json_atomic(destination / "manifest.json", manifest)
        volume.commit()

        data = Path(MOUNT) / "pilot-01/data.json"
        fit = load_dataset(data).calib[0] if priority in (2, 3) else []
        if priority == 3:
            tulu_tokenizer = AutoTokenizer.from_pretrained(TULU_TOKENIZER_REPO, revision=TULU_TOKENIZER_REVISION)
            qwen_tokenizer = AutoTokenizer.from_pretrained(target.repo, revision=target.revision)
            fit = qwen_examples(fit, tulu_tokenizer, qwen_tokenizer)
            write_json_atomic(destination / "calibration.json", [vars(x) for x in fit])
        for c in plan:
            if time.time() >= limit:
                raise TimeoutError("Credit or completion deadline reached")
            if c.name in completed:
                out = destination / c.name
                verification = json.loads((out / "verification.json").read_text())
                if not verification["packed_kernel_verified"]:
                    raise ValueError("Saved condition has no verified packed kernel")
                rows[c.name] = read_rows(out / "predictions.jsonl")
                continue
            print(f"P{priority} {c.name}", flush=True)
            out = destination / c.name
            if out.exists():
                # Preserve an interrupted condition and start a fresh output directory.
                out.rename(destination / (c.name + "-interrupted"))
            out.mkdir()
            subset = [i for i in items if not c.domain or i["task"] == {"math": "ifeval", "chat": "gsm8k"}[c.domain]]
            write_json_atomic(out / "inputs.json", subset)

            cache = prior_root / c.cached if c.cached else None
            checkpoint = cache / "checkpoint" if cache else None
            if checkpoint and (checkpoint / "config.json").is_file():
                timed_attempt = prior_root / ("stage-3/a02" if priority == 4 else str(Path(c.cached).parent))
                times = next(r for r in read_rows(timed_attempt / "timing.jsonl") if r["condition"] == c.kind)
                times.update({"prep_reused": True, "checkpoint_source": str(checkpoint.relative_to(MOUNT)),
                              "current_prep_s": 0.0})
            else:
                selected = [x for x in fit if not c.domain or x.domain == c.domain]
                donor_s = 0.0
                donor_state = Path(MOUNT) / stage_spec(2 if c.method == "awq" else 1)[2]
                if c.kind == "transfer" and priority in (2, 3):
                    if priority == 2 and c.method == "awq":
                        donor_state = Path(MOUNT) / f"probe-p3-01/cache/base__awq_w4__f0__{c.domain}_only.pt"
                    else:
                        donor_state = out / "donor.pt"
                        donor_s = fit_donor(donor, selected, c.method, donor_state)
                        gc.collect()
                        torch.cuda.empty_cache()
                if priority == 4:
                    donor_state = Path(MOUNT) / stage_spec(3)[2]
                    data = Path("/root/olmo_p4_data.json")
                checkpoint, times = prep(target, c.method, c.kind, donor_state, data, out,
                                         examples=selected or None)
                times["donor_calibration_s"] = donor_s
                times["current_prep_s"] = sum(times[k] for k in ("calibration_s", "transform_s", "packing_s"))
            timing.append(dict(times, condition=c.name))
            write_jsonl_atomic(destination / "timing.jsonl", timing)
            volume.commit()
            gc.collect()
            torch.cuda.empty_cache()
            settings = (["--context", str(QWEN_CONTEXT), "--gpu-memory", str(QWEN_GPU_MEMORY)]
                        if priority == 3 else ["--max-new", "3072"] if priority == 4 else [])
            with (out / "engine.log").open("w") as log:
                subprocess.run([sys.executable, "-m", "calibx.packed_eval",
                                "--checkpoint", str(checkpoint), "--method", c.method,
                                "--inputs", str(out / "inputs.json"), "--out", str(out), *settings],
                               check=True, stdout=log, stderr=subprocess.STDOUT,
                               timeout=max(1, limit - time.time()))
            rows[c.name] = read_rows(out / "predictions.jsonl")
            verification = json.loads((out / "verification.json").read_text())
            if c.method != "bf16" and not verification["packed_kernel_verified"]:
                raise RuntimeError(f"{c.name}: packed CUDA kernel unverified")
            manifest["completed"].append(c.name)
            write_json_atomic(destination / "manifest.json", manifest)
            volume.commit()
        write_json_atomic(destination / "summary.json", summarize(destination, priority, root, plan, rows))
        manifest["status"] = "complete"
    except Exception as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        write_json_atomic(destination / "manifest.json", manifest)
        volume.commit()
        hf_cache.commit()


def download(priority):
    remote = f"{RUN}/p{priority}"
    local = ROOT / "runs" / RUN
    for entry in volume.iterdir(remote, recursive=True):
        relative = Path(entry.path.lstrip("/")).relative_to(RUN)
        if "checkpoint" in relative.parts or "profile" in relative.parts:
            continue
        if relative.suffix not in (".json", ".jsonl", ".log"):
            continue
        dest = local / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"".join(volume.read_file(entry.path)))


@app.local_entrypoint()
def main(priority: int = 1, seconds: int = 3200):
    if not 1 <= priority <= 4 or not 0 < seconds <= 3500:
        raise ValueError("Invalid priority or GPU seconds budget")
    cutoff = time.time() + seconds
    try:
        run_priority.remote(priority, seconds, cutoff)
    finally:
        download(priority)
