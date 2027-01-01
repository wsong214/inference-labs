"""Lab 3 on Modal: LoRA SFT, DPO, eval, and a 32B pairwise judge.

This launches ephemeral functions. It does not deploy a public app.
Containers use a short scaledown window and exit when the stage ends.

    modal run modal_lab.py
    modal run modal_lab.py --stage smoke
    modal run modal_lab.py --stage resume --run-id lab3-maskfix
    modal run modal_lab.py --stage base-sft --run-id lab3-base-sft --source-run-id lab3-maskfix
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = "/root/post-training"
HF_MOUNT = "/cache/huggingface"
RESULTS_MOUNT = "/results"

app = modal.App("lab3-sft-dpo")
hf_vol = modal.Volume.from_name("lab3-hf-cache", create_if_missing=True, version=2)
results_vol = modal.Volume.from_name("lab3-results", create_if_missing=True, version=2)

CPU = 4
MEMORY = 32768
SCALEDOWN = 10
HF_SECRETS = [modal.Secret.from_name("huggingface-secret")]


def _apply_hf_token() -> None:
    """Copy a Hugging Face token into HF_TOKEN. Never print secret values."""
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        value = os.environ.get(name)
        if value:
            os.environ["HF_TOKEN"] = value
            os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", value)
            return

train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.7.1",
        "transformers==4.57.1",
        "trl==0.21.0",
        "peft==0.17.1",
        "datasets==3.6.0",
        "accelerate==1.10.1",
        "sentencepiece",
        "protobuf",
        "huggingface_hub",
    )
    .env({"HF_HOME": HF_MOUNT, "HF_HUB_CACHE": f"{HF_MOUNT}/hub", "PYTHONUNBUFFERED": "1", "PYTHONPATH": REMOTE_ROOT})
    .add_local_dir(str(ROOT / "src"), remote_path=f"{REMOTE_ROOT}/src")
    .add_local_dir(str(ROOT / "data"), remote_path=f"{REMOTE_ROOT}/data")
)

eval_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .apt_install("build-essential")
    .pip_install("vllm==0.11.2", "transformers==4.57.1", "huggingface_hub")
    .env({"HF_HOME": HF_MOUNT, "HF_HUB_CACHE": f"{HF_MOUNT}/hub", "PYTHONUNBUFFERED": "1", "PYTHONPATH": REMOTE_ROOT})
    .add_local_dir(str(ROOT / "src"), remote_path=f"{REMOTE_ROOT}/src")
    .add_local_dir(str(ROOT / "data"), remote_path=f"{REMOTE_ROOT}/data")
)

score_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("langdetect", "absl-py", "nltk", "immutabledict", "regex")
    .env({"PYTHONUNBUFFERED": "1", "PYTHONPATH": f"{REMOTE_ROOT}:{REMOTE_ROOT}/third_party", "NLTK_DATA": f"{REMOTE_ROOT}/third_party/nltk_data"})
    .add_local_dir(str(ROOT / "src"), remote_path=f"{REMOTE_ROOT}/src")
    .add_local_dir(str(ROOT / "third_party"), remote_path=f"{REMOTE_ROOT}/third_party")
    .add_local_dir(str(ROOT / "data"), remote_path=f"{REMOTE_ROOT}/data")
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub", "transformers==4.57.1", "datasets==3.6.0")
    .env({"HF_HOME": HF_MOUNT, "HF_HUB_CACHE": f"{HF_MOUNT}/hub", "PYTHONUNBUFFERED": "1"})
)


def _commit():
    results_vol.commit()
    hf_vol.commit()


@app.function(
    image=cpu_image,
    cpu=2,
    memory=8192,
    timeout=3600,
    volumes={HF_MOUNT: hf_vol},
    secrets=HF_SECRETS,
    scaledown_window=SCALEDOWN,
)
def cache_weights() -> dict:
    from huggingface_hub import snapshot_download

    _apply_hf_token()
    models = [
        ("Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796"),
        ("Qwen/Qwen2.5-32B-Instruct-AWQ", "5c7cb76a268fc6cfbb9c4777eb24ba6e27f9ee6c"),
    ]
    cached = []
    for repo, revision in models:
        path = snapshot_download(repo, revision=revision)
        cached.append({"repo": repo, "revision": revision, "path": path})
    hf_vol.commit()
    return {"cached": cached}


@app.function(
    image=train_image,
    gpu="L40S",
    cpu=CPU,
    memory=MEMORY,
    timeout=4 * 3600,
    volumes={HF_MOUNT: hf_vol, RESULTS_MOUNT: results_vol},
    secrets=HF_SECRETS,
    scaledown_window=SCALEDOWN,
)
def run_sft(run_id: str, smoke: bool = False, n_examples: int = 6000) -> dict:
    import sys
    from pathlib import Path as _Path

    _apply_hf_token()
    sys.path.insert(0, f"{REMOTE_ROOT}/src")
    from posttrain.train import merge_adapter, reload_adapter, train_sft

    from posttrain.io_utils import read_jsonl, write_jsonl

    data = _Path(REMOTE_ROOT) / "data" / "sft_train.jsonl"
    if n_examples < 6000:
        cut = _Path("/tmp") / f"sft_train_{n_examples}.jsonl"
        write_jsonl(cut, read_jsonl(data)[:n_examples])
        data = cut
    out = _Path(RESULTS_MOUNT) / run_id / ("smoke_sft" if smoke else "sft")
    metrics = train_sft(data, out, max_steps=50 if smoke else None)
    reload_info = reload_adapter(out / "adapter")
    merged = None
    merged = str(merge_adapter(out / "adapter", out / "merged"))
    _commit()
    metrics["reload"] = reload_info
    metrics["merged"] = merged
    return metrics


@app.function(
    image=train_image,
    gpu="L40S",
    cpu=CPU,
    memory=MEMORY,
    timeout=4 * 3600,
    volumes={HF_MOUNT: hf_vol, RESULTS_MOUNT: results_vol},
    secrets=HF_SECRETS,
    scaledown_window=SCALEDOWN,
)
def run_dpo(run_id: str, smoke: bool = False, n_pairs: int = 2000) -> dict:
    import sys
    from pathlib import Path as _Path

    _apply_hf_token()
    sys.path.insert(0, f"{REMOTE_ROOT}/src")
    from posttrain.train import merge_adapter, reload_adapter, train_dpo, train_sft

    results = _Path(RESULTS_MOUNT) / run_id
    from posttrain.io_utils import read_jsonl, write_jsonl

    data = _Path(REMOTE_ROOT) / "data" / "dpo_train.jsonl"
    if n_pairs < 2000:
        cut = _Path("/tmp") / f"dpo_train_{n_pairs}.jsonl"
        write_jsonl(cut, read_jsonl(data)[:n_pairs])
        data = cut

    if smoke:
        sft_dir = results / "smoke_sft"
        # Smoke DPO starts from a tiny SFT adapter merged onto the base.
        merged = sft_dir / "merged"
        if not merged.exists():
            merge_adapter(sft_dir / "adapter", merged)
        out = results / "smoke_dpo"
        metrics = train_dpo(data, merged, out, max_steps=20)
        metrics["reload"] = reload_adapter(out / "adapter", base_dir=merged)
        _commit()
        return metrics

    merged_sft = results / "sft" / "merged"
    out = results / "dpo"
    metrics = train_dpo(data, merged_sft, out, max_steps=None)
    merge_adapter(out / "adapter", out / "merged", base_dir=merged_sft)
    _commit()
    return metrics


@app.function(
    image=eval_image,
    gpu="L40S",
    cpu=CPU,
    memory=MEMORY,
    timeout=3 * 3600,
    volumes={HF_MOUNT: hf_vol, RESULTS_MOUNT: results_vol},
    secrets=HF_SECRETS,
    scaledown_window=SCALEDOWN,
)
def run_eval(run_id: str, checkpoint: str, source_run_id: str = "", examples_per_set: int = 0) -> dict:
    import sys
    from pathlib import Path as _Path

    _apply_hf_token()
    sys.path.insert(0, f"{REMOTE_ROOT}/src")
    from posttrain.generate import generate_vllm
    from posttrain.pins import BASE_MODEL

    results = _Path(RESULTS_MOUNT) / run_id
    data_dir = _Path(REMOTE_ROOT) / "data"
    source = _Path(RESULTS_MOUNT) / (source_run_id or run_id)
    if checkpoint == "base":
        model_dir = BASE_MODEL
        revision = "d149729398750b98c0af14eb82c78cfe92750796"
    elif checkpoint == "sft":
        model_dir = source / "sft" / "merged"
        revision = None
    elif checkpoint == "smoke_sft":
        model_dir = source / "smoke_sft" / "merged"
        revision = None
    elif checkpoint == "dpo":
        model_dir = results / "dpo" / "merged"
        revision = None
    else:
        raise ValueError(checkpoint)
    output = results / "generations" / f"{checkpoint}.jsonl"
    info = generate_vllm(
        data_dir, output, model_dir, checkpoint, revision=revision, examples_per_set=examples_per_set,
    )
    _commit()
    return info


@app.function(
    image=eval_image,
    gpu="L40S",
    cpu=CPU,
    memory=MEMORY,
    timeout=2 * 3600,
    volumes={HF_MOUNT: hf_vol, RESULTS_MOUNT: results_vol},
    secrets=HF_SECRETS,
    scaledown_window=SCALEDOWN,
)
def run_judge(run_id: str) -> dict:
    import sys
    from pathlib import Path as _Path

    _apply_hf_token()
    sys.path.insert(0, f"{REMOTE_ROOT}/src")
    from posttrain.io_utils import read_jsonl
    from posttrain.judge import build_pairs, judge_pairs_vllm

    results = _Path(RESULTS_MOUNT) / run_id
    sft_rows = read_jsonl(results / "generations" / "sft.jsonl")
    dpo_rows = read_jsonl(results / "generations" / "dpo.jsonl")
    pairs = build_pairs(sft_rows, dpo_rows)
    summary = judge_pairs_vllm(pairs, results)
    _commit()
    return summary


@app.function(
    image=score_image,
    cpu=2,
    memory=8192,
    timeout=1800,
    volumes={RESULTS_MOUNT: results_vol},
    scaledown_window=SCALEDOWN,
)
def run_score(run_id: str, checkpoints: tuple[str, ...] = ("base", "sft", "dpo")) -> dict:
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, f"{REMOTE_ROOT}/src")
    from posttrain.score import score_all

    results = _Path(RESULTS_MOUNT) / run_id
    paths = {
        name: results / "generations" / f"{name}.jsonl"
        for name in checkpoints
    }
    payload = score_all(_Path(REMOTE_ROOT) / "data", paths, results / "scores.json")
    results_vol.commit()
    # Drop bulky flags from the returned payload.
    slim = {"comparisons": payload["comparisons"], "seed_note": payload["seed_note"], "checkpoints": {}}
    for name, row in payload["checkpoints"].items():
        slim["checkpoints"][name] = {k: v for k, v in row.items() if not k.endswith("_flags")}
    return slim


@app.local_entrypoint()
def main(stage: str = "all", run_id: str = "lab3", sft_examples: int = 6000, dpo_pairs: int = 2000,
         source_run_id: str = "", examples_per_set: int = 0):
    if stage == "sft-cap-smoke":
        if not examples_per_set:
            raise ValueError("Provide --examples-per-set for the stopping smoke")
        print(run_sft.remote(run_id, smoke=True, n_examples=sft_examples))
        print(run_eval.remote(run_id, "smoke_sft", run_id, examples_per_set))
        return
    if stage == "base-sft":
        if not source_run_id or run_id == source_run_id:
            raise ValueError("Provide the SFT source run and a separate evaluation run ID.")
        if examples_per_set < 0:
            raise ValueError("examples_per_set must be nonnegative")
        checkpoints = ("base", "sft")
        for checkpoint in checkpoints:
            print(run_eval.remote(run_id, checkpoint, source_run_id, examples_per_set))
        if not examples_per_set:
            print(run_score.remote(run_id, checkpoints))
        return
    if stage in {"all", "cache"}:
        print(cache_weights.remote())
    if stage in {"all", "smoke"}:
        smoke_sft = run_sft.remote(run_id, smoke=True, n_examples=sft_examples)
        print("smoke sft", smoke_sft)
        tok = smoke_sft.get("tok_per_sec")
        if tok is not None and tok < 400:
            print(f"Smoke tok/s {tok:.1f} < 400; cutting SFT to 4000 and DPO to 1500")
            sft_examples = 4000
            dpo_pairs = 1500
        print("smoke dpo", run_dpo.remote(run_id, smoke=True, n_pairs=dpo_pairs))
        if stage == "smoke":
            return
    if stage in {"all", "sft"}:
        print(run_sft.remote(run_id, smoke=False, n_examples=sft_examples))
    if stage in {"all", "dpo", "resume"}:
        print(run_dpo.remote(run_id, smoke=False, n_pairs=dpo_pairs))
    if stage in {"all", "eval", "resume"}:
        for checkpoint in ("base", "sft", "dpo"):
            print(run_eval.remote(run_id, checkpoint))
    if stage in {"all", "judge", "resume"}:
        print(run_judge.remote(run_id))
    if stage in {"all", "score", "resume"}:
        print(run_score.remote(run_id))
