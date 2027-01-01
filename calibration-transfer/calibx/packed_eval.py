"""Run one packed condition in a fresh process to release its engine on exit."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import time

from .data import MATH_REPO, MATH_REVISION, MATH_TEST, _default_loader
from .probes import write_json_atomic, write_jsonl_atomic

IFEVAL_REV = "966cd89545d6b6acfd7638bc708b98261ca58e84"
SEED = 0
SAMPLE_SIZE = 200


def gsm_answer(text):
    matches = re.findall(r"####\s*([-+]?(?:\d[\d,]*)(?:\.\d+)?)", text)
    if not matches:
        return None
    from decimal import Decimal

    return str(Decimal(matches[-1].replace(",", "")).normalize())


def benchmark_indices(size, count):
    if count is None:
        return range(size)
    if not 0 < count <= size:
        raise ValueError("Invalid benchmark sample size")
    return random.Random(SEED).sample(range(size), count)


def frozen_items(include_ifeval, count=SAMPLE_SIZE):
    from huggingface_hub import hf_hub_download

    rows = _default_loader(MATH_REPO, MATH_REVISION, MATH_TEST)
    indices = benchmark_indices(len(rows), count)
    result = [{"id": f"gsm8k/{i}", "task": "gsm8k",
               "prompt": rows[i]["question"] + "\nShow your work and give the final numeric answer after ####.",
               "answer": gsm_answer(rows[i]["answer"])} for i in indices]
    if include_ifeval:
        path = hf_hub_download("google/IFEval", "ifeval_input_data.jsonl",
                               revision=IFEVAL_REV, repo_type="dataset")
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        indices = benchmark_indices(len(rows), count)
        result.extend(dict(rows[i], id=f"ifeval/{rows[i]['key']}", task="ifeval") for i in indices)
    return result


def score(item, response):
    if item["task"] == "gsm8k":
        answer = gsm_answer(response)
        return {"correct": answer == item["answer"], "answer": answer}
    from instruction_following_eval.evaluation_lib import InputExample, test_instruction_following_strict

    example = InputExample(**{k: item[k] for k in ("key", "prompt", "instruction_id_list", "kwargs")})
    result = test_instruction_following_strict(example, {item["prompt"]: response})
    return {"correct": result.follow_all_instructions, "answer": result.follow_instruction_list}


def kernel_trace(directory, method):
    pattern = {
        "fp8": r"(cutlass|scaled_mm).*(e4m3|f8f8|fp8)|(e4m3|f8f8|fp8).*(gemm|mma)",
        "awq": r"marlin.*(gemm|kernel|marlin)|awq.*gemm|gemm.*awq",
    }[method]
    names = set()
    for path in directory.rglob("*.json*"):
        with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as source:
            trace = json.load(source)
        names.update(e["name"] for e in trace.get("traceEvents", []) if e.get("cat") == "kernel")
    matching = sorted(n for n in names if re.search(pattern, n, re.I) and
                      (method != "fp8" or "marlin" not in n.lower()))
    return matching


def main():
    import torch
    import vllm

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--method", choices=("bf16", "fp8", "awq"), required=True)
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--gpu-memory", type=float, default=0.8)
    ap.add_argument("--max-new", type=int, default=None)
    args = ap.parse_args()
    items = json.loads(args.inputs.read_text())
    trace_dir = args.out / "profile"
    trace_dir.mkdir(parents=True, exist_ok=True)
    options = {"dtype": "bfloat16",
               "enforce_eager": True, "max_model_len": args.context, "max_num_seqs": 32,
               "gpu_memory_utilization": args.gpu_memory, "enable_prefix_caching": False,
               "seed": SEED, "tensor_parallel_size": 1}
    if args.method != "bf16":
        options["quantization"] = args.method
        options["profiler_config"] = {"profiler": "torch", "torch_profiler_dir": str(trace_dir),
                                      "torch_profiler_with_stack": False}
    engine = vllm.LLM(model=args.checkpoint, **options)
    tokenizer = engine.get_tokenizer()
    tokens = [tokenizer.apply_chat_template([{"role": "user", "content": item["prompt"]}],
                                           add_generation_prompt=True, tokenize=True,
                                           return_dict=False) for item in items]
    inputs = [{"prompt_token_ids": ids} for ids in tokens]
    stop = {tokenizer.eos_token_id}
    eot = tokenizer.get_vocab().get("<|eot_id|>")
    if eot is not None:
        stop.add(eot)
    max_tokens = args.max_new or (3072 if items[0].get("family") == "olmo" else 512)
    if any(len(ids) + max_tokens > options["max_model_len"] for ids in tokens):
        raise ValueError("Evaluation prompt exceeds the preflight context bound")
    settings = vllm.SamplingParams(temperature=0, max_tokens=max_tokens,
                                   stop_token_ids=sorted(stop - {None}))
    matches = []
    effective = engine.llm_engine.model_config.quantization
    if args.method != "bf16":
        engine.start_profile()
        engine.generate(inputs[:2], vllm.SamplingParams(temperature=0, max_tokens=4),
                        use_tqdm=False)
        engine.stop_profile()
        matches = kernel_trace(trace_dir, args.method)
    verification = {"requested_quantization": args.method, "effective_quantization": effective,
                    "packed_kernel_verified": bool(matches), "matching_cuda_kernels": matches,
                    "vllm": vllm.__version__, "torch": torch.__version__,
                    "gpu": torch.cuda.get_device_name(), "options": options,
                    "device_total_bytes": torch.cuda.mem_get_info()[1],
                    "device_used_bytes_after_engine_load": (
                        torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]),
                    "chat_tokens_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest()}
    write_json_atomic(args.out / "verification.json", verification)
    if args.method != "bf16" and not matches:
        raise RuntimeError("No requested packed CUDA kernel in the inference trace")

    start = time.perf_counter()
    generated = engine.generate(inputs, settings)
    rows = []
    for item, result, ids in zip(items, generated, tokens, strict=True):
        output = result.outputs[0]
        rows.append({"id": item["id"], "task": item["task"], "response": output.text,
                     "finish_reason": output.finish_reason,
                     "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                     **score(item, output.text)})
    write_jsonl_atomic(args.out / "predictions.jsonl", rows)
    write_json_atomic(args.out / "evaluation.json", {"seconds": time.perf_counter() - start,
                                                     "max_new_tokens": max_tokens,
                                                     "n": len(rows)})


if __name__ == "__main__":
    main()
