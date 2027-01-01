import re

import pytest

from calibx.final_validation import QWEN_BASE, QWEN_TARGET, QWEN_CONTEXT, QWEN_GPU_MEMORY, aligned, paired_interval
from calibx.packed_eval import benchmark_indices, frozen_items


def test_load_full_benchmarks(monkeypatch, tmp_path):
    import json
    import huggingface_hub
    from calibx import packed_eval

    source = tmp_path / "ifeval.jsonl"
    source.write_text("".join(json.dumps({"key": i, "prompt": str(i)}) + "\n" for i in range(541)))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **kw: source)
    monkeypatch.setattr(packed_eval, "_default_loader",
                        lambda *a: [{"question": str(i), "answer": "#### 3"} for i in range(1319)])
    items = frozen_items(True, count=None)
    assert len(items) == len({r["id"] for r in items}) == 1860
    assert sum(r["task"] == "ifeval" for r in items) == 541
    assert benchmark_indices(1319, 200) == benchmark_indices(1319, 200)


def test_qwen_pins_memory_and_context():
    assert [c.repo for c in (QWEN_BASE, QWEN_TARGET)] == ["Qwen/Qwen2.5-14B", "Qwen/Qwen2.5-14B-Instruct"]
    assert all(re.fullmatch(r"[a-f0-9]{40}", c.revision) for c in (QWEN_BASE, QWEN_TARGET))
    assert QWEN_CONTEXT == 2048 and 30 / 48 < QWEN_GPU_MEMORY < 0.9


def test_paired_intervals_keep_id_alignment():
    a = [{"id": "x", "task": "gsm8k", "correct": True}, {"id": "y", "task": "gsm8k", "correct": False}]
    assert aligned(a, a[::-1]) == [(r, r) for r in a]
    with pytest.raises(ValueError, match="Duplicate"):
        aligned([a[0], a[0]], a)
    assert paired_interval([1, 1, 1])["ci95"] == [1.0, 1.0]
