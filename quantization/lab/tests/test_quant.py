import subprocess
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from quantlab.data import _gsm8k_gold
from quantlab.eval_tasks import (
    _safe_exec_check,
    align_function_name,
    extract_python,
    extract_reasoning_answer,
    reasoning_correct,
)
from quantlab.experiment import _write_csv, write_unmeasured
from quantlab.load import MODEL_REVISIONS, packed_checkpoint_ids, revision_for
from quantlab.quant import QuantLinear, apply_weight_only_quant, dequantize_weight_int4, quantize_weight_int4
from quantlab.rescue import rescue_names
from quantlab.sandbox import isolation_available, run_constrained_python


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.ModuleDict(
            {
                "q_proj": nn.Linear(16, 16, bias=True),
                "o_proj": nn.Linear(16, 16, bias=False),
            }
        )
        self.mlp = nn.ModuleDict(
            {
                "gate_proj": nn.Linear(16, 32, bias=False),
                "down_proj": nn.Linear(32, 16, bias=False),
            }
        )


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([TinyBlock() for _ in range(4)])
        self.lm_head = nn.Linear(16, 20, bias=False)


def test_int4_roundtrip_shapes_and_error():
    torch.manual_seed(0)
    weight = torch.randn(8, 32)
    packed, scales, zeros, pad = quantize_weight_int4(weight, group_size=8)
    restored = dequantize_weight_int4(packed, scales, zeros, 32, 8, pad, torch.float32)
    assert restored.shape == weight.shape
    assert packed.numel() * 2 >= 8 * 32
    err = (restored - weight).abs().mean().item()
    assert err < 0.2


def test_quant_linear_caches_dequantized_weight():
    torch.manual_seed(2)
    linear = nn.Linear(16, 8, bias=False)
    quant = QuantLinear.from_linear(linear, bits=4, group_size=8)
    x = torch.randn(2, 16)
    with torch.no_grad():
        first = quant(x)
        second = quant(x)
    assert torch.allclose(first, second)
    assert getattr(quant, "_cached_weight", None) is not None


def test_quant_linear_matches_linear_roughly():
    torch.manual_seed(1)
    linear = nn.Linear(32, 12, bias=True)
    quant = QuantLinear.from_linear(linear, bits=4, group_size=8)
    x = torch.randn(3, 32)
    with torch.no_grad():
        a = linear(x)
        b = quant(x)
    assert a.shape == b.shape
    assert (a - b).abs().mean().item() < 0.35


def test_rescue_attention_and_budget():
    model = TinyModel()
    attn, summary = rescue_names(model, "attention", fraction=0.10)
    assert attn
    assert all("self_attn" in name for name in attn)
    first, first_summary = rescue_names(model, "first", fraction=0.10)
    last, _ = rescue_names(model, "last", fraction=0.10)
    assert first
    assert last
    assert first != last
    assert first_summary["rescued_fraction"] > 0
    skipped = apply_weight_only_quant(model, bits=4, skip_names=attn, group_size=8)
    assert skipped["replaced"] > 0
    assert skipped["skipped"] >= len(attn)


def test_gsm8k_gold_and_last_number():
    assert _gsm8k_gold("Janet has 3.\n#### 18") == "18"
    assert extract_reasoning_answer("steps...\n#### 18") == "18"
    assert extract_reasoning_answer("The answer is 18.0") == "18"
    assert reasoning_correct("The answer is 18", ["18"])
    assert reasoning_correct("work\n#### 18", ["18"])
    assert not reasoning_correct("I first got 18 then changed to 7", ["18"])


def test_mbpp_function_rename_and_packed_ids():
    source = "def foo(x):\n    return x + 1\n"
    aligned = align_function_name(source, "add_one")
    assert "def add_one" in aligned
    awq, gptq = packed_checkpoint_ids("Qwen/Qwen2.5-1.5B-Instruct")
    assert awq.endswith("-AWQ")
    assert gptq.endswith("-GPTQ-Int4")


def test_extract_python_unclosed_fence():
    text = "```python\ndef add(a, b):\n    return a + b\n"
    source = extract_python(text)
    assert "def add" in source
    ast_ok = True
    try:
        compile(source, "<cand>", "exec")
    except SyntaxError:
        ast_ok = False
    assert ast_ok


def test_model_revisions_are_commit_pins():
    assert revision_for("Qwen/Qwen2.5-0.5B-Instruct") == "7ae557604adf67be50417f59c2c2f167def9a775"
    assert revision_for("Qwen/Qwen2.5-1.5B-Instruct") == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    awq, gptq = packed_checkpoint_ids("Qwen/Qwen2.5-1.5B-Instruct")
    assert MODEL_REVISIONS[awq]
    assert MODEL_REVISIONS[gptq]


def test_placeholder_csv_uses_lf(tmp_path):
    path = write_unmeasured("not yet measured", out_dir=tmp_path)
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    _write_csv(tmp_path / "again.csv", [{"status": "not_measured", "run_id": "fp_baseline"}])
    assert b"\r\n" not in (tmp_path / "again.csv").read_bytes()


def test_code_eval_runs_in_sandbox():
    ok, detail = _safe_exec_check("def add(a, b):\n    return a + b\n", "assert add(2, 3) == 5\n")
    assert ok, detail
    ok, detail = _safe_exec_check(
        "def add(a, b):\n    return a + b\n",
        "assert open('/etc/passwd').read()\n",
    )
    assert not ok
    ok, detail = _safe_exec_check(
        "import socket\n"
        "def add(a, b):\n"
        "    socket.create_connection(('1.1.1.1', 53), 1)\n"
        "    return a + b\n",
        "assert add(2, 3) == 5\n",
    )
    assert not ok
    ok, detail = _safe_exec_check("def hang():\n    while True:\n        pass\n", "hang()\n", timeout_s=2.0)
    assert not ok


def test_portable_sandbox_blocks_network_and_host_files(monkeypatch):
    monkeypatch.setattr("quantlab.sandbox.isolation_available", lambda: False)
    ok, detail = run_constrained_python("print(2 + 2)\n")
    assert ok, detail
    ok, detail = run_constrained_python("print(open('/etc/passwd').read())\n")
    assert not ok
    ok, detail = run_constrained_python(
        "import socket\nsocket.create_connection(('1.1.1.1', 53), 1)\n"
    )
    assert not ok


def test_run_lab_defaults_to_runs_directory(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_lab.py"),
            "--placeholder",
            "--run-id",
            "unit-placeholder",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    written = ROOT / "runs" / "unit-placeholder" / "results.csv"
    assert written.exists()
    published = (ROOT / "results" / "results.csv").read_bytes()
    assert written.read_bytes() != published
    written.unlink()
    written.parent.rmdir()


def test_modal_entrypoint_fails_after_remote_error():
    text = (ROOT / "modal_quantization_lab.py").read_text(encoding="utf-8")
    assert "The downloaded table is partial." in text
    assert "Remote run did not finish" in text
    assert "raise SystemExit" in text
