import torch

from calibx.packed import AWQ_CONFIG, FP8_CONFIG, awq_payload, fp8_payload, pack_awq_nibbles
from calibx.quant import quant8_weight, quant_int_group


def test_fp8_checkpoint_reconstructs_simulation_and_uses_supplied_range():
    weight = torch.linspace(-5, 5, 128).reshape(4, 32)
    payload = fp8_payload(weight, 7.0)
    assert payload["weight"].dtype == torch.float8_e4m3fn
    torch.testing.assert_close(payload["input_scale"], torch.tensor([7.0 / 448]))
    torch.testing.assert_close(payload["weight"].float() * payload["weight_scale"],
                               quant8_weight(weight, "fp8", "tensor"))
    assert FP8_CONFIG["activation_scheme"] == "static"


def test_awq_gemm_lane_order_and_reconstruction():
    assert pack_awq_nibbles(torch.arange(8)).item() == 0x75316420
    weight = torch.randn(16, 256, generator=torch.Generator().manual_seed(17))
    payload = awq_payload(weight)

    def unpack(packed):
        shifts = torch.arange(0, 32, 4)
        lanes = (packed.unsqueeze(-1) >> shifts) & 15
        return lanes[..., [0, 4, 1, 5, 2, 6, 3, 7]].flatten(-2)

    codes = unpack(payload["qweight"]).T.reshape(16, 2, 128)
    zeros = unpack(payload["qzeros"]).T
    reconstructed = ((codes - zeros.unsqueeze(-1)) * payload["scales"].T.unsqueeze(-1)).reshape_as(weight)
    torch.testing.assert_close(reconstructed, quant_int_group(weight, bits=4, group=128))
    assert AWQ_CONFIG["group_size"] == 128


def test_packed_trace_rejects_bf16_and_weight_only_fp8(tmp_path):
    import json

    from calibx.packed_eval import kernel_trace

    trace = tmp_path / "trace.json"
    events = [{"cat": "kernel", "name": n} for n in
              ("ampere_bf16_gemm", "marlin::fp8_gemm", "cutlass::Kernel<float_e4m3_t>")]
    trace.write_text(json.dumps({"traceEvents": events}))
    assert kernel_trace(tmp_path, "fp8") == ["cutlass::Kernel<float_e4m3_t>"]


def test_gsm_scoring_requires_answer_marker_and_normalizes_numbers():
    from calibx.packed_eval import gsm_answer, score

    item = {"task": "gsm8k", "answer": gsm_answer("#### 1,200")}
    assert score(item, "Reasoning.\n#### 1200.0")["correct"]
    assert not score(item, "Reasoning. The answer is 1200.")["correct"]
