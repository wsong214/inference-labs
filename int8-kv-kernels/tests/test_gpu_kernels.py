import unittest

import torch

from int8kv.metrics import compare_outputs
from int8kv.quantize import quantize_labcache
from int8kv.reference import decode_attention_fp32, dequantize_kv_fp32

CORRECTNESS_LENGTHS = (1, 2, 7, 64, 65, 127, 128, 1024, 4096, 8160)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class GpuKernelTests(unittest.TestCase):
    def test_kernel_a_matches_float32_dequant(self):
        from int8kv.triton_kernels import dequant_int8

        torch.manual_seed(0)
        key = torch.randn(2, 127, 64, device="cuda", dtype=torch.float16)
        q, scales = quantize_labcache(key)
        got = dequant_int8(q, scales)
        ref = dequantize_kv_fp32(q, scales).to(torch.float16)
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)

    def test_kernel_b_matches_fp32_sdpa_reference(self):
        from int8kv.triton_kernels import decode_attention_int8

        hq, hkv, dim, group = 14, 2, 64, 7
        for seq in CORRECTNESS_LENGTHS:
            with self.subTest(seq=seq):
                torch.manual_seed(seq)
                query = torch.randn(hq, dim, device="cuda", dtype=torch.float16)
                key = torch.randn(hkv, seq, dim, device="cuda", dtype=torch.float16)
                value = torch.randn(hkv, seq, dim, device="cuda", dtype=torch.float16)
                k_q, k_s = quantize_labcache(key)
                v_q, v_s = quantize_labcache(value)
                got = decode_attention_int8(query, k_q, k_s, v_q, v_s, group)
                ref = decode_attention_fp32(query, k_q, k_s, v_q, v_s, group)
                torch.testing.assert_close(got, ref.to(torch.float16), atol=2e-2, rtol=2e-2)
                stats = compare_outputs(got, ref)
                self.assertGreater(stats["cosine_similarity"], 0.99)

    def test_kernel_b_all_zero_values(self):
        from int8kv.triton_kernels import decode_attention_int8

        query = torch.randn(14, 64, device="cuda", dtype=torch.float16)
        key = torch.randn(2, 8, 64, device="cuda", dtype=torch.float16)
        value = torch.zeros(2, 8, 64, device="cuda", dtype=torch.float16)
        k_q, k_s = quantize_labcache(key)
        v_q, v_s = quantize_labcache(value)
        got = decode_attention_int8(query, k_q, k_s, v_q, v_s, 7)
        ref = decode_attention_fp32(query, k_q, k_s, v_q, v_s, 7)
        torch.testing.assert_close(got, ref.to(torch.float16), atol=2e-2, rtol=2e-2)

    def test_split_kv_matches_unsplit(self):
        from int8kv.triton_kernels import decode_attention_int8

        torch.manual_seed(4)
        query = torch.randn(14, 64, device="cuda", dtype=torch.float16)
        key = torch.randn(2, 256, 64, device="cuda", dtype=torch.float16)
        value = torch.randn(2, 256, 64, device="cuda", dtype=torch.float16)
        k_q, k_s = quantize_labcache(key)
        v_q, v_s = quantize_labcache(value)
        base = decode_attention_int8(query, k_q, k_s, v_q, v_s, 7, num_splits=1)
        split = decode_attention_int8(query, k_q, k_s, v_q, v_s, 7, num_splits=4)
        torch.testing.assert_close(split, base, atol=2e-2, rtol=2e-2)

        query = torch.randn(14, 64, device="cuda", dtype=torch.float16)
        key = torch.randn(2, 1, 64, device="cuda", dtype=torch.float16)
        value = torch.randn(2, 1, 64, device="cuda", dtype=torch.float16)
        k_q, k_s = quantize_labcache(key)
        v_q, v_s = quantize_labcache(value)
        base = decode_attention_int8(query, k_q, k_s, v_q, v_s, 7, num_splits=1)
        split = decode_attention_int8(query, k_q, k_s, v_q, v_s, 7, num_splits=4)
        torch.testing.assert_close(split, base, atol=2e-2, rtol=2e-2)

    def test_cuda_dequant_matches_kernel_a(self):
        from int8kv.cuda_dequant import dequant_int8_cuda
        from int8kv.triton_kernels import dequant_int8

        key = torch.randn(2, 64, 64, device="cuda", dtype=torch.float16)
        q, scales = quantize_labcache(key)
        cuda_out = dequant_int8_cuda(q, scales)
        triton_out = dequant_int8(q, scales)
        torch.testing.assert_close(cuda_out, triton_out, atol=2e-3, rtol=2e-3)


if __name__ == "__main__":
    unittest.main()
