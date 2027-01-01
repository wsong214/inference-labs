import unittest

import torch

from int8kv.cpu_kernels import decode_attention_online, dequant_int8_rows
from int8kv.metrics import compare_outputs
from int8kv.quantize import quantize_labcache
from int8kv.reference import decode_attention_fp32, dequantize_kv_fp32

CORRECTNESS_LENGTHS = (1, 2, 7, 64, 65, 127, 128, 1024, 4096, 8160)


def _random_kv(hkv, seq, dim, seed):
    generator = torch.Generator().manual_seed(seed)
    key = torch.randn(hkv, seq, dim, generator=generator, dtype=torch.float16)
    value = torch.randn(hkv, seq, dim, generator=generator, dtype=torch.float16)
    return key, value


class CpuKernelCloneTests(unittest.TestCase):
    def test_kernel_a_clone_matches_float32_dequant(self):
        key, _ = _random_kv(2, 65, 64, 1)
        q, scales = quantize_labcache(key)
        got = dequant_int8_rows(q, scales)
        ref = dequantize_kv_fp32(q, scales).to(torch.float16)
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)
        stats = compare_outputs(got, ref)
        self.assertLess(stats["max_abs_error"], 2e-3)

    def test_kernel_b_clone_matches_fp32_reference_on_correctness_lengths(self):
        hq, hkv, dim, group = 14, 2, 64, 7
        for seq in CORRECTNESS_LENGTHS:
            with self.subTest(seq=seq):
                torch.manual_seed(seq)
                query = torch.randn(hq, dim, dtype=torch.float16)
                key, value = _random_kv(hkv, seq, dim, seed=seq + 99)
                k_q, k_s = quantize_labcache(key)
                v_q, v_s = quantize_labcache(value)
                got = decode_attention_online(query, k_q, k_s, v_q, v_s, group)
                ref = decode_attention_fp32(query, k_q, k_s, v_q, v_s, group)
                torch.testing.assert_close(got, ref.to(torch.float16), atol=2e-2, rtol=2e-2)
                stats = compare_outputs(got, ref)
                self.assertGreater(stats["cosine_similarity"], 0.999)

    def test_kernel_b_clone_handles_all_zero_value_vectors(self):
        hq, hkv, seq, dim, group = 14, 2, 8, 64, 7
        query = torch.randn(hq, dim, dtype=torch.float16)
        key = torch.randn(hkv, seq, dim, dtype=torch.float16)
        value = torch.zeros(hkv, seq, dim, dtype=torch.float16)
        k_q, k_s = quantize_labcache(key)
        v_q, v_s = quantize_labcache(value)
        self.assertTrue(torch.all(v_s == torch.tensor(2**-24, dtype=torch.float16)))
        got = decode_attention_online(query, k_q, k_s, v_q, v_s, group)
        ref = decode_attention_fp32(query, k_q, k_s, v_q, v_s, group)
        torch.testing.assert_close(got, ref.to(torch.float16), atol=2e-2, rtol=2e-2)

    def test_gqa_query_head_reads_kv_head_by_integer_division(self):
        hq, hkv, seq, dim, group = 14, 2, 4, 64, 7
        query = torch.zeros(hq, dim, dtype=torch.float16)
        query[:, 0] = 1
        key = torch.zeros(hkv, seq, dim, dtype=torch.float16)
        value = torch.zeros(hkv, seq, dim, dtype=torch.float16)
        key[0, :, 0] = 1
        key[1, :, 0] = 2
        value[0] = 3
        value[1] = 9
        k_q, k_s = quantize_labcache(key)
        v_q, v_s = quantize_labcache(value)
        got = decode_attention_online(query, k_q, k_s, v_q, v_s, group)
        torch.testing.assert_close(got[0], torch.full((dim,), 3.0, dtype=torch.float16), atol=0.05, rtol=0)
        torch.testing.assert_close(got[7], torch.full((dim,), 9.0, dtype=torch.float16), atol=0.05, rtol=0)


if __name__ == "__main__":
    unittest.main()
