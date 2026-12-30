import unittest

import torch

from int8kv.quantize import dequantize_int8, quantize_labcache
from int8kv.reference import decode_attention_fp32, dequant_then_sdpa_fp32


class ReferenceTests(unittest.TestCase):
    def test_quantize_roundtrip_matches_labcache_scale_floor(self):
        values = torch.zeros(2, 3, 64, dtype=torch.float16)
        values[0, 1] = torch.linspace(-1, 1, 64, dtype=torch.float16)
        q, scales = quantize_labcache(values)
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(scales.dtype, torch.float16)
        self.assertEqual(tuple(scales.shape), (2, 3, 1))
        self.assertGreaterEqual(float(scales.min()), 2**-24)
        restored = dequantize_int8(q, scales)
        torch.testing.assert_close(restored[0, 1], values[0, 1].float(), atol=0.02, rtol=0)

    def test_fp32_attention_matches_sdpa_on_dequantized_kv(self):
        torch.manual_seed(0)
        hq, hkv, seq, dim, group = 14, 2, 17, 64, 7
        query = torch.randn(hq, dim, dtype=torch.float16)
        key = torch.randn(hkv, seq, dim, dtype=torch.float16)
        value = torch.randn(hkv, seq, dim, dtype=torch.float16)
        k_q, k_s = quantize_labcache(key)
        v_q, v_s = quantize_labcache(value)
        fused = decode_attention_fp32(query, k_q, k_s, v_q, v_s, group)
        baseline = dequant_then_sdpa_fp32(query, k_q, k_s, v_q, v_s, group)
        torch.testing.assert_close(fused, baseline, atol=1e-5, rtol=1e-5)
        self.assertEqual(tuple(fused.shape), (hq, dim))


if __name__ == "__main__":
    unittest.main()
