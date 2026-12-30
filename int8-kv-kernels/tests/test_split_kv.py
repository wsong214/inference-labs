import unittest

import torch

from int8kv.cpu_kernels import decode_attention_online, merge_split_kv
from int8kv.quantize import quantize_labcache
from int8kv.reference import decode_attention_fp32


class SplitKvTests(unittest.TestCase):
    def test_split_merge_matches_full_online_softmax(self):
        torch.manual_seed(3)
        hq, hkv, seq, dim, group = 14, 2, 65, 64, 7
        query = torch.randn(hq, dim, dtype=torch.float16)
        key = torch.randn(hkv, seq, dim, dtype=torch.float16)
        value = torch.randn(hkv, seq, dim, dtype=torch.float16)
        k_q, k_s = quantize_labcache(key)
        v_q, v_s = quantize_labcache(value)
        full = decode_attention_online(query, k_q, k_s, v_q, v_s, group)
        partials = []
        splits = 4
        bounds = [round(i * seq / splits) for i in range(splits + 1)]
        for start, end in zip(bounds, bounds[1:]):
            partials.append(
                decode_attention_online(
                    query, k_q[:, start:end], k_s[:, start:end],
                    v_q[:, start:end], v_s[:, start:end], group,
                    return_stats=True,
                )
            )
        merged = merge_split_kv(partials)
        ref = decode_attention_fp32(query, k_q, k_s, v_q, v_s, group)
        torch.testing.assert_close(merged, full, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(merged, ref.to(torch.float16), atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
