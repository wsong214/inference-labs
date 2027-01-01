import sys
import unittest
from pathlib import Path

import torch

KV_CACHE = Path(__file__).resolve().parents[2] / "kv-cache"
sys.path.insert(0, str(KV_CACHE))

from kv_cache import CacheLayout, LabCache  # noqa: E402


class CacheHookTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")
        self.layout = CacheLayout(layers=2, heads=2, head_dim=64, total_tokens=16, sinks=2)

    def test_default_compression_still_returns_fp16(self):
        cache = LabCache(self.layout, "compression", self.device)
        values = torch.linspace(-1, 1, 64, dtype=torch.float16).expand(1, 2, 3, 64).clone()
        with torch.inference_mode():
            cache.prepare(3)
            keys, vals = cache.update(values, -values, 0)
            cache.finish()
        self.assertEqual(keys.dtype, torch.float16)
        self.assertEqual(vals.dtype, torch.float16)
        torch.testing.assert_close(keys, values, atol=0.005, rtol=0)

    def test_return_int8_exposes_stored_cache_without_changing_default(self):
        cache = LabCache(self.layout, "compression", self.device)
        cache.return_int8 = True
        values = torch.linspace(-1, 1, 64, dtype=torch.float16).expand(1, 2, 3, 64).clone()
        with torch.inference_mode():
            cache.prepare(3)
            keys, vals = cache.update(values, -values, 0)
            cache.finish()
        self.assertEqual(keys.dtype, torch.int8)
        self.assertEqual(vals.dtype, torch.int8)
        k, v, k_scale, v_scale = cache.int8_views(0)
        self.assertEqual(tuple(k.shape), (2, 3, 64))
        self.assertEqual(tuple(k_scale.shape), (2, 3))
        restored = k.to(torch.float16) * k_scale[..., None]
        torch.testing.assert_close(restored, values[0], atol=0.005, rtol=0)
        torch.testing.assert_close(v.to(torch.float16) * v_scale[..., None], -values[0], atol=0.005, rtol=0)


if __name__ == "__main__":
    unittest.main()
