import math
import unittest

import torch

from int8kv.metrics import compare_outputs


class MetricTests(unittest.TestCase):
    def test_identical_tensors_have_zero_error_and_unit_cosine(self):
        ref = torch.tensor([1.0, -2.0, 0.5])
        stats = compare_outputs(ref, ref.clone())
        self.assertEqual(stats["max_abs_error"], 0.0)
        self.assertEqual(stats["rmse"], 0.0)
        self.assertAlmostEqual(stats["cosine_similarity"], 1.0, places=6)
        self.assertEqual(stats["max_rel_error_gated"], 0.0)
        self.assertEqual(stats["frac_below_rel_floor"], 0.0)

    def test_relative_error_ignores_near_zero_reference_values(self):
        ref = torch.tensor([1.0, 1e-6, -0.002])
        got = torch.tensor([1.1, 1.0, -0.002])
        stats = compare_outputs(got, ref, rel_floor=1e-3)
        self.assertAlmostEqual(stats["max_abs_error"], 0.999999, places=5)
        self.assertAlmostEqual(stats["max_rel_error_gated"], 0.1, places=5)
        self.assertAlmostEqual(stats["frac_below_rel_floor"], 1.0 / 3.0, places=6)

    def test_rmse_matches_manual_value(self):
        ref = torch.tensor([0.0, 0.0])
        got = torch.tensor([3.0, 4.0])
        stats = compare_outputs(got, ref)
        self.assertAlmostEqual(stats["rmse"], math.sqrt(12.5), places=6)


if __name__ == "__main__":
    unittest.main()
