import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReviewFixTests(unittest.TestCase):
    def test_cuda_dequant_stores_full_fp16_row_and_checks_dst_alignment(self):
        source = (ROOT / "csrc" / "dequant_int8.cu").read_text()
        self.assertIn("dst_aligned", source)
        self.assertIn("src_aligned", source)
        self.assertIn("dst4[2 * i]", source)
        self.assertIn("dst4[2 * i + 1]", source)
        self.assertIn("alignas(16)", source)
        self.assertNotIn("reinterpret_cast<int4*>(dst)[i] = *reinterpret_cast<int4*>(tmp);", source)

    def test_kernel_b_autotune_stays_within_eight_configs(self):
        source = (ROOT / "src" / "int8kv" / "triton_kernels.py").read_text()
        tree = ast.parse(source)
        configs = None
        for node in tree.body:
            if isinstance(node, ast.If):
                for child in node.body:
                    if isinstance(child, ast.Assign):
                        for target in child.targets:
                            if isinstance(target, ast.Name) and target.id == "KERNEL_B_CONFIGS":
                                configs = child.value
        self.assertIsInstance(configs, ast.List)
        self.assertLessEqual(len(configs.elts), 8)
        self.assertEqual(len(configs.elts), 8)

    def test_e2e_timing_uses_decode_step_with_lm_head(self):
        source = (ROOT / "src" / "int8kv" / "e2e.py").read_text()
        self.assertIn("from benchmark import decode_step", source)
        self.assertIn("decode_step(model, cache, token)", source)
        self.assertNotIn("model.model(\n            input_ids=tok", source)

    def test_lab2_cpu_workflow_is_separate(self):
        workflow = (ROOT.parent / ".github" / "workflows" / "lab2-tests.yml").read_text()
        cpu_tests = (ROOT.parent / ".github" / "workflows" / "cpu-tests.yml").read_text()
        self.assertIn("int8-kv-kernels", workflow)
        self.assertNotIn("int8-kv-kernels", cpu_tests)

    def test_modal_image_ignores_local_artifacts_and_attaches_hf_secret(self):
        source = (ROOT / "modal_lab.py").read_text()
        self.assertIn('HF_SECRET_NAME = "huggingface-secret"', source)
        self.assertIn("secrets=[modal.Secret.from_name(HF_SECRET_NAME)]", source)
        self.assertIn('".venv"', source)
        self.assertIn('"**/__pycache__"', source)
        self.assertIn('"results"', source)
        self.assertIn("ignore=LOCAL_IGNORE", source)

    def test_nsight_probe_success_captures_kernel_b(self):
        runner = (ROOT / "run_lab.py").read_text()
        profile = (ROOT / "src" / "int8kv" / "profile.py").read_text()
        self.assertIn("ncu_kernel_b", runner)
        self.assertIn("seq = 8160", profile)
        self.assertIn("Nsight stopped at the probe", runner)


if __name__ == "__main__":
    unittest.main()
