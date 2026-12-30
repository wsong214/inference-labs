"""CPU tests for filters, graders, and the vendored IFEval checker."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party"))

from posttrain.chatml import completion_text, ensure_system, render_messages
from posttrain.contamination import is_contaminated, ngrams
from posttrain.ifeval_score import score_ifeval
from posttrain.judge import parse_verdict
from posttrain.licenses import is_blocked_source, license_for_source
from posttrain.metrics import (
    extract_gsm8k_answer,
    extract_mmlu_choice,
    gsm8k_correct,
    length_controlled_win,
    mmlu_correct,
    refusal_rate,
    trigram_repeat_rate,
)
from posttrain.prepare import _stratified_sample


class LicenseTests(unittest.TestCase):
    def test_drops_no_robots(self):
        self.assertTrue(is_blocked_source("HuggingFaceH4/no_robots"))
        self.assertEqual(license_for_source("ai2-adapt-dev/flan_v2_converted"), "Apache-2.0")
        self.assertFalse(is_blocked_source("allenai/tulu-3-sft-personas-instruction-following"))


class ChatAndSampleTests(unittest.TestCase):
    def test_ensure_system_and_completion(self):
        messages = ensure_system([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}])
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(completion_text(messages), "Hello")
        rendered = render_messages(None, messages, add_generation_prompt=True)
        self.assertIn("<|im_start|>user\nHi<|im_end|>", rendered)
        self.assertTrue(rendered.endswith("<|im_start|>assistant\n"))

    def test_stratified_sample_respects_n(self):
        rows = [{"source": "a", "i": i} for i in range(10)] + [{"source": "b", "i": i} for i in range(30)]
        sample = _stratified_sample(rows, 8, seed=42)
        self.assertEqual(len(sample), 8)
        sources = {row["source"] for row in sample}
        self.assertEqual(sources, {"a", "b"})


class MetricTests(unittest.TestCase):
    def test_gsm8k_hash_and_last_number(self):
        self.assertEqual(extract_gsm8k_answer("work\n#### 1,234"), "1234")
        self.assertTrue(gsm8k_correct("the answer is 18", "#### 18"))
        self.assertFalse(gsm8k_correct("17", "#### 18"))

    def test_mmlu_letter(self):
        self.assertEqual(extract_mmlu_choice("B"), "B")
        self.assertEqual(extract_mmlu_choice("The answer is C."), "C")
        self.assertTrue(mmlu_correct("A. because", "A"))

    def test_style_metrics(self):
        self.assertGreater(refusal_rate(["I cannot help with that.", "Sure."]), 0.0)
        self.assertGreater(trigram_repeat_rate("a b c a b c a b c"), 0.0)
        self.assertTrue(length_controlled_win(10, 10))
        self.assertFalse(length_controlled_win(20, 10))

    def test_contamination_8gram(self):
        eval_text = "one two three four five six seven eight nine"
        grams = ngrams(eval_text)
        self.assertTrue(is_contaminated("prefix one two three four five six seven eight suffix", grams))
        self.assertFalse(is_contaminated("completely different short text", grams))

    def test_judge_parse(self):
        self.assertEqual(parse_verdict("B"), "B")
        self.assertEqual(parse_verdict("TIE"), "TIE")


class IFEvalTests(unittest.TestCase):
    def test_no_comma_strict(self):
        prompts = [
            {
                "key": 1,
                "prompt": "Say hi without commas.",
                "instruction_id_list": ["punctuation:no_comma"],
                "kwargs": [{}],
            }
        ]
        good = score_ifeval(prompts, {"Say hi without commas.": "Hello there"})
        bad = score_ifeval(prompts, {"Say hi without commas.": "Hello, there"})
        self.assertEqual(good["prompt_strict"], 1.0)
        self.assertEqual(bad["prompt_strict"], 0.0)


if __name__ == "__main__":
    unittest.main()
