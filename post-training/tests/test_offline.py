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
from posttrain.judge import parse_verdict, summarize_judgements
from posttrain.licenses import is_blocked_source, license_for_source
from posttrain.metrics import (
    extract_gsm8k_flexible,
    extract_gsm8k_strict,
    extract_mmlu_choice,
    gsm8k_correct,
    length_controlled_win,
    mmlu_correct,
    refusal_rate,
    trigram_repeat_rate,
)
from posttrain.prepare import _stratified_sample, dpo_pair_fits


class LicenseTests(unittest.TestCase):
    def test_drops_no_robots(self):
        self.assertTrue(is_blocked_source("HuggingFaceH4/no_robots"))
        self.assertEqual(license_for_source("ai2-adapt-dev/flan_v2_converted"), "Apache-2.0")
        self.assertFalse(is_blocked_source("allenai/tulu-3-sft-personas-instruction-following"))
        self.assertEqual(license_for_source("ai2-adapt-dev/personahub_math_v5_regen_149960"), "ODC-BY-1.0")
        self.assertEqual(license_for_source("ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k"), "CC-BY-4.0")
        self.assertTrue(is_blocked_source("some-unknown-source/mystery_mix"))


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
    def test_gsm8k_strict_and_flexible(self):
        self.assertEqual(extract_gsm8k_strict("work\n#### 1,234"), "1234")
        self.assertIsNone(extract_gsm8k_strict("the answer is 18"))
        self.assertEqual(extract_gsm8k_flexible("the answer is 18"), "18")
        self.assertFalse(gsm8k_correct("the answer is 18", "#### 18"))
        self.assertTrue(gsm8k_correct("the answer is 18", "#### 18", flexible=True))
        self.assertFalse(gsm8k_correct("17", "#### 18"))

    def test_mmlu_letter(self):
        self.assertEqual(extract_mmlu_choice("B"), "B")
        self.assertEqual(extract_mmlu_choice("The answer is C."), "C")
        self.assertTrue(mmlu_correct("A. because", "A"))
        self.assertIsNone(extract_mmlu_choice("A or B"))
        self.assertFalse(mmlu_correct("A or B", "A"))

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

    def test_length_controlled_denominator_counts_both_sides(self):
        records = [
            {"winner": "dpo", "sft_tokens": 10, "dpo_tokens": 10},
            {"winner": "sft", "sft_tokens": 30, "dpo_tokens": 10},
            {"winner": "tie", "sft_tokens": 8, "dpo_tokens": 8},
        ]
        summary = summarize_judgements(records, n_pairs=2)
        self.assertEqual(summary["decided"], 2)
        self.assertEqual(summary["dpo_win_rate"], 0.5)
        self.assertEqual(summary["lc_decided"], 1)
        self.assertEqual(summary["dpo_length_controlled_win_rate"], 1.0)

    def test_dpo_pair_fits_trainer_limits(self):
        self.assertTrue(dpo_pair_fits(100, 200, 180))
        self.assertFalse(dpo_pair_fits(513, 10, 10))
        self.assertFalse(dpo_pair_fits(200, 900, 10))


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


class AssistantMaskTests(unittest.TestCase):
    def test_chat_template_masks_only_assistant_and_end_token(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        from posttrain.chatml import apply_chatml

        backend = Tokenizer(models.WordLevel(
            {"[UNK]": 0, "<|im_start|>": 1, "<|im_end|>": 2,
             "user": 3, "assistant": 4, "question": 5, "answer": 6},
            unk_token="[UNK]",
        ))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", eos_token="<|im_end|>")
        tokenizer.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
        apply_chatml(tokenizer)
        messages = [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}]
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True, return_assistant_tokens_mask=True)
        selected = [tokenizer.convert_ids_to_tokens(token) for token, mask in zip(encoded["input_ids"], encoded["assistant_masks"]) if mask]
        self.assertEqual(selected, ["answer", "<|im_end|>"])
        self.assertEqual(tokenizer.apply_chat_template(messages, tokenize=False),
                         "<|im_start|>user\nquestion<|im_end|>\n<|im_start|>assistant\nanswer<|im_end|>\n")
