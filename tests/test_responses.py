"""Separate the experiment's XML protocol from native model thinking."""

import subprocess
import sys
import unittest
from pathlib import Path

from shared.responses import parse_generated_response, parse_response

FINAL = "<reasoning>Move one cell left.</reasoning><action>LEFT</action>"


class ResponseTests(unittest.TestCase):
    def test_action_tag_remains_authoritative_when_reasoning_mentions_another_action(self):
        reasoning = "Face the stone on the right.\nNext action: RIGHT"
        valid = parse_response(f"<reasoning>{reasoning}</reasoning><action>RIGHT</action>")
        self.assertTrue(valid["valid"])
        raw = f"<reasoning>{reasoning}</reasoning><action>UP</action>"
        conflict = parse_response(raw, allow_format_repair=True)
        self.assertTrue(conflict["valid"])
        self.assertEqual(conflict["predicted_action"], "UP")
        self.assertEqual(conflict["final_response"], raw)
        self.assertIsNone(conflict["error"])

    def test_final_xml_is_model_independent(self):
        result = parse_response(FINAL)
        self.assertTrue(result["valid"])
        self.assertEqual(result["predicted_action"], "LEFT")
        self.assertEqual(result["normalized_final_response"], FINAL)
        self.assertNotIn("thinking", result)

    def test_extra_reasoning_tags_after_the_first_closing_tag_are_rejected(self):
        for text in (
            '<reasoning>First.</reasoning>Extra.</reasoning><action>DO</action>',
            '<reasoning>First.</reasoning><reasoning>Second.</reasoning><action>DO</action>',
            '<reasoning>First.</reasoning><action>LEFT</action></reasoning><action>DO</action>',
        ):
            for repair in (False, True):
                with self.subTest(text=text, repair=repair):
                    self.assertFalse(parse_response(text, allow_format_repair=repair)['valid'])

    def test_missing_action_closing_tag_is_repaired_without_changing_action(self):
        for ending in ("LEFT>", "LEFT", "LEFT</action"):
            with self.subTest(ending=ending):
                raw = "<reasoning>Move one cell left.</reasoning><action>" + ending
                self.assertFalse(parse_response(raw)["valid"])
                result = parse_response(raw, allow_format_repair=True)
                self.assertTrue(result["valid"])
                self.assertTrue(result["format_repaired"])
                self.assertEqual(result["predicted_action"], "LEFT")
                self.assertEqual(result["final_response"], raw)
                self.assertEqual(result["normalized_final_response"], FINAL)

    def test_ambiguous_unknown_or_empty_response_is_rejected(self):
        for text in (
            "<reasoning>x</reasoning><action>JUMP>",
            "<reasoning>x</reasoning><action>LEFT or RIGHT>",
            "<reasoning>x</reasoning><action>LEFT><action>RIGHT>",
            "<reasoning>x</reasoning><action>left</action>",
            "<reasoning></reasoning><action>LEFT>",
            FINAL + " additional text",
        ):
            with self.subTest(text=text):
                self.assertFalse(parse_response(text, allow_format_repair=True)["valid"])

    def test_real_vm_reasoning_closing_typo_is_repaired_without_changing_action(self):
        raw = (
            "\n\n<reasoning>Place a crafting table requires 2 wood. "
            "Chopping the tree at [8,7] (left) will yield wood.</reason>\n"
            "<action>LEFT</action>"
        )
        self.assertFalse(parse_response(raw)["valid"])
        parsed = parse_response(raw, allow_format_repair=True)
        self.assertTrue(parsed["valid"])
        self.assertEqual(parsed["predicted_action"], "LEFT")
        self.assertEqual(parsed["final_response"], raw.strip())
        self.assertEqual(
            parsed["normalized_final_response"], raw.strip().replace("</reason>", "</reasoning>")
        )
        self.assertTrue(parsed["format_repaired"])
        self.assertEqual(parsed["format_repair"], "corrected_reasoning_closing_tag")

    def test_reasoning_typo_and_incomplete_action_can_be_repaired_together(self):
        for ending in ("LEFT>", "LEFT", "LEFT</action"):
            raw = "<reasoning>Move left.</reason><action>" + ending
            parsed = parse_response(raw, allow_format_repair=True)
            self.assertTrue(parsed["valid"])
            self.assertEqual(parsed["predicted_action"], "LEFT")
            self.assertEqual(
                parsed["format_repair"],
                "corrected_reasoning_closing_tag+completed_action_closing_tag",
            )

    def test_reasoning_typo_repair_rejects_ambiguous_or_nested_envelopes(self):
        for text in (
            "<reasoning>x</reason><action>JUMP</action>",
            "<reasoning>x</reason><action>LEFT or RIGHT</action>",
            "<reasoning>x</reason><action>LEFT</action><action>RIGHT</action>",
            "<reasoning>x</reason>extra</reason><action>LEFT</action>",
            "<reasoning><action>RIGHT</action></reason><action>LEFT</action>",
            "<reasoning>x<reason>y</reason></reason><action>LEFT</action>",
            "<reasoning></reason><action>LEFT</action>",
            "<reasoning>x</reason><action>LEFT</action> trailing text",
        ):
            with self.subTest(text=text):
                parsed = parse_response(text, allow_format_repair=True)
                self.assertFalse(parsed["valid"])
                self.assertFalse(parsed["format_repaired"])

    def test_api_thinking_is_separate_from_final_content(self):
        result = parse_generated_response(
            {"response": FINAL, "thinking": "Consider <action>DO</action>, then move."},
            enable_thinking=True,
        )
        self.assertTrue(result["valid"])
        self.assertEqual(result["predicted_action"], "LEFT")
        self.assertIn("<action>DO</action>", result["thinking"])
        self.assertEqual(result["final_response"], FINAL)

    def test_incomplete_thinking_cannot_execute_an_action_inside_it(self):
        result = parse_generated_response(
            {"response": "", "thinking": "Maybe use <action>DO</action>, but not decided."},
            enable_thinking=True,
            allow_format_repair=True,
        )
        self.assertFalse(result["valid"])
        self.assertIsNone(result["predicted_action"])
        self.assertFalse(result["format_repaired"])
        self.assertIn("Maybe use", result["thinking"])

    def test_api_non_thinking_mode_and_xml_repair(self):
        plain = parse_generated_response({"response": FINAL})
        self.assertTrue(plain["valid"])
        self.assertIsNone(plain["thinking"])
        result = parse_generated_response(
            {"response": FINAL.removesuffix("</action>") + ">", "thinking": "Consider moving."},
            enable_thinking=True,
            allow_format_repair=True,
        )
        self.assertTrue(result["valid"])
        self.assertTrue(result["format_repaired"])
        self.assertEqual(result["thinking"], "Consider moving.")
        self.assertEqual(result["normalized_final_response"], FINAL)

    def test_importing_parser_does_not_load_inference_or_environment(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from shared.responses import parse_generated_response; "
                "assert 'openai' not in sys.modules; assert 'craftax' not in sys.modules; "
                "assert 'mlx.core' not in sys.modules",
            ],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
