import math
import unittest

from PIL import Image

from src.contracts import CallResult
from src.policies import run_policy


class ScriptedBackend:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def infer(self, *, views, prompt, stage, max_new_tokens):
        self.calls.append(
            {
                "views": views,
                "prompt": prompt,
                "stage": stage,
                "max_new_tokens": max_new_tokens,
            }
        )
        response = self.responses.pop(0)
        return CallResult(
            text=response["text"],
            answer=response["text"].strip()[:1],
            choice_logits=response.get("choice_logits", {}),
            usage={"visual_tokens": response.get("visual_tokens", sum(v.token_limit for v in views))},
        )


def adaptive_config(*, reader_tokens=4096, instance_limit=None, thresholds=None):
    if instance_limit is None:
        instance_limit = 1024 + reader_tokens
    return {
        "policy": {
            "name": "adaptive_global",
            "scout_tokens": 1024,
            "reader_global_tokens": reader_tokens,
            "early_stop_thresholds": thresholds
            or {"min_probability": 0.7, "min_margin": 0.25},
        },
        "budget": {"limit": instance_limit, "instance_limit": instance_limit},
        "inference": {"reader_max_new_tokens": 1},
    }


def response(text, logits, actual):
    return {"text": text, "choice_logits": logits, "visual_tokens": actual}


class AdaptiveGlobalTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (400, 200), "white")
        self.question = "Which object has the marked color?"
        self.choices = {"A": "red", "B": "blue", "C": "green", "D": "yellow"}

    def test_confident_scout_finishes_after_one_cheap_call(self):
        backend = ScriptedBackend(
            [response("A", {"A": 8.0, "B": 0.0, "C": 0.0, "D": 0.0}, 700)]
        )

        result = run_policy(
            self.image, self.question, self.choices, backend, adaptive_config()
        )

        self.assertEqual(result.answer, "A")
        self.assertEqual([call["stage"] for call in backend.calls], ["adaptive_scout"])
        self.assertEqual(backend.calls[0]["views"][0].token_limit, 1024)
        self.assertEqual(backend.calls[0]["views"][0].label, "overview")
        self.assertEqual(result.metadata["visual_tokens"], 700)
        self.assertEqual(result.metadata["budget_limit"], 5120)
        self.assertTrue(result.metadata["early_stopped"])
        self.assertFalse(result.metadata["escalated"])
        self.assertEqual(result.metadata["early_stop_reason"], "gate_passed")
        self.assertEqual(result.metadata["early_stop_thresholds"], {"min_probability": 0.7, "min_margin": 0.25})
        self.assertGreaterEqual(result.metadata["scout_probability"], 0.7)
        self.assertGreaterEqual(result.metadata["scout_margin"], 0.25)

    def test_uncertain_scout_reobserves_full_image_and_uses_reader_answer(self):
        backend = ScriptedBackend(
            [
                response("A", {"A": 0.4, "B": 0.3, "C": 0.0, "D": -1.0}, 700),
                response("C", {"A": 0.0, "B": 0.0, "C": 2.0, "D": 0.0}, 2300),
            ]
        )

        result = run_policy(
            self.image, self.question, self.choices, backend, adaptive_config()
        )

        self.assertEqual(result.answer, "C")
        self.assertEqual([call["stage"] for call in backend.calls], ["adaptive_scout", "adaptive_reader"])
        self.assertEqual([call["views"][0].token_limit for call in backend.calls], [1024, 4096])
        self.assertTrue(all(call["views"][0].label == "overview" for call in backend.calls))
        self.assertTrue(all(call["views"][0].bbox is None for call in backend.calls))
        self.assertEqual(backend.calls[0]["prompt"], backend.calls[1]["prompt"])
        self.assertIn(self.question, backend.calls[1]["prompt"])
        self.assertNotIn("scout answer", backend.calls[1]["prompt"].lower())
        self.assertEqual(result.metadata["visual_tokens"], 3000)
        self.assertEqual(result.metadata["call_count"], 2)
        self.assertEqual(len(result.calls), 2)
        self.assertFalse(result.metadata["early_stopped"])
        self.assertTrue(result.metadata["escalated"])
        self.assertEqual(result.metadata["early_stop_reason"], "confidence_below_threshold")
        self.assertAlmostEqual(result.metadata["scout_probability"], 0.3544, places=3)

    def test_missing_and_nonfinite_logits_always_escalate(self):
        cases = (
            ("missing", {}),
            ("nonfinite", {"A": math.nan, "B": 0.0, "C": -1.0, "D": -2.0}),
        )
        for name, logits in cases:
            with self.subTest(name=name):
                backend = ScriptedBackend(
                    [
                        response("A", logits, 400),
                        response("B", {"A": 0.0, "B": 1.0, "C": 0.0, "D": 0.0}, 1800),
                    ]
                )
                result = run_policy(
                    self.image, self.question, self.choices, backend, adaptive_config()
                )
                self.assertEqual(result.answer, "B")
                self.assertEqual(len(backend.calls), 2)
                self.assertTrue(result.metadata["escalated"])
                self.assertEqual(result.metadata["early_stop_reason"], "missing_or_nonfinite_logits")
                self.assertIsNone(result.metadata["scout_probability"])
                self.assertIsNone(result.metadata["scout_margin"])

    def test_scout_answer_must_agree_with_largest_logit(self):
        backend = ScriptedBackend(
            [
                response("B", {"A": 8.0, "B": 0.0, "C": 0.0, "D": 0.0}, 800),
                response("D", {"A": 0.0, "B": 0.0, "C": 0.0, "D": 2.0}, 2500),
            ]
        )

        result = run_policy(
            self.image, self.question, self.choices, backend, adaptive_config()
        )

        self.assertEqual(result.answer, "D")
        self.assertEqual(result.metadata["early_stop_reason"], "answer_disagrees_with_logits")
        self.assertTrue(result.metadata["escalated"])

    def test_combined_instance_caps_are_checked_before_any_call(self):
        backend = ScriptedBackend([])
        config = adaptive_config(reader_tokens=8192, instance_limit=9215)

        with self.assertRaisesRegex(AssertionError, "Adaptive-global"):
            run_policy(self.image, self.question, self.choices, backend, config)

        self.assertEqual(backend.calls, [])

    def test_repeated_runs_do_not_reuse_answers_or_prompts(self):
        backend = ScriptedBackend(
            [
                response("A", {"A": 8.0, "B": 0.0, "C": 0.0, "D": 0.0}, 300),
                response("B", {"A": 0.2, "B": 0.1, "C": 0.0, "D": -1.0}, 500),
                response("D", {"A": 0.0, "B": 0.0, "C": 0.0, "D": 2.0}, 1200),
            ]
        )

        first = run_policy(
            self.image, "FIRST QUESTION", self.choices, backend, adaptive_config()
        )
        second = run_policy(
            self.image, "SECOND QUESTION", self.choices, backend, adaptive_config()
        )

        self.assertEqual(first.answer, "A")
        self.assertEqual(second.answer, "D")
        self.assertIn("SECOND QUESTION", backend.calls[1]["prompt"])
        self.assertNotIn("FIRST QUESTION", backend.calls[1]["prompt"])
        self.assertEqual([call["stage"] for call in backend.calls], [
            "adaptive_scout", "adaptive_scout", "adaptive_reader"
        ])
        self.assertEqual(second.metadata["visual_tokens"], 1700)
        self.assertTrue(second.metadata["escalated"])


if __name__ == "__main__":
    unittest.main()
