import unittest

from PIL import Image

from src.contracts import CallResult
from src.policies import run_policy


class StubBackend:
    def __init__(self, scout_texts=None, actual_tokens=None, choice_logits=None, reader_text="B"):
        self.scout_texts = list(scout_texts or [])
        self.actual_tokens = actual_tokens
        self.choice_logits = choice_logits or {"A": 2.0, "B": 1.0, "C": 0.0, "D": -1.0}
        self.reader_text = reader_text
        self.calls = []

    def infer(self, *, views, prompt, stage, max_new_tokens):
        call_record = {
            "views": views,
            "prompt": prompt,
            "stage": stage,
            "max_new_tokens": max_new_tokens,
        }
        self.calls.append(call_record)
        if stage == "scout":
            text = self.scout_texts.pop(0) if self.scout_texts else 'A\n{"task":"attribute","evidence":"insufficient","boxes":[[100,100,300,300]]}'
        else:
            text = self.reader_text
        actual = self.actual_tokens if self.actual_tokens is not None else sum(view.token_limit for view in views)
        return CallResult(
            text=text,
            answer=text.splitlines()[0].strip()[:1],
            choice_logits=self.choice_logits,
            usage={"visual_tokens": actual},
        )


def make_config(name, limit, *, padding=0.15, early_stop=False):
    if name == "global":
        scout, global_tokens, local = 0, limit, 0
    elif name == "uniform":
        scout, global_tokens, local = 0, 256, limit - 256
    else:
        scout, global_tokens, local = 512, 256, 1152 if limit == 2048 else 3200
    return {
        "policy": {
            "name": name,
            "scout_tokens": scout,
            "reader_global_tokens": global_tokens,
            "reader_local_tokens": local,
            "padding": padding,
            "min_short_side_fraction": 0.05,
            "bbox_bounds_tolerance": 50,
            "near_duplicate_iou": 0.9,
            "early_stop": early_stop,
            "early_stop_thresholds": {"min_probability": 0.8, "min_margin": 0.25},
        },
        "budget": {"limit": limit, "instance_limit": limit},
        "inference": {"scout_max_new_tokens": 128, "reader_max_new_tokens": 1},
    }


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (400, 200), "white")
        self.question = "Which object has the marked color?"
        self.choices = {"A": "red", "B": "blue", "C": "green", "D": "yellow"}

    def test_global_and_uniform_use_reported_visual_tokens_within_budget(self):
        for name, limit in (("global", 2048), ("uniform", 2048), ("uniform", 4096)):
            with self.subTest(policy=name, limit=limit):
                backend = StubBackend()
                result = run_policy(self.image, self.question, self.choices, backend, make_config(name, limit))
                self.assertEqual(result.answer, "B")
                self.assertLessEqual(result.metadata["visual_tokens"], limit)
                self.assertEqual(result.metadata["visual_tokens"], sum(v.token_limit for v in backend.calls[0]["views"]))
                self.assertEqual(len(result.calls), 1)
                if name == "uniform":
                    self.assertEqual(len(backend.calls[0]["views"]), 5)
                    self.assertTrue(all(view.image.info["source_size"] == self.image.size for view in backend.calls[0]["views"]))

    def test_relation_reader_keeps_global_and_two_original_coordinate_crops(self):
        scout = 'A\n{"task":"relation","evidence":"insufficient","boxes":[[100,250,250,750],[700,250,850,750]]}'
        backend = StubBackend([scout])
        result = run_policy(self.image, self.question, self.choices, backend, make_config("fixed_crop", 2048))
        reader = backend.calls[1]
        self.assertEqual([view.label for view in reader["views"]], ["overview", "crop_1", "crop_2"])
        self.assertEqual([view.token_limit for view in reader["views"]], [256, 576, 576])
        for view in reader["views"][1:]:
            self.assertEqual(view.image.info["source_size"], (400, 200))
            self.assertEqual(view.image.info["source_bbox"], view.bbox)
        self.assertIn("x1=", reader["prompt"])
        self.assertIn("View 0: overview", reader["prompt"])
        self.assertIn("View 1: crop", reader["prompt"])
        self.assertNotIn("insufficient", reader["prompt"])
        self.assertEqual(result.metadata["visual_tokens"], 512 + 256 + 1152)
        self.assertEqual(result.metadata["observation_mode"], "guided_crops")

    def test_invalid_bbox_falls_back_to_global_plus_four_tiles(self):
        scout = 'D\n{"task":"attribute","evidence":"unknown","boxes":[[9000,100,9500,500]]}'
        backend = StubBackend([scout])
        result = run_policy(self.image, self.question, self.choices, backend, make_config("fixed_crop", 2048))
        reader_views = backend.calls[1]["views"]
        self.assertEqual(len(reader_views), 5)
        self.assertEqual([view.token_limit for view in reader_views], [256, 288, 288, 288, 288])
        self.assertEqual(result.metadata["observation_mode"], "fallback_tiles")
        self.assertEqual(result.metadata["fallback_reason"], "invalid_box")
        self.assertLessEqual(result.metadata["visual_tokens"], 2048)

    def test_count_task_uses_coverage_fallback_even_if_boxes_are_returned(self):
        scout = 'A\n{"task":"count","evidence":"sufficient","boxes":[[100,100,300,300]]}'
        backend = StubBackend([scout])
        result = run_policy(self.image, self.question, self.choices, backend, make_config("fixed_crop", 2048))
        self.assertEqual(result.metadata["fallback_reason"], "count_uses_coverage_fallback")
        self.assertEqual(len(backend.calls[1]["views"]), 5)

    def test_instances_do_not_reuse_prompts_or_boxes(self):
        left = 'A\n{"task":"attribute","evidence":"insufficient","boxes":[[50,100,250,900]]}'
        right = 'A\n{"task":"attribute","evidence":"insufficient","boxes":[[750,100,950,900]]}'
        backend = StubBackend([left, right])
        first = run_policy(self.image, "FIRST INSTANCE TOKEN", self.choices, backend, make_config("fixed_crop", 2048))
        first_box = first.metadata["crop_boxes"][0]
        second = run_policy(self.image, "SECOND INSTANCE TOKEN", self.choices, backend, make_config("fixed_crop", 2048))
        second_box = second.metadata["crop_boxes"][0]
        self.assertNotEqual(first_box, second_box)
        self.assertIn("SECOND INSTANCE TOKEN", backend.calls[3]["prompt"])
        self.assertNotIn("FIRST INSTANCE TOKEN", backend.calls[3]["prompt"])
        self.assertNotIn("insufficient", backend.calls[3]["prompt"])

    def test_optional_gate_is_off_by_default_and_requires_evidence_and_logits(self):
        scout = 'A\n{"task":"attribute","evidence":"sufficient","boxes":[]}'
        backend = StubBackend([scout])
        config = make_config("fixed_crop", 2048)
        result = run_policy(self.image, self.question, self.choices, backend, config)
        self.assertFalse(result.metadata["early_stopped"])
        self.assertEqual(len(result.calls), 2)

        config["policy"]["early_stop"] = True
        backend = StubBackend([scout], choice_logits={"A": 8.0, "B": 0.0, "C": 0.0, "D": 0.0})
        result = run_policy(self.image, self.question, self.choices, backend, config)
        self.assertTrue(result.metadata["early_stopped"])
        self.assertEqual(result.metadata["early_stop_reason"], "gate_passed")
        self.assertEqual(len(result.calls), 1)

    def test_backend_budget_overrun_is_asserted(self):
        backend = StubBackend(actual_tokens=2049)
        with self.assertRaises(AssertionError):
            run_policy(self.image, self.question, self.choices, backend, make_config("global", 2048))

    def test_reader_uses_same_call_logits_when_output_has_no_strict_answer_pattern(self):
        backend = StubBackend(
            reader_text="I can see option A in the scene.",
            choice_logits={"A": 0.0, "B": 1.0, "C": 5.0, "D": 2.0},
        )
        result = run_policy(self.image, self.question, self.choices, backend, make_config("global", 2048))
        self.assertEqual(result.answer, "C")
        self.assertEqual(result.metadata["parse_status"], "choice_logits")


if __name__ == "__main__":
    unittest.main()
