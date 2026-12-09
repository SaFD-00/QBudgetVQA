"""Region-only localization contract, original crops, and cumulative accounting."""

import json
import unittest
from pathlib import Path

import yaml
from PIL import Image

from src.contracts import CallResult
from src.output_parser import RegionOutput, parse_region_output
from src.policies import run_policy

ROOT = Path(__file__).resolve().parents[1]


class RawBackend:
    def __init__(self, outputs, actual_tokens=None):
        self.outputs = iter(outputs)
        self.actual_tokens = iter(actual_tokens) if actual_tokens is not None else None
        self.calls = []

    def infer(self, *, views, prompt, stage, max_new_tokens, answer_mode="choice_first"):
        self.calls.append(dict(views=views, prompt=prompt, stage=stage,
                               max_new_tokens=max_new_tokens, answer_mode=answer_mode))
        text = next(self.outputs) if stage == "raw_localize" else "D"
        actual = (next(self.actual_tokens) if self.actual_tokens is not None
                  else sum(view.token_limit for view in views))
        return CallResult(text=text, answer=None, choice_logits={}, usage={"visual_tokens": actual})


def config(variant="matched_2k"):
    return yaml.safe_load((ROOT / f"configs/localize_raw_{variant}.yaml").read_text())


def region(task="attribute", boxes=None):
    return json.dumps({"task": task, "boxes": boxes if boxes is not None else [[100, 100, 300, 700]]})


class RegionParserTests(unittest.TestCase):
    def test_region_only_type_has_no_answer_or_evidence(self):
        parsed = parse_region_output(region())
        self.assertIsInstance(parsed, RegionOutput)
        self.assertEqual(parsed.boxes, ((100.0, 100.0, 300.0, 700.0),))
        self.assertFalse(hasattr(parsed, "answer"))
        self.assertFalse(hasattr(parsed, "evidence"))
        self.assertFalse(parsed.format_normalized)
        self.assertEqual(parse_region_output(region(boxes=[])).boxes, ())

    def test_shared_unambiguous_box_normalizations(self):
        cases = [
            '{"task":"text","boxes":[1,2,3,4]}',
            '{"task":"text","boxes":[[[1,2,3,4]]]}',
            '{"task":"text","boxes":[[[1,2,3,4]]}',
            '```json\n{"task":"text","boxes":[[1,2,3,4]]}\n```',
        ]
        for text in cases:
            with self.subTest(text=text):
                parsed = parse_region_output(text)
                self.assertEqual(parsed.boxes, ((1.0, 2.0, 3.0, 4.0),))
                self.assertTrue(parsed.format_normalized)
        self.assertEqual(parse_region_output('{"task":"other","boxes":[[]]}').boxes, ())

    def test_schema_rejects_answers_prose_duplicates_and_bad_coordinates(self):
        bad = [
            'A\n' + region(), region() + '\nExplanation',
            '{"task":"text","boxes":[],"answer":"A"}',
            '{"task":"text","evidence":"unknown","boxes":[]}',
            '{"task":"text","task":"other","boxes":[]}',
            '{"task":"unknown","boxes":[]}',
            '{"task":[],"boxes":[]}',
            '{"task":"text","boxes":[[1,2,3,NaN]]}',
            '{"task":"text","boxes":[[1,2,3,Infinity]]}',
            '{"task":"text","boxes":[[true,2,3,4]]}',
            '{"task":"text","boxes":[[3,2,1,4]]}',
            '{"task":"text","boxes":[[[1,2,3]]}',
            '{"task":"text","boxes":[[[1,2,3,4]],"extra":1}',
            region(boxes=[[1, 2, 3, 4]] * 3), None,
        ]
        for text in bad:
            with self.subTest(text=text):
                self.assertIsNone(parse_region_output(text))


class RawLocalizationPolicyTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (400, 200))
        self.image.putdata([(x % 256, y % 256, (x + y) % 256)
                            for y in range(200) for x in range(400)])
        self.question = "What is held by the girl wearing pink?"
        self.choices = ["OPTION_ALPHA", "OPTION_BETA", "OPTION_GAMMA", "OPTION_DELTA"]

    def run_raw(self, output, settings=None, actual_tokens=None):
        backend = RawBackend([output], actual_tokens)
        result = run_policy(self.image, self.question, self.choices, backend, settings or config())
        return result, backend

    def test_scout_sees_question_without_choices_and_uses_free_text(self):
        result, backend = self.run_raw(region())
        scout, reader = backend.calls
        self.assertEqual(scout["stage"], "raw_localize")
        self.assertEqual(scout["answer_mode"], "free_text")
        self.assertIn(self.question, scout["prompt"])
        self.assertEqual(len(scout["views"]), 1)
        self.assertIsNone(scout["views"][0].bbox)
        for option in self.choices:
            self.assertNotIn(option, scout["prompt"])
            self.assertIn(option, reader["prompt"])
        self.assertEqual(reader["answer_mode"], "choice_first")
        self.assertEqual(reader["max_new_tokens"], 1)
        self.assertNotIn('"task"', reader["prompt"])
        self.assertEqual(result.answer, "D")
        self.assertEqual(result.metadata["scout_schema"], "region_only")

    def test_reader_has_original_overview_and_exact_source_pixels_with_padding(self):
        result, backend = self.run_raw(region())
        overview, crop = backend.calls[1]["views"]
        self.assertIsNone(overview.bbox)
        self.assertEqual(overview.image.size, self.image.size)
        self.assertEqual(overview.image.tobytes(), self.image.tobytes())
        self.assertEqual(crop.bbox, (28, 2, 132, 158))
        self.assertEqual(crop.image.info["source_size"], self.image.size)
        self.assertEqual(crop.image.info["source_bbox"], crop.bbox)
        self.assertEqual(crop.image.tobytes(), self.image.crop(crop.bbox).tobytes())
        self.assertEqual([overview.token_limit, crop.token_limit], [256, 1152])
        self.assertIn("x1=28, y1=2, x2=132, y2=158", backend.calls[1]["prompt"])
        self.assertEqual(result.metadata["observation_mode"], "guided_crops")

    def test_relation_two_objects_get_two_distinct_original_crops(self):
        output = region("relation", [[100, 100, 250, 700], [700, 100, 900, 700]])
        result, backend = self.run_raw(output)
        views = backend.calls[1]["views"]
        self.assertEqual([view.token_limit for view in views], [256, 576, 576])
        self.assertEqual(len(result.metadata["crop_boxes"]), 2)
        self.assertNotEqual(views[1].bbox, views[2].bbox)
        for view in views[1:]:
            self.assertEqual(view.image.tobytes(), self.image.crop(view.bbox).tobytes())

    def test_failures_get_one_budgeted_coverage_observation(self):
        cases = [
            ("broken JSON with OPTION_LEAK", "invalid_scout_output"),
            (region(boxes=[]), "no_localized_boxes"),
            (region(boxes=[[9000, 0, 9500, 500]]), "invalid_box"),
            (region("count"), "count_uses_coverage_fallback"),
            (region("relation"), "relation_requires_two_distinct_boxes"),
            (region("relation", [[100, 100, 300, 700]] * 2), "relation_requires_two_distinct_boxes"),
        ]
        for output, reason in cases:
            with self.subTest(reason=reason):
                result, backend = self.run_raw(output)
                self.assertEqual(len(backend.calls), 2)
                self.assertEqual(result.metadata["fallback_reason"], reason)
                self.assertEqual(result.metadata["observation_mode"], "fallback_tiles")
                self.assertEqual([v.token_limit for v in backend.calls[1]["views"]], [256] + [288] * 4)
                self.assertNotIn("OPTION_LEAK", backend.calls[1]["prompt"])
                self.assertEqual(result.metadata["visual_tokens"], 1920)

    def test_actual_costs_include_both_calls_even_for_malformed_scout(self):
        result, _ = self.run_raw("malformed", actual_tokens=[480, 1296])
        self.assertEqual(result.metadata["visual_tokens"], 1776)
        self.assertEqual(sum(call["usage"]["visual_tokens"] for call in result.calls), 1776)
        self.assertEqual(result.metadata["call_count"], 2)

    def test_planned_and_actual_overruns_are_asserted(self):
        settings = config()
        settings["budget"]["instance_limit"] = 1919
        backend = RawBackend([region()])
        with self.assertRaises(AssertionError):
            run_policy(self.image, self.question, self.choices, backend, settings)
        self.assertEqual(backend.calls, [])
        for costs in ([513], [512, 1409]):
            with self.subTest(costs=costs), self.assertRaises(AssertionError):
                self.run_raw(region(), actual_tokens=costs)

    def test_four_prespecified_configs_keep_model_and_budget_controls(self):
        expected = {"matched_2k": (2048, 256, 1152, 1920),
                    "matched_4k": (4096, 256, 3200, 3968),
                    "context_2k": (2048, 512, 1024, 2048),
                    "context_4k": (4096, 1024, 2560, 4096)}
        for variant, (limit, global_cap, local_cap, total) in expected.items():
            with self.subTest(variant=variant):
                settings = config(variant)
                result, backend = self.run_raw(region(), settings)
                self.assertEqual(settings["model"]["dtype"], "bfloat16")
                self.assertEqual(settings["model"]["revision"], "89644892e4d85e24eaac8bacfd4f463576704203")
                self.assertEqual(settings["policy"]["padding"], 0.15)
                self.assertEqual([v.token_limit for v in backend.calls[1]["views"]], [global_cap, local_cap])
                self.assertEqual(result.metadata["visual_tokens"], total)
                self.assertLessEqual(total, limit)

    def test_raw_scout_cannot_early_answer_even_if_gate_setting_is_enabled(self):
        settings = config()
        settings["policy"]["early_stop"] = True
        result, backend = self.run_raw(region(), settings)
        self.assertFalse(result.metadata["early_stopped"])
        self.assertEqual(len(backend.calls), 2)

    def test_instances_have_no_prompt_choice_or_box_state(self):
        backend = RawBackend([region(), region(boxes=[[700, 100, 900, 700]])])
        first = run_policy(self.image, "FIRST_QUESTION", self.choices, backend, config())
        current_choices = ["CURRENT_ONE", "CURRENT_TWO", "CURRENT_THREE", "CURRENT_FOUR"]
        second = run_policy(self.image, "SECOND_QUESTION", current_choices, backend, config())
        self.assertNotEqual(first.metadata["crop_boxes"], second.metadata["crop_boxes"])
        for call in backend.calls[2:]:
            self.assertIn("SECOND_QUESTION", call["prompt"])
            self.assertNotIn("FIRST_QUESTION", call["prompt"])
            self.assertNotIn("OPTION_ALPHA", call["prompt"])
        self.assertNotIn("CURRENT_ONE", backend.calls[2]["prompt"])
        self.assertIn("CURRENT_ONE", backend.calls[3]["prompt"])


if __name__ == "__main__":
    unittest.main()
