import copy
import re
import unittest
from pathlib import Path

import yaml
from PIL import Image

from src.contracts import CallResult
from src.policies import run_policy


ROOT = Path(__file__).resolve().parents[1]
SEMANTIC = r"\b(position|relative|relation|left|right|front|behind|between|closer|further|farther|nearest)\b"
RESOLUTION = r"\b(text|written|printed|read|number|license|plate|sign|word|letter|phone|digit|label|brand)\b"


def routing_config(kind="semantic"):
    return yaml.safe_load((ROOT / "configs" / f"question_route_{kind}_4k.yaml").read_text())


class RoutingBackend:
    def __init__(self, observation="The boat is blue.\nAnswer: C", fail_stage=None, overrun_stage=None):
        self.observation = observation
        self.fail_stage = fail_stage
        self.overrun_stage = overrun_stage
        self.calls = []

    def infer(self, *, views, prompt, stage, max_new_tokens, answer_mode="choice_first"):
        self.calls.append(dict(views=views, prompt=prompt, stage=stage,
                               max_new_tokens=max_new_tokens, answer_mode=answer_mode))
        if stage == self.fail_stage:
            raise RuntimeError("selected child failed")
        text = self.observation if stage == "evidence" else "D" if stage == "evidence_reader" else "B"
        return CallResult(
            text=text,
            answer=None if answer_mode == "free_text" else text,
            choice_logits={"A": 100.0, "B": 0.0, "C": 0.0, "D": 0.0},
            usage={"visual_tokens": sum(view.token_limit for view in views)
                   + (1 if stage == self.overrun_stage else 0)},
        )


class QuestionRoutingTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (400, 200))
        self.choices = ["red", "green", "white", "blue"]

    def run_route(self, backend, question="Which boat is blue?", config=None, choices=None):
        return run_policy(self.image, question, self.choices if choices is None else choices,
                          backend, routing_config() if config is None else config)

    def test_configs_pin_model_patterns_and_enclosing_budgets(self):
        for kind, pattern, instance_cap in [("semantic", SEMANTIC, 4096), ("resolution", RESOLUTION, 6144)]:
            with self.subTest(kind=kind):
                config = routing_config(kind)
                self.assertEqual(config["model"]["id"], "Qwen/Qwen3-VL-2B-Instruct")
                self.assertEqual(config["model"]["revision"], "89644892e4d85e24eaac8bacfd4f463576704203")
                self.assertEqual(config["policy"]["question_pattern"], pattern)
                self.assertEqual(config["budget"], {"limit": 4096, "instance_limit": instance_cap})

    def test_semantic_match_runs_only_existing_contrast_global(self):
        backend = RoutingBackend()
        question = "Which boat is on the LEFT?"
        result = self.run_route(backend, question)
        call = backend.calls[0]
        self.assertEqual(result.answer, "B")
        self.assertEqual([item["stage"] for item in backend.calls], ["global"])
        self.assertEqual((call["answer_mode"], call["max_new_tokens"]), ("choice_first", 1))
        self.assertEqual([view.token_limit for view in call["views"]], [4096])
        template = (ROOT / "prompts/improve_global_contrast.txt").read_text()
        choices = "A. red\nB. green\nC. white\nD. blue"
        self.assertEqual(call["prompt"], template.format(question=question, choices=choices))
        self.assertEqual(result.metadata["question_routing"]["matched_text"], "LEFT")
        span = result.metadata["question_routing"]["match_span"]
        self.assertEqual(question[slice(*span)], "LEFT")
        self.assertEqual(result.metadata["routed_policy"], "global")

    def test_semantic_nonmatch_runs_only_existing_joint(self):
        backend = RoutingBackend()
        question = "Which boat is blue?"
        result = self.run_route(backend, question)
        call = backend.calls[0]
        self.assertEqual(result.answer, "C")
        self.assertEqual([item["stage"] for item in backend.calls], ["evidence"])
        self.assertEqual((call["answer_mode"], call["max_new_tokens"]), ("free_text", 160))
        self.assertEqual([view.token_limit for view in call["views"]], [4096])
        template = (ROOT / "prompts/evidence_joint.txt").read_text()
        self.assertEqual(call["prompt"], template.format(question=question,
                         choices="A. red\nB. green\nC. white\nD. blue"))
        self.assertEqual(result.metadata["routed_policy"], "global_evidence")
        route = result.metadata["question_routing"]
        self.assertEqual(route["branch"], "default")
        self.assertIsNone(route["matched_text"])
        self.assertIsNone(route["match_span"])

    def test_semantic_words_are_case_insensitive_and_use_word_boundaries(self):
        for word in ["POSITION", "relative", "relation", "left", "right", "front", "behind",
                     "between", "closer", "further", "farther", "nearest"]:
            with self.subTest(word=word):
                result = self.run_route(RoutingBackend(), f"What is {word}? ")
                self.assertEqual(result.metadata["question_routing"]["branch"], "matched")
        for question in ["What is bright?", "What is leftmost?", "What is nearestside?", "What is the relationship?"]:
            with self.subTest(question=question):
                result = self.run_route(RoutingBackend(), question)
                self.assertEqual(result.metadata["question_routing"]["branch"], "default")

    def test_choice_words_and_option_reordering_do_not_change_routing(self):
        options = ["left", "right", "behind", "between"]
        for choices in [options, list(reversed(options)), dict(zip("ABCD", options))]:
            with self.subTest(choices=choices):
                result = self.run_route(RoutingBackend(), choices=choices)
                self.assertEqual(result.metadata["question_routing"]["branch"], "default")

    def test_resolution_uses_single_global_6144_or_3072_joint(self):
        for question, cap, branch in [("What does the SIGN say?", 6144, "matched"),
                                      ("Which boat is blue?", 3072, "default"),
                                      ("Which object is signed?", 3072, "default")]:
            with self.subTest(question=question):
                backend = RoutingBackend()
                result = self.run_route(backend, question, routing_config("resolution"))
                self.assertEqual(len(backend.calls), 1)
                call = backend.calls[0]
                self.assertEqual((call["stage"], call["answer_mode"], call["max_new_tokens"]),
                                 ("evidence", "free_text", 160))
                self.assertEqual(len(call["views"]), 1)
                self.assertIsNone(call["views"][0].bbox)
                self.assertEqual(call["views"][0].token_limit, cap)
                self.assertEqual(result.metadata["visual_tokens"], cap)
                self.assertEqual(result.metadata["budget_limit"], 6144)
                self.assertEqual(result.metadata["routed_budget_limit"], cap)
                self.assertEqual(result.metadata["question_routing"]["branch"], branch)

    def test_reading_vocabulary_has_no_plural_or_related_word_expansion(self):
        pattern = re.compile(routing_config("resolution")["policy"]["question_pattern"], re.IGNORECASE)
        for word in ["text", "written", "printed", "read", "number", "license", "plate", "sign",
                     "word", "letter", "phone", "digit", "label", "brand"]:
            self.assertIsNotNone(pattern.search(word.upper()))
        for word in ["numbers", "signs", "letters", "reading", "branded", "signature", "address", "logo"]:
            self.assertIsNone(pattern.search(word))

    def test_malformed_joint_preserves_both_calls_and_zero_visual_reader(self):
        backend = RoutingBackend(observation="Current boat is blue.")
        result = self.run_route(backend)
        self.assertEqual(result.answer, "D")
        self.assertEqual([item["stage"] for item in backend.calls], ["evidence", "evidence_reader"])
        self.assertEqual([item["usage"]["visual_tokens"] for item in result.calls], [4096, 0])
        self.assertEqual(result.metadata["call_count"], 2)
        self.assertEqual(result.metadata["visual_tokens"], 4096)
        self.assertEqual(result.metadata["parse_status"], "text_reader_text")
        self.assertEqual(backend.calls[1]["views"], [])
        self.assertIn("Current boat is blue.", backend.calls[1]["prompt"])

    def test_selected_child_failure_never_invokes_another_child(self):
        for question, stage in [("Which boat is on the left?", "global"), ("Which boat is blue?", "evidence")]:
            with self.subTest(stage=stage):
                backend = RoutingBackend(fail_stage=stage)
                with self.assertRaisesRegex(RuntimeError, "selected child failed"):
                    self.run_route(backend, question)
                self.assertEqual([call["stage"] for call in backend.calls], [stage])

    def test_instances_keep_only_their_current_question_and_observation(self):
        backend = RoutingBackend(observation="FIRST boat. ")
        config = routing_config()
        original = copy.deepcopy(config)
        first = self.run_route(backend, "FIRST object color?", config)
        backend.observation = "SECOND boat. "
        second = self.run_route(backend, "SECOND object color?", config)
        third = self.run_route(backend, "THIRD object on the right?", config)
        self.assertEqual([first.metadata["call_count"], second.metadata["call_count"], third.metadata["call_count"]], [2, 2, 1])
        self.assertIn("SECOND boat.", backend.calls[3]["prompt"])
        self.assertNotIn("FIRST", backend.calls[3]["prompt"])
        self.assertNotIn("SECOND", backend.calls[4]["prompt"])
        self.assertEqual(third.metadata["question_routing"]["branch"], "matched")
        self.assertEqual(config, original)

    def test_invalid_regex_and_question_type_fail_before_model_calls(self):
        for pattern in [None, "", " ", "[", "a*"]:
            with self.subTest(pattern=pattern):
                config = routing_config()
                config["policy"]["question_pattern"] = pattern
                backend = RoutingBackend()
                with self.assertRaises(ValueError):
                    self.run_route(backend, config=config)
                self.assertEqual(backend.calls, [])
        backend = RoutingBackend()
        with self.assertRaisesRegex(TypeError, "question must be a string"):
            self.run_route(backend, question=None)
        self.assertEqual(backend.calls, [])

    def test_invalid_unselected_child_structure_or_recursion_fails_before_calls(self):
        for alteration in ["missing", "nonmapping", "recursive", "model", "path", "bad_inference"]:
            with self.subTest(alteration=alteration):
                config = routing_config()
                child = config["policy"]["matched"]
                if alteration == "missing":
                    del config["policy"]["matched"]
                elif alteration == "nonmapping":
                    config["policy"]["matched"] = "configs/improve_global_contrast_4k.yaml"
                elif alteration == "recursive":
                    child["policy"]["name"] = "question_routed"
                    child["policy"]["matched"] = child
                elif alteration in {"model", "path"}:
                    child[alteration] = "different-model-or-config"
                else:
                    child["inference"] = []
                backend = RoutingBackend()
                with self.assertRaises((ValueError, TypeError)):
                    self.run_route(backend, config=config)
                self.assertEqual(backend.calls, [])

    def test_nonfinite_noninteger_or_excess_child_caps_fail_before_calls(self):
        for value in [True, 0, -1, 4096.0, float("inf"), float("nan"), 4097]:
            with self.subTest(value=value):
                config = routing_config()
                config["policy"]["matched"]["policy"]["reader_global_tokens"] = value
                backend = RoutingBackend()
                with self.assertRaises((ValueError, AssertionError)):
                    self.run_route(backend, config=config)
                self.assertEqual(backend.calls, [])
        for field, value in [("instance_limit", 4097), ("limit", 2048)]:
            config = routing_config()
            config["policy"]["matched"]["budget"][field] = value
            backend = RoutingBackend()
            with self.assertRaises((ValueError, AssertionError)):
                self.run_route(backend, config=config)
            self.assertEqual(backend.calls, [])

    def test_invalid_unselected_generation_limit_or_prompt_fails_before_calls(self):
        for field, value in [("reader_max_new_tokens", float("inf")), ("reader_max_new_tokens", True),
                             ("prompt_template", "../README.md")]:
            with self.subTest(field=field, value=value):
                config = routing_config()
                child = config["policy"]["matched"]
                child["policy" if field == "prompt_template" else "inference"][field] = value
                backend = RoutingBackend()
                with self.assertRaises(ValueError):
                    self.run_route(backend, config=config)
                self.assertEqual(backend.calls, [])

    def test_actual_visual_overrun_is_rejected_without_rerouting(self):
        for stage, observation in [("evidence", "Answer: C"), ("evidence_reader", "No terminal answer.")]:
            with self.subTest(stage=stage):
                backend = RoutingBackend(observation=observation, overrun_stage=stage)
                with self.assertRaisesRegex(AssertionError, "capped at"):
                    self.run_route(backend)
                self.assertEqual([call["stage"] for call in backend.calls],
                                 ["evidence"] if stage == "evidence" else ["evidence", "evidence_reader"])


if __name__ == "__main__":
    unittest.main()
