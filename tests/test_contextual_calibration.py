import copy
import tempfile
import unittest
from pathlib import Path

import yaml
from PIL import Image

from src.contracts import CallResult
from src.policies import run_policy
from src.run import DurableLedger, ledger_summary


ROOT = Path(__file__).resolve().parents[1]
OBSERVED = {"A": 10.0, "B": 9.0, "C": 2.0, "D": 1.0}
PRIOR = {"A": 8.0, "B": 0.0, "C": 0.0, "D": 0.0}
SEMANTIC = r"\b(position|relative|relation|left|right|front|behind|between|closer|further|farther|nearest)\b"


def calibration_config(kind="global", alpha=1.0, cap=2048):
    policy = {"name": "global", "reader_global_tokens": cap,
              "prompt_template": "global.txt", "prior_calibration_alpha": alpha}
    if kind == "clean":
        policy.update(name="global_evidence", evidence_mode="joint_clean_reader",
                      prompt_template="evidence_joint.txt", malformed_action="text_reader",
                      reader_prompt_template="evidence_clean_reader.txt")
    return {"policy": policy, "budget": {"limit": cap, "instance_limit": cap},
            "inference": {"reader_max_new_tokens": 1, "evidence_max_new_tokens": 160}}


def route_config(alpha=1.0):
    matched = calibration_config("global", alpha, 4096)
    matched["policy"]["prompt_template"] = "improve_global_contrast.txt"
    return {"policy": {"name": "question_routed", "question_pattern": SEMANTIC,
                       "matched": matched, "default": calibration_config("clean", alpha, 4096)},
            "budget": {"limit": 4096, "instance_limit": 4096}}


class CalibrationBackend:
    def __init__(self, on_event=None):
        self.calls = []
        self.results = []
        self.observation = "A green sign is visible.\nAnswer: A"
        self.observed_text = "D"
        self.prior_text = "A"
        self.observed_logits = copy.deepcopy(OBSERVED)
        self.prior_logits = copy.deepcopy(PRIOR)
        self.overrun_stage = None
        self.on_event = on_event

    def infer(self, *, views, prompt, stage, max_new_tokens, answer_mode="choice_first"):
        self.calls.append(dict(views=views, prompt=prompt, stage=stage,
                               max_new_tokens=max_new_tokens, answer_mode=answer_mode))
        index = len(self.calls)
        is_prior = stage in {"global_prior", "evidence_prior"}
        visual_tokens = sum(view.token_limit for view in views) + (stage == self.overrun_stage)
        usage = {"call_id": f"call-{index}", "stage": stage, "visual_tokens": visual_tokens,
                 "input_tokens": visual_tokens + 20 + index, "input_text_tokens": 20 + index,
                 "generated_tokens": 7 if stage == "evidence" else 1,
                 "latency_seconds": index / 10, "prompt": prompt,
                 "max_new_tokens": max_new_tokens, "answer_mode": answer_mode,
                 "num_beams": 1, "do_sample": False}
        if self.on_event:
            self.on_event({"event": "call_started", **usage})
            self.on_event({"event": "call_completed", **usage})
        result = CallResult(
            text=self.observation if stage == "evidence" else self.prior_text if is_prior else self.observed_text,
            answer=None if stage == "evidence" else self.prior_text if is_prior else self.observed_text,
            choice_logits={} if stage == "evidence" else copy.deepcopy(self.prior_logits if is_prior else self.observed_logits),
            usage=usage,
        )
        self.results.append(result)
        return result


class ContextualCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (400, 200))
        self.question = "What color is the sign?"
        self.choices = ["red", "green", "white", "yellow"]

    def run_calibrated(self, backend, config=None, question=None, choices=None):
        return run_policy(self.image, self.question if question is None else question,
                          self.choices if choices is None else choices, backend,
                          calibration_config() if config is None else config)

    def test_global_makes_same_prompt_no_image_prior_and_uses_raw_logit_difference(self):
        backend = CalibrationBackend()
        result = self.run_calibrated(backend)
        self.assertEqual(result.answer, "B")
        self.assertEqual([call["stage"] for call in backend.calls], ["global", "global_prior"])
        self.assertEqual(backend.calls[1]["views"], [])
        self.assertEqual(backend.calls[0]["prompt"], backend.calls[1]["prompt"])
        template = (ROOT / "prompts/global.txt").read_text()
        self.assertEqual(backend.calls[0]["prompt"], template.format(
            question=self.question, choices="A. red\nB. green\nC. white\nD. yellow"))
        for call in backend.calls:
            self.assertEqual((call["max_new_tokens"], call["answer_mode"]), (1, "choice_first"))
        calibration = result.metadata["prior_calibration"]
        self.assertEqual(calibration["corrected_scores"], {"A": 2.0, "B": 9.0, "C": 2.0, "D": 1.0})
        self.assertEqual(calibration["observed_logits"], OBSERVED)
        self.assertEqual(calibration["prior_logits"], PRIOR)
        self.assertEqual(calibration["prior_prompt"], backend.calls[1]["prompt"])
        # Preserve the exact original parsed answer even when a backend's text
        # disagrees with its raw-logit argmax; calibration never edits raw calls.
        self.assertEqual(calibration["observed_answer"], "D")
        self.assertEqual(calibration["observed_parse_status"], "text")
        self.assertEqual(calibration["prior_answer"], "A")
        self.assertEqual(result.calls, [call.to_dict() for call in backend.results])
        self.assertEqual(result.calls[0]["answer"], "D")
        self.assertEqual(result.calls[0]["text"], "D")
        self.assertEqual(result.metadata["parse_status"], "prior_calibrated_logits")

    def test_clean_calls_original_visual_then_clean_reader_then_na_prior(self):
        for cap in (2048, 4096):
            with self.subTest(cap=cap):
                backend = CalibrationBackend()
                result = self.run_calibrated(backend, calibration_config("clean", cap=cap))
                self.assertEqual(result.answer, "B")
                self.assertEqual([call["stage"] for call in backend.calls],
                                 ["evidence", "evidence_reader", "evidence_prior"])
                self.assertEqual([call["usage"]["visual_tokens"] for call in result.calls], [cap, 0, 0])
                self.assertEqual((backend.calls[0]["max_new_tokens"], backend.calls[0]["answer_mode"]),
                                 (160, "free_text"))
                choices_text = "A. red\nB. green\nC. white\nD. yellow"
                reader_template = (ROOT / "prompts/evidence_clean_reader.txt").read_text()
                self.assertEqual(backend.calls[1]["prompt"], reader_template.format(
                    question=self.question, choices=choices_text, evidence="A green sign is visible.\n"))
                self.assertEqual(backend.calls[2]["prompt"], reader_template.format(
                    question=self.question, choices=choices_text, evidence="N/A"))
                for call in backend.calls[1:]:
                    self.assertEqual(call["views"], [])
                    self.assertEqual((call["max_new_tokens"], call["answer_mode"]), (1, "choice_first"))
                self.assertEqual(result.calls[0]["text"], backend.observation)
                self.assertEqual(result.metadata["visual_answer"], "A")
                self.assertEqual(result.metadata["removed_answer_lines"], ["Answer: A"])
                self.assertEqual(result.metadata["reader_input"], backend.calls[1]["prompt"])
                self.assertEqual(result.metadata["prior_calibration"]["observed_answer"], "D")
                self.assertEqual(result.metadata["prior_calibration"]["observed_parse_status"], "text_reader_text")
                self.assertEqual(result.metadata["prior_calibration"]["prior_prompt"], backend.calls[2]["prompt"])
                self.assertEqual(result.metadata["visual_tokens"], cap)
                self.assertEqual(result.metadata["call_count"], 3)

    def test_alpha_half_zero_and_two_and_exact_tie_choose_deterministically(self):
        for alpha, expected in [(0, "A"), (0.5, "B"), (1, "B"), (2, "B")]:
            with self.subTest(alpha=alpha):
                backend = CalibrationBackend()
                result = self.run_calibrated(backend, calibration_config(alpha=alpha))
                self.assertEqual(result.answer, expected)
                self.assertEqual(len(backend.calls), 2)
        backend = CalibrationBackend()
        backend.prior_logits = copy.deepcopy(OBSERVED)
        result = self.run_calibrated(backend)
        self.assertEqual(result.answer, "A")
        self.assertEqual(result.metadata["prior_calibration"]["corrected_scores"], dict.fromkeys("ABCD", 0.0))
        self.assertEqual(result.metadata["prior_calibration"]["tie_break"], "ABCD")

    def test_constant_logit_offsets_do_not_change_final_answer(self):
        backend = CalibrationBackend()
        reference = self.run_calibrated(backend, calibration_config(alpha=0.5))
        backend.observed_logits = {key: value + 100 for key, value in OBSERVED.items()}
        backend.prior_logits = {key: value - 70 for key, value in PRIOR.items()}
        shifted = self.run_calibrated(backend, calibration_config(alpha=0.5))
        self.assertEqual(reference.answer, shifted.answer)

    def test_prior_is_recomputed_for_repeated_inputs_and_never_shared_between_instances(self):
        for kind, call_count, prior_index in [("global", 2, 1), ("clean", 3, 2)]:
            with self.subTest(kind=kind):
                backend = CalibrationBackend()
                config = calibration_config(kind)
                original = copy.deepcopy(config)
                first = self.run_calibrated(backend, config)
                backend.prior_logits = dict.fromkeys("ABCD", 0.0)
                second = self.run_calibrated(backend, config)
                self.assertEqual((first.answer, second.answer), ("B", "A"))
                backend.observation = "SECOND current observation.\nAnswer: B"
                third = self.run_calibrated(backend, config, question="SECOND question?",
                                            choices=["second1", "second2", "second3", "second4"])
                self.assertEqual(len(backend.calls), call_count * 3)
                self.assertEqual(len([call for call in backend.calls if call["stage"].endswith("_prior")]), 3)
                self.assertEqual(backend.calls[prior_index]["prompt"], backend.calls[call_count + prior_index]["prompt"])
                self.assertIn("SECOND question?", backend.calls[-1]["prompt"])
                self.assertIn("A. second1", backend.calls[-1]["prompt"])
                self.assertNotIn(self.question, backend.calls[-1]["prompt"])
                if kind == "clean":
                    self.assertNotIn("SECOND current observation", backend.calls[-1]["prompt"])
                    self.assertIn("SECOND current observation", third.metadata["reader_input"])
                self.assertEqual(config, original)

    def test_invalid_alpha_rejected_before_any_call(self):
        for kind in ("global", "clean"):
            for alpha in (-1, 2.01, True, False, float("nan"), float("inf"), -float("inf"), None, "0.5"):
                with self.subTest(kind=kind, alpha=alpha):
                    backend = CalibrationBackend()
                    with self.assertRaisesRegex(ValueError, "prior_calibration_alpha"):
                        self.run_calibrated(backend, calibration_config(kind, alpha))
                    self.assertEqual(backend.calls, [])

    def test_unsupported_policy_or_evidence_mode_rejected_before_any_call(self):
        for name in ("uniform", "fixed_crop", "raw_localized_crop", "adaptive_global", "question_routed"):
            config = calibration_config()
            config["policy"]["name"] = name
            backend = CalibrationBackend()
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "supports only"):
                self.run_calibrated(backend, config)
            self.assertEqual(backend.calls, [])
        for mode in ("joint", "caption_reader", "unknown"):
            config = calibration_config("clean")
            config["policy"]["evidence_mode"] = mode
            backend = CalibrationBackend()
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "supports only"):
                self.run_calibrated(backend, config)
            self.assertEqual(backend.calls, [])

    def test_calibrated_reader_must_generate_one_token_before_any_call(self):
        for kind in ("global", "clean"):
            for limit in (2, 0, True, float("inf")):
                config = calibration_config(kind)
                config["inference"]["reader_max_new_tokens"] = limit
                backend = CalibrationBackend()
                with self.subTest(kind=kind, limit=limit), self.assertRaises(ValueError):
                    self.run_calibrated(backend, config)
                self.assertEqual(backend.calls, [])

    def test_router_validates_invalid_unselected_calibration_before_any_call(self):
        for invalid_branch in ("matched", "default"):
            for alteration in ("alpha", "mode", "generation"):
                config = route_config()
                child = config["policy"][invalid_branch]
                if alteration == "alpha":
                    child["policy"]["prior_calibration_alpha"] = float("nan")
                elif alteration == "mode":
                    child["policy"].update(name="global_evidence", evidence_mode="joint")
                else:
                    child["inference"]["reader_max_new_tokens"] = 2
                question = "Which color?" if invalid_branch == "matched" else "Which is on the left?"
                backend = CalibrationBackend()
                with self.subTest(branch=invalid_branch, alteration=alteration), self.assertRaises(ValueError):
                    self.run_calibrated(backend, config, question=question)
                self.assertEqual(backend.calls, [])

    def test_router_runs_only_selected_calibrated_leaf_and_preserves_costs(self):
        for question, branch, stages in [
            ("Which is on the LEFT?", "matched", ["global", "global_prior"]),
            ("Which color?", "default", ["evidence", "evidence_reader", "evidence_prior"]),
        ]:
            with self.subTest(branch=branch):
                backend = CalibrationBackend()
                result = self.run_calibrated(backend, route_config(0.5), question=question)
                self.assertEqual([call["stage"] for call in backend.calls], stages)
                self.assertEqual(result.answer, "B")
                self.assertEqual(result.metadata["policy"], "question_routed")
                self.assertEqual(result.metadata["question_routing"]["branch"], branch)
                self.assertEqual(result.metadata["prior_calibration"]["alpha"], 0.5)
                self.assertEqual(result.metadata["visual_tokens"], 4096)
                self.assertEqual(result.metadata["call_count"], len(stages))
                if branch == "matched":
                    template = (ROOT / "prompts/improve_global_contrast.txt").read_text()
                    self.assertEqual(backend.calls[0]["prompt"], template.format(
                        question=question, choices="A. red\nB. green\nC. white\nD. yellow"))

    def test_all_call_costs_are_recorded_by_existing_durable_ledger(self):
        for kind, count in (("global", 2), ("clean", 3)):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                ledger = DurableLedger(Path(directory) / "events.jsonl", instance_limit=2048, total_limit=2048)
                ledger.instance_id, ledger.attempt = "current", "attempt"
                backend = CalibrationBackend(ledger.on_event)
                result = self.run_calibrated(backend, calibration_config(kind))
                usage = ledger_summary(ledger.events)
                self.assertEqual(usage["visual_tokens"], 2048)
                self.assertEqual(usage["calls"], count)
                self.assertEqual(usage["unresolved_calls"], 0)
                for field in ("generated_tokens", "input_tokens", "input_text_tokens", "latency_seconds"):
                    self.assertAlmostEqual(usage[field], sum(call["usage"][field] for call in result.calls))
                self.assertEqual(usage["input_text_tokens"], sum(20 + index for index in range(1, count + 1)))

    def test_missing_or_nonfinite_logits_fail_after_all_completed_call_costs_are_charged(self):
        bad_values = [{"A": 1.0, "B": 0.0, "C": 0.0}, None, "not logits"]
        bad_values += [{**OBSERVED, "D": value} for value in (True, None, float("nan"), float("inf"), -float("inf"))]
        for kind, count in (("global", 2), ("clean", 3)):
            for role in ("observed", "prior"):
                for logits in bad_values:
                    with self.subTest(kind=kind, role=role, logits=logits), tempfile.TemporaryDirectory() as directory:
                        ledger = DurableLedger(Path(directory) / "events.jsonl", instance_limit=2048, total_limit=2048)
                        ledger.instance_id, ledger.attempt = "current", "attempt"
                        backend = CalibrationBackend(ledger.on_event)
                        setattr(backend, f"{role}_logits", logits)
                        with self.assertRaisesRegex(ValueError, "finite raw A-D logits"):
                            self.run_calibrated(backend, calibration_config(kind))
                        usage = ledger_summary(ledger.events)
                        self.assertEqual(usage["calls"], count)
                        self.assertEqual(usage["visual_tokens"], 2048)
                        self.assertEqual(usage["unresolved_calls"], 0)
                        self.assertGreater(usage["latency_seconds"], 0)
                        self.assertEqual(len(backend.calls), count)

    def test_nonfinite_corrected_scores_are_rejected_after_both_calls(self):
        backend = CalibrationBackend()
        backend.observed_logits["A"] = 1e308
        backend.prior_logits["A"] = -1e308
        with self.assertRaisesRegex(ValueError, "non-finite corrected"):
            self.run_calibrated(backend, calibration_config(alpha=2))
        self.assertEqual(len(backend.calls), 2)

    def test_prior_call_cannot_report_nonzero_visual_usage(self):
        for kind, stage, count in (("global", "global_prior", 2), ("clean", "evidence_prior", 3)):
            backend = CalibrationBackend()
            backend.overrun_stage = stage
            with self.subTest(kind=kind), self.assertRaisesRegex(AssertionError, "capped at 0"):
                self.run_calibrated(backend, calibration_config(kind))
            self.assertEqual(len(backend.calls), count)

    def test_absent_alpha_preserves_original_global_joint_caption_and_clean_metadata(self):
        for mode in ("global", "joint", "caption_reader", "joint_clean_reader"):
            with self.subTest(mode=mode):
                config = calibration_config("global" if mode == "global" else "clean")
                del config["policy"]["prior_calibration_alpha"]
                if mode != "global":
                    config["policy"]["evidence_mode"] = mode
                    if mode != "joint_clean_reader":
                        del config["policy"]["reader_prompt_template"]
                backend = CalibrationBackend()
                result = self.run_calibrated(backend, config)
                expected = {"policy": "global" if mode == "global" else "global_evidence",
                            "budget_limit": 2048, "visual_tokens": 2048,
                            "call_count": 1 if mode in {"global", "joint"} else 2,
                            "parse_status": "text" if mode == "global" else
                            "marked_evidence_answer" if mode == "joint" else "text_reader_text"}
                if mode != "global":
                    expected.update(evidence_mode=mode, text_reader_used=mode != "joint", malformed_action="text_reader")
                if mode == "joint_clean_reader":
                    expected.update(visual_answer="A", removed_answer_lines=["Answer: A"],
                                    reader_evidence="A green sign is visible.\n", reader_evidence_empty=False,
                                    reader_input=backend.calls[1]["prompt"])
                self.assertEqual(result.metadata, expected)
                self.assertEqual(result.answer, "A" if mode == "joint" else "D")
                self.assertEqual(len(backend.calls), expected["call_count"])
                self.assertFalse(any(call["stage"].endswith("_prior") for call in backend.calls))
                self.assertEqual(result.calls, [call.to_dict() for call in backend.results])

    def test_twelve_prospective_configs_pin_checkpoint_budgets_prompts_and_alpha(self):
        names = []
        for size, cap in (("2k", 2048), ("4k", 4096)):
            for label, alpha in (("half", 0.5), ("one", 1.0)):
                for kind in ("global", "clean"):
                    name = f"calibrated_{kind}_{label}_{size}"
                    names.append(name)
                    config = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
                    self.assertEqual(config["experiment"]["name"], name)
                    self.assertEqual(config["budget"], {"limit": cap, "instance_limit": cap})
                    self.assertEqual(config["policy"]["reader_global_tokens"], cap)
                    self.assertEqual(config["policy"]["prior_calibration_alpha"], alpha)
                    self.assertEqual(config["inference"]["reader_max_new_tokens"], 1)
                    self.assertEqual(config["model"], {"id": "Qwen/Qwen3-VL-2B-Instruct",
                        "revision": "89644892e4d85e24eaac8bacfd4f463576704203", "dtype": "bfloat16", "attention": "sdpa"})
                    if kind == "global":
                        self.assertEqual(config["policy"]["prompt_template"], "global.txt")
                    else:
                        self.assertEqual(config["policy"]["evidence_mode"], "joint_clean_reader")
                        self.assertEqual(config["policy"]["prompt_template"], "evidence_joint.txt")
                        self.assertEqual(config["policy"]["reader_prompt_template"], "evidence_clean_reader.txt")
                        self.assertEqual(config["inference"]["evidence_max_new_tokens"], 160)
            names.append(f"official_global_{size}")
        for label, alpha in (("half", 0.5), ("one", 1.0)):
            name = f"question_route_calibrated_{label}_4k"
            names.append(name)
            config = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
            expected = route_config(alpha)
            self.assertEqual(config["policy"]["question_pattern"], SEMANTIC)
            self.assertEqual(config["budget"], expected["budget"])
            for branch in ("matched", "default"):
                actual_child = config["policy"][branch]
                source_kind = "global" if branch == "matched" else "clean"
                source = yaml.safe_load((ROOT / "configs" / f"calibrated_{source_kind}_{label}_4k.yaml").read_text())
                child = {key: source[key] for key in ("policy", "budget", "inference")}
                if branch == "matched":
                    child["policy"]["prompt_template"] = "improve_global_contrast.txt"
                self.assertEqual(actual_child, child)
            self.assertEqual(config["model"], source["model"])
        self.assertEqual(len(names), 12)

    def test_official_mcq_control_is_newline_preserved_current_template_without_calibration(self):
        template = "Question: {question}\nOptions:\n{choices}\nAnswer with the option letter only.\n"
        self.assertEqual((ROOT / "prompts/official_mcq.txt").read_text(), template)
        for size, cap in (("2k", 2048), ("4k", 4096)):
            config = yaml.safe_load((ROOT / "configs" / f"official_global_{size}.yaml").read_text())
            self.assertNotIn("prior_calibration_alpha", config["policy"])
            self.assertEqual(config["budget"], {"limit": cap, "instance_limit": cap})
            self.assertEqual(config["inference"]["reader_max_new_tokens"], 1)
            backend = CalibrationBackend()
            result = self.run_calibrated(backend, config)
            self.assertEqual(len(backend.calls), 1)
            self.assertEqual(backend.calls[0]["prompt"], template.format(
                question=self.question, choices="A. red\nB. green\nC. white\nD. yellow"))
            self.assertEqual(result.metadata["visual_tokens"], cap)
            self.assertNotIn("prior_calibration", result.metadata)


if __name__ == "__main__":
    unittest.main()
