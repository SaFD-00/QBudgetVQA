import contextlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from src.contracts import CallResult
from src.model import QwenBackend
from src.output_parser import parse_evidence_answer
from src.policies import run_policy
from src.run import DurableLedger, ledger_summary


class EvidenceParserTests(unittest.TestCase):
    def test_terminal_marked_answer_and_complete_json(self):
        for text, expected in [
            ("The B sign is beside the red boat.\nAnswer: D", "D"),
            ("Visible text: A, B, C.\nFinal Answer: C.\n", "C"),
            ('{"evidence":"A blue boat","answer":"B"}', "B"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(parse_evidence_answer(text), expected)

    def test_missing_truncated_ambiguous_or_stray_answers_fail(self):
        for text in [None, "A", "A blue boat", "The answer is C", "Answer: A\nMore text",
                     "Answer: A\nAnswer: B", 'Observations\n{"answer":"A"}',
                     '{"answer":"A","answer":"B"}', '{"answer":"A",',
                     '{"answer":"AA"}', 'Answer: A or B']:
            with self.subTest(text=text):
                self.assertIsNone(parse_evidence_answer(text))


class EvidenceBackend:
    def __init__(self, observation, reader="D", visual_overrun=False):
        self.observation, self.reader = observation, reader
        self.visual_overrun = visual_overrun
        self.calls = []

    def infer(self, *, views, prompt, stage, max_new_tokens, answer_mode="choice_first"):
        self.calls.append(dict(views=views, prompt=prompt, stage=stage,
                               max_new_tokens=max_new_tokens, answer_mode=answer_mode))
        return CallResult(
            text=self.observation if stage == "evidence" else self.reader,
            answer=None if answer_mode == "free_text" else self.reader,
            # Deliberately misleading: policy must never use caption logits.
            choice_logits={"A": 100.0, "B": 0.0, "C": 0.0, "D": 0.0},
            usage={"visual_tokens": sum(view.token_limit for view in views)
                   + (1 if self.visual_overrun and not views else 0)},
        )


def evidence_config(**policy):
    return {"policy": {"name": "global_evidence", "reader_global_tokens": 2048, **policy},
            "budget": {"limit": 2048, "instance_limit": 2048},
            "inference": {"evidence_max_new_tokens": 160, "reader_max_new_tokens": 1}}


class EvidencePolicyTests(unittest.TestCase):
    def run_evidence(self, backend, config):
        return run_policy(Image.new("RGB", (400, 200)), "Which boat?",
                          ["red", "green", "white", "blue"], backend, config)

    def test_joint_preserves_factual_output_and_uses_explicit_free_text(self):
        backend = EvidenceBackend("The blue boat is on the left.\nAnswer: D")
        result = self.run_evidence(backend, evidence_config())
        self.assertEqual(result.answer, "D")
        self.assertEqual(result.metadata["call_count"], 1)
        self.assertEqual(result.calls[0]["text"], backend.observation)
        self.assertEqual(backend.calls[0]["answer_mode"], "free_text")
        self.assertEqual(backend.calls[0]["max_new_tokens"], 160)
        self.assertEqual(result.metadata["visual_tokens"], 2048)

    def test_malformed_evidence_cannot_fall_back_to_first_step_logits(self):
        backend = EvidenceBackend("The visible sign says A.")
        with self.assertRaisesRegex(ValueError, "strict terminal"):
            self.run_evidence(backend, evidence_config())
        self.assertEqual(len(backend.calls), 1)

    def test_malformed_recovery_is_an_explicit_zero_visual_reader_call(self):
        backend = EvidenceBackend("The boat is blue.")
        result = self.run_evidence(backend, evidence_config(malformed_action="text_reader"))
        self.assertEqual(result.answer, "D")
        self.assertEqual(result.metadata["visual_tokens"], 2048)
        self.assertEqual(result.metadata["call_count"], 2)
        reader = backend.calls[1]
        self.assertEqual(reader["views"], [])
        self.assertEqual(reader["answer_mode"], "choice_first")
        self.assertIn("The boat is blue.", reader["prompt"])
        self.assertEqual(result.calls[1]["usage"]["visual_tokens"], 0)

    def test_caption_reader_always_uses_current_instance_observation(self):
        backend = EvidenceBackend("FIRST boat is blue.")
        config = evidence_config(evidence_mode="caption_reader")
        first = self.run_evidence(backend, config)
        backend.observation = "SECOND boat is white."
        self.run_evidence(backend, config)
        self.assertEqual(first.metadata["call_count"], 2)
        self.assertIn("SECOND boat is white.", backend.calls[-1]["prompt"])
        self.assertNotIn("FIRST", backend.calls[-1]["prompt"])

    def test_text_reader_visual_overrun_is_rejected_even_at_zero_plan(self):
        backend = EvidenceBackend("A boat.", visual_overrun=True)
        with self.assertRaisesRegex(AssertionError, "capped at 0"):
            self.run_evidence(backend, evidence_config(evidence_mode="caption_reader"))

    def test_global_prompt_override_stem_and_filename_are_equivalent(self):
        for filename in ["evidence_joint", "evidence_joint.txt"]:
            config = {"policy": {"name": "global", "prompt_template": filename},
                      "budget": {"instance_limit": 2048}}
            backend = EvidenceBackend("unused")
            self.run_evidence(backend, config)
            self.assertIn("short factual observation", backend.calls[0]["prompt"])

    def test_external_prompt_cannot_escape_source_hash(self):
        with self.assertRaisesRegex(ValueError, "directly inside"):
            self.run_evidence(EvidenceBackend("unused"), evidence_config(prompt_template="../README.md"))


class Generated:
    def __init__(self, ids):
        self.ids, self.shape = ids, (len(ids),)

    def __getitem__(self, index):
        return SimpleNamespace(item=lambda: self.ids[index])


class Sequences:
    def __init__(self, ids):
        self.ids = ids

    def __getitem__(self, key):
        return Generated(self.ids)


def fake_qwen(text, ids):
    backend = QwenBackend.__new__(QwenBackend)
    backend.device, backend.on_event = "cpu", None
    backend.provenance = {"model_id": "frozen-test"}
    backend.choice_ids = dict(zip("ABCD", [65, 66, 67, 68]))
    backend.processor = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda *a, **kw: text))
    backend._prepare = lambda *a: ({}, {"input_tokens": 7, "input_text_tokens": 7, "visual_tokens": 0})
    backend._clear_request_state = lambda: None
    backend._memory = lambda: {}
    backend.torch = SimpleNamespace(inference_mode=contextlib.nullcontext)
    backend.generate_kwargs = []

    def generate(**kwargs):
        backend.generate_kwargs.append(kwargs)
        # Free-text generation intentionally has no logits attribute at all.
        return SimpleNamespace(sequences=Sequences(ids))

    backend.model = SimpleNamespace(generate=generate)
    return backend


class EvidenceDecodeTests(unittest.TestCase):
    def test_text_only_prepare_needs_no_image_processing_and_counts_zero(self):
        class TokenIds(list):
            shape = (1, 3)

        backend = QwenBackend.__new__(QwenBackend)
        backend.config, backend.merge_size, backend.image_token_id = {}, 2, 99
        backend.processor = SimpleNamespace(
            image_token="<image>", video_token="<video>",
            apply_chat_template=lambda messages, **kw: "user: " + messages[0]["content"][0]["text"],
            tokenizer=lambda *a, **kw: {"input_ids": TokenIds([[1, 2, 3]])},
        )
        inputs, usage = backend._prepare([], "Only current observations")
        self.assertEqual(usage["visual_tokens"], 0)
        self.assertEqual(usage["visual_tokens_per_view"], [])
        self.assertEqual(usage["input_text_tokens"], 3)
        self.assertNotIn("pixel_values", inputs)
        self.assertNotIn("image_grid_thw", inputs)

    def test_free_text_has_no_choice_constraint_or_logits_and_journals_text(self):
        text = "A boat is blue.\nAnswer: D"
        backend = fake_qwen(text, [70, 71, 72])
        events = []
        backend.on_event = events.append
        with patch.dict("sys.modules", {"transformers": SimpleNamespace(LogitsProcessorList=list)}):
            result = backend.infer([], "Observe boat", "any_stage", 160, answer_mode="free_text")
        self.assertIsNone(result.answer)
        self.assertEqual(result.choice_logits, {})
        self.assertFalse(backend.generate_kwargs[0]["output_logits"])
        self.assertEqual(backend.generate_kwargs[0]["logits_processor"], [])
        self.assertEqual([event["event"] for event in events], ["call_started", "call_completed"])
        self.assertEqual(events[0]["prompt"], "Observe boat")
        self.assertEqual(events[1]["raw_output"], text)
        self.assertEqual(events[1]["generated_tokens"], 3)

    def test_text_only_generation_is_charged_one_call_and_zero_visual_tokens(self):
        backend = fake_qwen("Answer: D", [70])
        with tempfile.TemporaryDirectory() as directory:
            ledger = DurableLedger(Path(directory) / "events.jsonl", instance_limit=2048, total_limit=2048)
            ledger.instance_id, ledger.attempt = "instance", 1
            backend.on_event = ledger.on_event
            with patch.dict("sys.modules", {"transformers": SimpleNamespace(LogitsProcessorList=list)}):
                backend.infer([], "Current observations", "evidence_reader", 8, answer_mode="free_text")
            summary = ledger_summary(ledger.events)
        self.assertEqual(summary["calls"], 1)
        self.assertEqual(summary["visual_tokens"], 0)
        self.assertEqual(summary["input_text_tokens"], 7)
        self.assertEqual(summary["unresolved_calls"], 0)

    def test_unknown_mode_is_rejected_before_preprocessing(self):
        backend = QwenBackend.__new__(QwenBackend)
        with self.assertRaisesRegex(ValueError, "answer_mode"):
            backend.infer([], "prompt", "evidence", 4, answer_mode="automatic")

    def test_default_choice_first_still_constrains_and_returns_first_step_logits(self):
        class Logits:
            def __getitem__(self, key):
                return SimpleNamespace(item=lambda: float(key[1]))

        backend = fake_qwen("D", [68])
        original_generate = backend.model.generate

        def choice_generate(**kwargs):
            output = original_generate(**kwargs)
            output.logits = [Logits()]
            return output

        backend.model.generate = choice_generate
        with patch.dict("sys.modules", {"transformers": SimpleNamespace(LogitsProcessorList=list)}):
            result = backend.infer([], "Answer", "evidence", 1)
        self.assertEqual(result.answer, "D")
        self.assertEqual(result.choice_logits, {"A": 65.0, "B": 66.0, "C": 67.0, "D": 68.0})
        self.assertTrue(backend.generate_kwargs[0]["output_logits"])
        self.assertEqual(len(backend.generate_kwargs[0]["logits_processor"]), 1)


if __name__ == "__main__":
    unittest.main()
