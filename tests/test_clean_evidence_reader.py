import unittest
from pathlib import Path

from PIL import Image

from src.contracts import CallResult
from src.policies import _remove_standalone_answer_lines, run_policy


ROOT = Path(__file__).resolve().parent.parent


class CleanReaderBackend:
    def __init__(self, observation, reader="D", reader_visual_tokens=0):
        self.observation = observation
        self.reader = reader
        self.reader_visual_tokens = reader_visual_tokens
        self.calls = []

    def infer(self, *, views, prompt, stage, max_new_tokens, answer_mode="choice_first"):
        self.calls.append(dict(views=views, prompt=prompt, stage=stage,
                               max_new_tokens=max_new_tokens, answer_mode=answer_mode))
        return CallResult(
            text=self.observation if stage == "evidence" else self.reader,
            answer=None if answer_mode == "free_text" else self.reader,
            choice_logits={"A": 100.0, "B": 0.0, "C": 0.0, "D": 0.0},
            usage={"visual_tokens": sum(view.token_limit for view in views)
                   if views else self.reader_visual_tokens},
        )


def clean_config(budget=2048):
    return {
        "policy": {"name": "global_evidence", "reader_global_tokens": budget,
                   "evidence_mode": "joint_clean_reader"},
        "budget": {"limit": budget, "instance_limit": budget},
        "inference": {"evidence_max_new_tokens": 160, "reader_max_new_tokens": 1},
    }


class CleanEvidenceReaderTests(unittest.TestCase):
    def run_reader(self, backend, config=None):
        return run_policy(Image.new("RGB", (400, 200)), "What color is the sign?",
                          ["red", "green", "white", "yellow"], backend,
                          clean_config() if config is None else config)

    def test_strips_only_complete_answer_lines_without_rewriting_other_text(self):
        observation = ('  The sign says "A".\r\nA blue boat is visible.\n'
                       'Answer: A or B\nThe correct answer is C.\n'
                       '  Final Answer: B. \r\nD\nAnswer: A\n\n')
        cleaned, removed = _remove_standalone_answer_lines(observation)
        self.assertEqual(cleaned, '  The sign says "A".\r\nA blue boat is visible.\n'
                                 'Answer: A or B\nThe correct answer is C.\n\n')
        self.assertEqual(removed, ["  Final Answer: B. ", "D", "Answer: A"])

    def test_always_remaps_even_valid_visual_answer_and_preserves_original(self):
        observation = "The sign is yellow.\nAnswer: A"
        backend = CleanReaderBackend(observation)
        result = self.run_reader(backend)
        self.assertEqual(result.answer, "D")
        self.assertEqual(result.calls[0]["text"], observation)
        self.assertEqual(result.metadata["visual_answer"], "A")
        self.assertEqual(result.metadata["removed_answer_lines"], ["Answer: A"])
        self.assertEqual(result.metadata["reader_evidence"], "The sign is yellow.\n")
        self.assertEqual(result.metadata["reader_input"], backend.calls[1]["prompt"])
        self.assertNotIn("Answer: A", backend.calls[1]["prompt"])
        self.assertLess(backend.calls[1]["prompt"].index("The sign is yellow."),
                        backend.calls[1]["prompt"].index("A. red"))
        expected_visual_prompt = (ROOT / "prompts/evidence_joint.txt").read_text().format(
            question="What color is the sign?",
            choices="A. red\nB. green\nC. white\nD. yellow")
        self.assertEqual(backend.calls[0]["prompt"], expected_visual_prompt)
        self.assertEqual(backend.calls[0]["answer_mode"], "free_text")
        self.assertEqual(backend.calls[0]["max_new_tokens"], 160)
        self.assertEqual(backend.calls[1]["answer_mode"], "choice_first")
        self.assertEqual(backend.calls[1]["max_new_tokens"], 1)

    def test_empty_observation_still_calls_reader_and_does_not_use_visual_answer(self):
        for observation, visual_answer in [("Answer: A", "A"), ("A\n", None), ("", None)]:
            with self.subTest(observation=observation):
                backend = CleanReaderBackend(observation, reader="C")
                result = self.run_reader(backend)
                self.assertEqual(result.answer, "C")
                self.assertEqual(result.metadata["visual_answer"], visual_answer)
                self.assertTrue(result.metadata["reader_evidence_empty"])
                self.assertIn("No factual observations remain", backend.calls[1]["prompt"])
                self.assertEqual(len(backend.calls), 2)

    def test_all_visual_cost_is_charged_once_and_reader_cost_remains_zero(self):
        for budget in (2048, 4096):
            with self.subTest(budget=budget):
                backend = CleanReaderBackend("The sign is yellow.\nD")
                result = self.run_reader(backend, clean_config(budget))
                self.assertEqual(result.metadata["visual_tokens"], budget)
                self.assertEqual(result.metadata["call_count"], 2)
                self.assertTrue(result.metadata["text_reader_used"])
                self.assertEqual(backend.calls[1]["views"], [])
                self.assertEqual(result.calls[1]["usage"]["visual_tokens"], 0)

    def test_zero_image_reader_cannot_hide_visual_overrun(self):
        with self.assertRaisesRegex(AssertionError, "capped at 0"):
            self.run_reader(CleanReaderBackend("A yellow sign.", reader_visual_tokens=1))

    def test_only_current_instance_observations_are_used(self):
        backend = CleanReaderBackend("FIRST sign is yellow.\nAnswer: A")
        self.run_reader(backend)
        backend.observation = "SECOND sign is white.\nAnswer: B"
        self.run_reader(backend)
        self.assertIn("SECOND sign is white.", backend.calls[-1]["prompt"])
        self.assertNotIn("FIRST", backend.calls[-1]["prompt"])

    def test_question_router_passes_clean_child_and_accounts_both_calls(self):
        config = {
            "policy": {
                "name": "question_routed", "question_pattern": r"\bcolor\b",
                "matched": clean_config(),
                "default": {
                    "policy": {"name": "global", "reader_global_tokens": 2048},
                    "budget": {"limit": 2048, "instance_limit": 2048},
                    "inference": {"reader_max_new_tokens": 1},
                },
            },
            "budget": {"limit": 2048, "instance_limit": 2048},
        }
        backend = CleanReaderBackend("The sign is yellow.\nAnswer: A")
        result = self.run_reader(backend, config)
        self.assertEqual(result.answer, "D")
        self.assertEqual(result.metadata["policy"], "question_routed")
        self.assertEqual(result.metadata["routed_policy"], "global_evidence")
        self.assertEqual(result.metadata["question_routing"]["branch"], "matched")
        self.assertEqual(result.metadata["evidence_mode"], "joint_clean_reader")
        self.assertEqual(result.metadata["visual_answer"], "A")
        self.assertEqual(result.metadata["visual_tokens"], 2048)
        self.assertEqual(result.metadata["call_count"], 2)
        self.assertEqual([call["stage"] for call in backend.calls], ["evidence", "evidence_reader"])
        self.assertEqual(backend.calls[1]["views"], [])


if __name__ == "__main__":
    unittest.main()
