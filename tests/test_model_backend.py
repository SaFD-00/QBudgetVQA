import importlib.util
import os
import unittest

from src.contracts import View
from src.model import (
    FirstChoiceTokenConstraint, MODEL_ID, QwenBackend,
    validate_choice_token_ids, validate_model_config, view_messages,
)

PIN = "89644892e4d85e24eaac8bacfd4f463576704203"


class FakeTokenizer:
    def encode(self, text, **kwargs):
        return [ord(text)]

    def decode(self, ids, **kwargs):
        return "".join(chr(value) for value in ids)


class BackendGuardTests(unittest.TestCase):
    def test_only_frozen_original_pinned_bf16_sdpa_is_accepted(self):
        config = validate_model_config({"id": MODEL_ID, "revision": PIN})
        self.assertEqual(config["attention"], "sdpa")
        for update in [
            {"id": "other/model"}, {"revision": "main"}, {"dtype": "float16"},
            {"attention": "flash_attention_2"},
        ]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                validate_model_config({"revision": PIN, **update})

    def test_single_token_choice_roundtrip_is_required(self):
        self.assertEqual(validate_choice_token_ids(FakeTokenizer())["A"], ord("A"))
        tokenizer = FakeTokenizer()
        tokenizer.encode = lambda *args, **kwargs: [1, 2]
        with self.assertRaisesRegex(ValueError, "round-tripping"):
            validate_choice_token_ids(tokenizer)

    def test_view_indices_and_image_order_are_zero_based(self):
        first, second = object(), object()
        messages = view_messages([View(first, 1, "global"), View(second, 2, "crop", (0, 0, 3, 4))], "Answer.")
        content = messages[0]["content"]
        self.assertEqual(content[0]["text"], "View 0: global.")
        self.assertTrue(content[2]["text"].startswith("View 1: crop."))
        self.assertIs(content[1]["image"], first)
        self.assertIs(content[3]["image"], second)

    def test_journal_failure_prevents_execution(self):
        backend = QwenBackend.__new__(QwenBackend)
        backend.provenance = {"model_id": MODEL_ID, "model_revision": PIN}
        backend._prepare = lambda *args: ({}, {"input_tokens": 17, "visual_tokens": 4})
        calls = []

        def reject(event):
            calls.append(event)
            raise OSError("journal fsync failed")

        backend.on_event = reject
        backend._clear_request_state = lambda: self.fail("execution happened after callback failure")
        with self.assertRaisesRegex(OSError, "journal fsync"):
            backend.infer([], "A-D", "reader", 1)
        self.assertEqual([x["event"] for x in calls], ["call_started"])
        self.assertEqual(calls[0]["visual_tokens"], 4)
        self.assertTrue(calls[0]["call_id"])

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch optional locally")
    def test_choice_constraint_preserves_raw_logits_and_only_restricts_first_step(self):
        import torch
        raw = torch.tensor([[9.0, 8.0, 7.0, 6.0, 5.0]])
        before = raw.clone()
        constraint = FirstChoiceTokenConstraint(2, [1, 2, 3, 4], torch)
        constrained = constraint(torch.tensor([[0, 0]]), raw)
        self.assertTrue(torch.equal(raw, before))
        self.assertEqual(int(constrained.argmax()), 1)
        self.assertIs(constraint(torch.tensor([[0, 0, 1]]), raw), raw)


@unittest.skipUnless(
    os.environ.get("MIDTERM_TEST_HF_PROCESSOR") == "1"
    and all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers", "PIL")),
    "set MIDTERM_TEST_HF_PROCESSOR=1 for pinned official processor equivalence checks",
)
class OfficialProcessorEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import AutoProcessor
        cls.backend = QwenBackend.__new__(QwenBackend)
        cls.backend.config = {}
        cls.backend.torch = torch
        cls.backend.processor = AutoProcessor.from_pretrained(
            MODEL_ID, revision=PIN, trust_remote_code=False, use_fast=False,
        )
        cls.backend.image_processor = cls.backend.processor.image_processor
        cls.backend.merge_size = cls.backend.image_processor.merge_size
        cls.backend.image_token_id = cls.backend.processor.image_token_id

    def test_one_and_multiple_images_equal_public_official_processor(self):
        from PIL import Image
        for sizes in [[(2048, 2048)], [(2048, 2048), (1920, 120)]]:
            with self.subTest(sizes=sizes):
                views = [View(Image.new("RGB", size, (20, 40, 60)), 128, f"image-{i}")
                         for i, size in enumerate(sizes)]
                actual, usage = self.backend._prepare(views, "Answer A, B, C, or D.")
                template = self.backend.processor.apply_chat_template(
                    view_messages(views, "Answer A, B, C, or D."),
                    tokenize=False, add_generation_prompt=True,
                )
                expected = self.backend.processor(
                    images=[view.image for view in views], text=[template],
                    min_pixels=usage["views"][0]["min_pixels"],
                    max_pixels=usage["views"][0]["max_pixels"],
                    return_tensors="pt", padding=False,
                )
                for key in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw"):
                    self.assertTrue(self.backend.torch.equal(actual[key], expected[key]), key)
                self.assertLessEqual(usage["visual_tokens"], 128 * len(views))

    def test_text_only_call_equals_official_processor_and_has_zero_image_tokens(self):
        prompt = "Visual observations: the boat is blue. Answer A, B, C, or D."
        actual, usage = self.backend._prepare([], prompt)
        template = self.backend.processor.apply_chat_template(
            view_messages([], prompt), tokenize=False, add_generation_prompt=True,
        )
        expected = self.backend.processor(text=[template], return_tensors="pt", padding=False)
        for key in ("input_ids", "attention_mask"):
            self.assertTrue(self.backend.torch.equal(actual[key], expected[key]), key)
        self.assertNotIn("pixel_values", actual)
        self.assertNotIn("image_grid_thw", actual)
        self.assertEqual(usage["visual_tokens"], 0)
        self.assertEqual(usage["visual_tokens_per_view"], [])
        self.assertEqual(usage["input_tokens"], usage["input_text_tokens"])

    def test_distinct_caps_equal_individual_official_image_processing(self):
        from PIL import Image
        views = [View(Image.new("RGB", (2048, 2048)), 16, "global"),
                 View(Image.new("RGB", (19000, 100)), 2, "panorama")]
        actual, usage = self.backend._prepare(views, "Answer A, B, C, or D.")
        images = [self.backend.image_processor(
            images=[view.image], min_pixels=info["min_pixels"], max_pixels=info["max_pixels"],
            return_tensors="pt",
        ) for view, info in zip(views, usage["views"])]
        for key in ("pixel_values", "image_grid_thw"):
            expected = self.backend.torch.cat([image[key] for image in images], dim=0)
            self.assertTrue(self.backend.torch.equal(actual[key], expected), key)
        # Delegating just the expanded text to the official processor must also
        # reproduce its tokenizer path exactly, without any additional images.
        text = self.backend.processor.tokenizer.decode(
            actual["input_ids"][0], skip_special_tokens=False, clean_up_tokenization_spaces=False,
        )
        expected_text = self.backend.processor(text=[text], return_tensors="pt", padding=False)
        self.assertTrue(self.backend.torch.equal(actual["input_ids"], expected_text["input_ids"]))


if __name__ == "__main__":
    unittest.main()
