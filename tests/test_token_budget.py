import importlib.util
import math
import unittest

from src.token_budget import (
    allocate_token_limits, count_visual_tokens, grid_token_counts,
    preprocess_image_with_budget, validate_visual_request,
)


class TokenAccountingTests(unittest.TestCase):
    def test_grid_and_placeholder_equality_for_multiple_images(self):
        inputs = {"image_grid_thw": [[1, 4, 6], [1, 2, 2]], "input_ids": [[0] + [99] * 7]}
        self.assertEqual(grid_token_counts(inputs["image_grid_thw"], 2), [6, 1])
        self.assertEqual(count_visual_tokens(inputs, 2, 99), 7)
        self.assertEqual(validate_visual_request(inputs, 2, 99, [6, 1], 7), [6, 1])

    def test_placeholder_mismatch_is_a_preflight_error(self):
        with self.assertRaisesRegex(ValueError, "mismatch"):
            count_visual_tokens({"image_grid_thw": [[1, 4, 4]], "input_ids": [[99] * 3]}, 2, 99)

    def test_invalid_grids_are_rejected(self):
        for grid in ([[1, 2]], [[0, 2, 2]], [[1, 3, 4]], [[1.0, 2, 2]], [1, 2, 2]):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                grid_token_counts(grid, 2)
        with self.assertRaises(ValueError):
            grid_token_counts([[1, 2, 2]], 0)

    def test_no_images_is_zero_but_cannot_hide_image_placeholders(self):
        self.assertEqual(count_visual_tokens({"input_ids": [[3, 4]]}, 2, 99), 0)
        with self.assertRaises(ValueError):
            count_visual_tokens({"input_ids": [[99]]}, 2, 99)

    def test_both_per_view_and_full_request_limits_are_enforced(self):
        inputs = {"image_grid_thw": [[1, 4, 4], [1, 2, 2]], "input_ids": [[99] * 5]}
        with self.assertRaisesRegex(ValueError, "per-view"):
            validate_visual_request(inputs, 2, 99, [3, 2], 5)
        with self.assertRaisesRegex(ValueError, "request"):
            validate_visual_request(inputs, 2, 99, [4, 1], 4)
        with self.assertRaisesRegex(ValueError, "one image"):
            validate_visual_request(inputs, 2, 99, [5], 5)

    def test_request_allocation_stays_positive_and_under_each_assigned_cap(self):
        for caps, total in [([512, 1024, 1024], 2048), ([1, 100], 2), ([2, 2, 2], 4)]:
            actual = allocate_token_limits(caps, total)
            self.assertEqual(sum(actual), total)
            self.assertTrue(all(1 <= x <= cap for x, cap in zip(actual, caps)))
        self.assertEqual(allocate_token_limits([3, 4], 10), [3, 4])
        with self.assertRaises(ValueError):
            allocate_token_limits([3, 4], 1)


class SizingOnlyProcessor:
    """Qwen public smart_resize geometry, with no normalization/tensor deps."""
    patch_size = 16
    merge_size = 2

    def __init__(self):
        self.calls = []

    def __call__(self, *, images, min_pixels, max_pixels, return_tensors, input_data_format):
        if input_data_format != "channels_last":
            raise ValueError("RGB PIL inputs must explicitly use channels_last")
        self.calls.append((images[0], min_pixels, max_pixels))
        h, w = images[0]
        if max(h, w) / min(h, w) > 200:
            raise ValueError("absolute aspect ratio must be smaller than 200")
        factor = self.patch_size * self.merge_size
        rh, rw = round(h / factor) * factor, round(w / factor) * factor
        if rh * rw > max_pixels:
            beta = math.sqrt(h * w / max_pixels)
            rh = max(factor, math.floor(h / beta / factor) * factor)
            rw = max(factor, math.floor(w / beta / factor) * factor)
        elif rh * rw < min_pixels:
            beta = math.sqrt(min_pixels / (h * w))
            rh = math.ceil(h * beta / factor) * factor
            rw = math.ceil(w * beta / factor) * factor
        return {"image_grid_thw": [[1, rh // self.patch_size, rw // self.patch_size]]}


class ProcessorPreflightTests(unittest.TestCase):
    def test_tiny_panorama_square_and_large_images_obey_small_caps(self):
        for size in [(1, 1), (1, 100), (100, 19000), (19000, 100), (4096, 4096)]:
            for cap in [1, 2, 16, 128]:
                with self.subTest(size=size, cap=cap):
                    processor = SizingOnlyProcessor()
                    result, info = preprocess_image_with_budget(processor, size, cap, return_tensors="np")
                    actual = sum(grid_token_counts(result["image_grid_thw"], 2))
                    self.assertLessEqual(actual, cap)
                    self.assertGreaterEqual(actual, 1)
                    self.assertTrue(all(call[0] is size for call in processor.calls))
                    self.assertTrue(all(dim % 32 == 0 for dim in info["processed_size"]))

    def test_rounding_overflow_is_reprocessed_before_execution(self):
        processor = SizingOnlyProcessor()
        _, info = preprocess_image_with_budget(processor, (1, 100), 1)
        self.assertGreater(info["preflight_attempts"], 1)
        self.assertEqual(info["visual_tokens"], 1)
        self.assertLess(info["max_pixels"], 32**2)

    def test_extreme_aspect_ratio_is_an_explicit_official_processor_error(self):
        with self.assertRaisesRegex(ValueError, "aspect ratio"):
            preprocess_image_with_budget(SizingOnlyProcessor(), (1, 1000), 128)

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers", "PIL")),
        "optional official processor integration requires torch/transformers/Pillow",
    )
    def test_original_processor_tiny_panorama_multi_image_geometry(self):
        from PIL import Image
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
        processor = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2)
        outputs = []
        for size, cap in [((1, 1), 1), ((19000, 100), 8), ((160, 120), 20)]:
            batch, info = preprocess_image_with_budget(processor, Image.new("RGB", size), cap)
            self.assertLessEqual(info["visual_tokens"], cap)
            self.assertEqual(batch["pixel_values"].shape[0], math.prod(info["image_grid_thw"]))
            outputs.append(batch["image_grid_thw"].tolist()[0])
        self.assertEqual(len(grid_token_counts(outputs, 2)), 3)

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers", "PIL")),
        "optional official processor integration requires torch/transformers/Pillow",
    )
    def test_small_crops_receive_the_assigned_zoom_resolution(self):
        from PIL import Image
        from transformers import Qwen2VLImageProcessor
        processor = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2)
        _, info = preprocess_image_with_budget(processor, Image.new("RGB", (202, 202)), 1152)
        self.assertGreaterEqual(info["visual_tokens"], 1000)
        self.assertLessEqual(info["visual_tokens"], 1152)


if __name__ == "__main__":
    unittest.main()
