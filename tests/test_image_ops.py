import unittest

from PIL import Image

from src.image_ops import (
    InvalidBox,
    crop_from_original,
    merge_near_identical_boxes,
    normalized_box_to_pixels,
    pad_pixel_box,
    prepare_crop_boxes,
    tile_boxes_2x2,
)


class ImageOpsTests(unittest.TestCase):
    def test_normalized_coordinates_map_to_original_pixels_and_clip_small_overflow(self):
        self.assertEqual(normalized_box_to_pixels([100, 200, 900, 800], (400, 200)), (40, 40, 360, 160))
        self.assertEqual(normalized_box_to_pixels([-5, 0, 250, 500], (400, 200)), (0, 0, 100, 100))
        with self.assertRaises(InvalidBox):
            normalized_box_to_pixels([-51, 0, 250, 500], (400, 200))
        with self.assertRaises(InvalidBox):
            normalized_box_to_pixels([700, 0, 200, 500], (400, 200))

    def test_padding_and_minimum_crop_size_respect_image_edges(self):
        box = pad_pixel_box((0, 0, 10, 10), (400, 200), padding=0.15, min_short_side_fraction=0.05)
        self.assertEqual(box, (0, 0, 14, 14))
        self.assertTrue(0 <= box[0] < box[2] <= 400)
        self.assertTrue(0 <= box[1] < box[3] <= 200)

    def test_near_duplicate_boxes_merge_but_distant_boxes_remain_separate(self):
        merged = merge_near_identical_boxes([(10, 10, 100, 100), (11, 11, 101, 101)])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0], (10, 10, 101, 101))
        self.assertEqual(len(merge_near_identical_boxes([(0, 0, 40, 40), (100, 100, 140, 140)])), 2)

    def test_crops_are_rgb_and_carry_original_coordinates(self):
        original = Image.new("RGBA", (400, 200), (20, 40, 60, 255))
        crop = crop_from_original(original, (40, 50, 100, 150))
        self.assertEqual(crop.mode, "RGB")
        self.assertEqual(crop.size, (60, 100))
        self.assertEqual(crop.info["source_size"], (400, 200))
        self.assertEqual(crop.info["source_bbox"], (40, 50, 100, 150))

    def test_2x2_tiles_partition_odd_dimensions_without_gaps_or_overlaps(self):
        boxes = tile_boxes_2x2((401, 203))
        self.assertEqual(boxes, [(0, 0, 200, 101), (200, 0, 401, 101), (0, 101, 200, 203), (200, 101, 401, 203)])
        total_area = sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in boxes)
        self.assertEqual(total_area, 401 * 203)

    def test_prepare_crop_boxes_applies_padding_after_duplicate_merge(self):
        boxes = prepare_crop_boxes(
            [[100, 100, 300, 300], [101, 101, 301, 301]],
            (400, 200),
            padding=0,
        )
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0], (40, 20, 120, 60))


if __name__ == "__main__":
    unittest.main()
