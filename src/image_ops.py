"""Deterministic RGB crop and tiling helpers for high-resolution VQA."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TypeAlias

from PIL import Image

PixelBox: TypeAlias = tuple[int, int, int, int]
NormalizedBox: TypeAlias = tuple[float, float, float, float]


class InvalidBox(ValueError):
    """Raised when a model-provided box cannot safely identify an image region."""


def as_rgb(image: Image.Image) -> Image.Image:
    """Return a detached RGB image while preserving any caller metadata."""
    if not isinstance(image, Image.Image):
        raise TypeError(f"Expected PIL.Image.Image, got {type(image).__name__}")
    rgb = image.convert("RGB")
    rgb.info.update(image.info)
    return rgb


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def normalized_box_to_pixels(
    box: Sequence[object],
    image_size: tuple[int, int],
    *,
    bounds_tolerance: float = 50.0,
) -> PixelBox:
    """Convert a 0–1000 box to pixel edges, clipping only small boundary errors.

    Coordinates farther than ``bounds_tolerance`` outside the normalized image
    are rejected.  This deliberately avoids guessing what an implausible box
    was intended to describe.
    """
    if len(box) != 4 or not all(_finite_number(value) for value in box):
        raise InvalidBox("A box must contain four finite numeric coordinates")
    if bounds_tolerance < 0 or not math.isfinite(bounds_tolerance):
        raise ValueError("bounds_tolerance must be a finite non-negative number")
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")

    x1, y1, x2, y2 = (float(value) for value in box)
    if x1 >= x2 or y1 >= y2:
        raise InvalidBox("Box coordinates are reversed or have zero area")
    if min(x1, y1) < -bounds_tolerance or max(x2, y2) > 1000 + bounds_tolerance:
        raise InvalidBox("Box is too far outside the normalized image bounds")

    x1 = min(1000.0, max(0.0, x1))
    y1 = min(1000.0, max(0.0, y1))
    x2 = min(1000.0, max(0.0, x2))
    y2 = min(1000.0, max(0.0, y2))
    pixels = (
        round(x1 * width / 1000),
        round(y1 * height / 1000),
        round(x2 * width / 1000),
        round(y2 * height / 1000),
    )
    px1, py1, px2, py2 = pixels
    if px1 >= px2 or py1 >= py2:
        raise InvalidBox("Box is too small to map to a non-empty pixel region")
    return (px1, py1, px2, py2)


def _box_iou(left: PixelBox, right: PixelBox) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_left = (left[2] - left[0]) * (left[3] - left[1])
    area_right = (right[2] - right[0]) * (right[3] - right[1])
    union = area_left + area_right - intersection
    return intersection / union if union else 0.0


def merge_near_identical_boxes(
    boxes: Sequence[PixelBox], *, iou_threshold: float = 0.9
) -> list[PixelBox]:
    """Merge near-duplicate boxes into their bounding union, preserving order."""
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be between 0 and 1")
    merged: list[PixelBox] = []
    for box in boxes:
        for index, previous in enumerate(merged):
            if _box_iou(previous, box) >= iou_threshold:
                merged[index] = (
                    min(previous[0], box[0]),
                    min(previous[1], box[1]),
                    max(previous[2], box[2]),
                    max(previous[3], box[3]),
                )
                break
        else:
            merged.append(box)
    return merged


def _centered_interval(center: float, length: int, bound: int) -> tuple[int, int]:
    length = min(bound, max(1, length))
    start = round(center - length / 2)
    start = min(bound - length, max(0, start))
    return start, start + length


def pad_pixel_box(
    box: PixelBox,
    image_size: tuple[int, int],
    *,
    padding: float = 0.15,
    min_short_side_fraction: float = 0.05,
) -> PixelBox:
    """Add per-side context padding and enforce a minimum crop size."""
    if not math.isfinite(padding) or padding < 0:
        raise ValueError("padding must be a finite non-negative number")
    if not math.isfinite(min_short_side_fraction) or min_short_side_fraction < 0:
        raise ValueError("min_short_side_fraction must be finite and non-negative")
    width, height = image_size
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise InvalidBox("Pixel box lies outside the image or has zero area")

    box_width, box_height = x2 - x1, y2 - y1
    pad_x, pad_y = round(box_width * padding), round(box_height * padding)
    min_side = max(1, math.ceil(min(width, height) * min_short_side_fraction))
    target_width = max(box_width + 2 * pad_x, min_side)
    target_height = max(box_height + 2 * pad_y, min_side)
    center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
    padded_x1, padded_x2 = _centered_interval(center_x, target_width, width)
    padded_y1, padded_y2 = _centered_interval(center_y, target_height, height)
    return (padded_x1, padded_y1, padded_x2, padded_y2)


def prepare_crop_boxes(
    boxes: Sequence[Sequence[object]],
    image_size: tuple[int, int],
    *,
    padding: float = 0.15,
    min_short_side_fraction: float = 0.05,
    bounds_tolerance: float = 50.0,
    iou_threshold: float = 0.9,
) -> list[PixelBox]:
    """Validate normalized boxes, merge duplicates, then pad in source pixels."""
    pixel_boxes = [
        normalized_box_to_pixels(box, image_size, bounds_tolerance=bounds_tolerance)
        for box in boxes
    ]
    return [
        pad_pixel_box(box, image_size, padding=padding, min_short_side_fraction=min_short_side_fraction)
        for box in merge_near_identical_boxes(pixel_boxes, iou_threshold=iou_threshold)
    ]


def crop_from_original(image: Image.Image, box: PixelBox) -> Image.Image:
    """Crop a source-coordinate box from the original RGB image."""
    rgb = as_rgb(image)
    width, height = rgb.size
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise InvalidBox("Pixel box lies outside the original image")
    crop = rgb.crop(box)
    crop.info["source_size"] = (width, height)
    crop.info["source_bbox"] = box
    return crop


def full_view_image(image: Image.Image) -> Image.Image:
    """Return an RGB copy tagged with the full original coordinate frame."""
    rgb = as_rgb(image)
    rgb.info["source_size"] = rgb.size
    rgb.info["source_bbox"] = (0, 0, rgb.width, rgb.height)
    return rgb


def tile_boxes_2x2(image_size: tuple[int, int]) -> list[PixelBox]:
    """Return a deterministic, non-overlapping 2×2 partition in reading order."""
    width, height = image_size
    if width < 2 or height < 2:
        raise ValueError("A 2x2 tiling requires both image dimensions to be at least 2")
    mid_x, mid_y = width // 2, height // 2
    return [
        (0, 0, mid_x, mid_y),
        (mid_x, 0, width, mid_y),
        (0, mid_y, mid_x, height),
        (mid_x, mid_y, width, height),
    ]


def tile_crops_2x2(image: Image.Image) -> list[tuple[Image.Image, PixelBox]]:
    """Create four non-overlapping crops directly from the original image."""
    return [(crop_from_original(image, box), box) for box in tile_boxes_2x2(image.size)]
