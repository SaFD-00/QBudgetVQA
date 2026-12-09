"""Exact merged image-token accounting and official-processor budget preflight.

This module deliberately imports neither torch nor transformers. Counting uses the
processor's *actual* grid, never an estimate from the source image dimensions.
"""

from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _list(value: Any) -> Any:
    return value.tolist() if hasattr(value, "tolist") else value


def grid_token_counts(image_grid_thw: Any, merge_size: int) -> list[int]:
    """Return each image's ``prod(thw) / merge_size**2`` after validation."""
    merge_size = _positive_int(merge_size, "merge_size")
    if image_grid_thw is None:
        return []
    rows = _list(image_grid_thw)
    if not isinstance(rows, (list, tuple)):
        raise ValueError("image_grid_thw must have shape [num_images, 3]")
    divisor = merge_size**2
    counts = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError("image_grid_thw must have shape [num_images, 3]")
        t, h, w = (_positive_int(v, "image grid dimension") for v in row)
        # Spatial merge requires each spatial dimension to be divisible, too.
        if h % merge_size or w % merge_size or (t * h * w) % divisor:
            raise ValueError("image grid is incompatible with merge_size")
        counts.append(t * h * w // divisor)
    return counts


def _flatten_ids(value: Any) -> list[int]:
    values = _list(value)
    if not isinstance(values, (list, tuple)):
        raise ValueError("input_ids must be a sequence of token IDs")
    flat = []
    for item in values:
        if isinstance(item, (list, tuple)):
            flat.extend(_flatten_ids(item))
        elif isinstance(item, Integral) and not isinstance(item, bool):
            flat.append(int(item))
        else:
            raise ValueError("input_ids must contain integer token IDs")
    return flat


def count_visual_tokens(
    inputs: Mapping[str, Any], merge_size: int, image_token_id: int
) -> int:
    """Count actual grids and require an equal number of image placeholders."""
    total = sum(grid_token_counts(inputs.get("image_grid_thw"), merge_size))
    if "input_ids" not in inputs:
        raise ValueError("input_ids are required to verify visual placeholders")
    if isinstance(image_token_id, bool) or not isinstance(image_token_id, Integral):
        raise ValueError("image_token_id must be an integer from the model config")
    placeholders = _flatten_ids(inputs["input_ids"]).count(int(image_token_id))
    if placeholders != total:
        raise ValueError(f"Visual token mismatch: grid={total}, placeholders={placeholders}")
    return total


def validate_visual_request(
    inputs: Mapping[str, Any],
    merge_size: int,
    image_token_id: int,
    per_view_limits: Sequence[int],
    total_limit: int | None = None,
) -> list[int]:
    """Check each measured view and the complete request before any forward."""
    limits = [_positive_int(x, "view token limit") for x in per_view_limits]
    counts = grid_token_counts(inputs.get("image_grid_thw"), merge_size)
    total = count_visual_tokens(inputs, merge_size, image_token_id)
    if len(counts) != len(limits):
        raise ValueError("one image grid is required per view")
    if any(actual > limit for actual, limit in zip(counts, limits)):
        raise ValueError(f"per-view visual budget exceeded: {counts} > {limits}")
    if total_limit is not None and total > _positive_int(total_limit, "total token limit"):
        raise ValueError(f"request visual budget exceeded: {total} > {total_limit}")
    return counts


def allocate_token_limits(limits: Sequence[int], total_limit: int | None = None) -> list[int]:
    """Deterministically shrink requested caps when a request-wide cap is lower."""
    caps = [_positive_int(x, "view token limit") for x in limits]
    if total_limit is None:
        return caps
    total_limit = _positive_int(total_limit, "total token limit")
    if sum(caps) <= total_limit:
        return caps
    if total_limit < len(caps):
        raise ValueError("request cap cannot provide one token per image")
    remaining = total_limit - len(caps)
    weight = sum(cap - 1 for cap in caps)
    allocations = [1 + (cap - 1) * remaining // weight for cap in caps]
    remainders = [((cap - 1) * remaining % weight, -i) for i, cap in enumerate(caps)]
    for _, negative_i in sorted(remainders, reverse=True)[: total_limit - sum(allocations)]:
        allocations[-negative_i] += 1
    return allocations


def preprocess_image_with_budget(
    image_processor: Any, image: Any, token_limit: int, *, return_tensors: str = "pt"
) -> tuple[Any, dict[str, Any]]:
    """Use only the loaded official resize/normalize/patchify implementation.

    Small crops are enlarged toward 90% of their assigned pixel budget using
    the official resize operation. All retries start from the same original
    image. Qwen's rounding can exceed
    max_pixels for narrow images because it clamps the short side to one merge
    cell. Reduce the *processor pixel bound*, then inspect the actual new grid.
    A bound below one merge cell is legal: the official implementation still
    emits at least one cell. No image is resized twice in the final request.
    """
    token_limit = _positive_int(token_limit, "token_limit")
    patch = _positive_int(image_processor.patch_size, "patch_size")
    merge = _positive_int(image_processor.merge_size, "merge_size")
    factor = patch * merge
    pixel_bound = factor**2 * token_limit
    attempts = 0
    while True:
        attempts += 1
        minimum = min(pixel_bound, max(factor**2, int(pixel_bound * 0.9)))
        processed = image_processor(
            images=[image], min_pixels=minimum, max_pixels=pixel_bound,
            return_tensors=return_tensors, input_data_format="channels_last",
        )
        counts = grid_token_counts(processed.get("image_grid_thw"), merge)
        if len(counts) != 1:
            raise ValueError("the official image processor must emit exactly one grid per view")
        grid = _list(processed["image_grid_thw"])[0]
        if grid[0] != 1:
            raise ValueError("still-image views must have temporal grid size 1")
        if counts[0] <= token_limit:
            return processed, {
                "visual_tokens": counts[0], "image_grid_thw": list(grid),
                "processed_size": [int(grid[2]) * patch, int(grid[1]) * patch],
                "max_pixels": pixel_bound, "min_pixels": minimum,
                "preflight_attempts": attempts, "effective_token_limit": token_limit,
            }
        if pixel_bound == 1:
            raise ValueError("official processor cannot satisfy the assigned image-token cap")
        # A measured correction preserves resolution when rounding is only
        # slightly above the cap, while making strict progress on panoramas.
        pixel_bound = max(1, min(pixel_bound - 1, int(pixel_bound * token_limit / counts[0] * 0.98)))
