"""Strict parsers for the short answer and scout output formats."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from collections.abc import Mapping

CHOICES = ("A", "B", "C", "D")
_ANSWER_LINE = re.compile(
    r"(?i)(?:(?:the\s+)?answer\s+is|(?:final\s+)?answer\s*[:\-])\s*([ABCD])[.!]?"
)


@dataclass(frozen=True)
class ScoutOutput:
    answer: str
    task: str
    evidence: str
    boxes: tuple[tuple[float, float, float, float], ...]
    format_normalized: bool = False


@dataclass(frozen=True)
class RegionOutput:
    task: str
    boxes: tuple[tuple[float, float, float, float], ...]
    format_normalized: bool = False


def _normalize_box_brackets(body: str, *, region_only: bool = False) -> dict | None:
    """Recover only complete numeric box quadruples from misnested brackets."""
    prefix = r'\{\s*"task"\s*:\s*"([a-z]+)"'
    if not region_only:
        prefix += r'\s*,\s*"evidence"\s*:\s*"([a-z]+)"'
    match = re.fullmatch(
        prefix + r'\s*,\s*"boxes"\s*:\s*([\[\],\s0-9.eE+\-]+)\s*\}', body,
    )
    if match is None:
        return None
    number = r'-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?'
    box_pattern = re.compile(r'\[\s*(' + number + r')\s*,\s*(' + number +
                             r')\s*,\s*(' + number + r')\s*,\s*(' + number + r')\s*\]')
    fragment = match.group(2 if region_only else 3)
    boxes = [list(map(float, item.groups())) for item in box_pattern.finditer(fragment)]
    residue = box_pattern.sub('', fragment)
    if not boxes or len(boxes) > 2 or re.fullmatch(r'[\[\],\s]*', residue) is None:
        return None
    payload = {"task": match.group(1), "boxes": boxes}
    if not region_only:
        payload["evidence"] = match.group(2)
    return payload


def parse_answer_text(text: object) -> str | None:
    """Parse a bare letter or a strict answer line, never a stray option letter."""
    if not isinstance(text, str):
        return None
    cleaned = text.strip()
    if cleaned in CHOICES:
        return cleaned
    if "\n" in cleaned or "\r" in cleaned:
        first_line = cleaned.splitlines()[0].strip()
        match = _ANSWER_LINE.fullmatch(first_line)
    else:
        match = _ANSWER_LINE.fullmatch(cleaned)
    if match:
        choice = match.group(1)
        return choice if choice in CHOICES else None
    return None


def answer_from_logits(choice_logits: Mapping[str, object] | None) -> str | None:
    """Choose the largest finite A–D logit from this already-run model call."""
    if not isinstance(choice_logits, Mapping):
        return None
    values: list[tuple[str, float]] = []
    for choice in CHOICES:
        value = choice_logits.get(choice)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return None
        values.append((choice, float(value)))
    # Stable ordering makes ties deterministic: A, then B, C, D.
    return max(values, key=lambda item: item[1])[0]


def parse_answer(text: object, choice_logits: Mapping[str, object] | None = None) -> str | None:
    """Parse output first, then fall back to the same call's choice logits."""
    parsed = parse_answer_text(text)
    return parsed if parsed is not None else answer_from_logits(choice_logits)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_non_finite(value: str) -> None:
    raise ValueError(f"Non-finite JSON number: {value}")


def parse_evidence_answer(text: object) -> str | None:
    """Require one terminal marked answer, or a complete JSON answer object.

    Observation text may contain option letters and quoted image text. Neither
    bare letters nor unmarked prose are evidence of the final model decision.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    cleaned = text.strip()
    try:
        payload = json.loads(cleaned, object_pairs_hook=_reject_duplicate_keys,
                             parse_constant=_reject_non_finite)
    except (ValueError, TypeError):
        payload = None
    if isinstance(payload, dict):
        answer = payload.get("answer")
        return answer if isinstance(answer, str) and answer in CHOICES else None
    marker = re.compile(r"(?:Final\s+)?Answer\s*:\s*([ABCD])[.!]?", re.IGNORECASE)
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    marked = [marker.fullmatch(line) for line in lines]
    matches = [match for match in marked if match is not None]
    if len(matches) == 1 and marked[-1] is not None:
        return matches[0].group(1).upper()
    return None


def parse_scout_output(text: object) -> ScoutOutput | None:
    """Parse a leading letter and one schema-checked JSON object.

    Whitespace, an enclosing JSON code fence, and an unambiguous flat single
    box are normalized without requesting another model observation.
    """
    if not isinstance(text, str):
        return None
    first_line, separator, body = text.strip().partition("\n")
    if not separator:
        return None
    answer = parse_answer_text(first_line)
    if answer is None or first_line.strip() != answer:
        return None
    body = body.strip()
    normalized = False
    if body.startswith("```json\n") and body.endswith("```"):
        body = body[len("```json\n"):-3].strip()
        normalized = True
    try:
        payload = json.loads(
            body,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite,
        )
    except json.JSONDecodeError:
        payload = _normalize_box_brackets(body)
        if payload is None:
            return None
        normalized = True
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict) or set(payload) != {"task", "evidence", "boxes"}:
        return None
    task, evidence, raw_boxes = payload["task"], payload["evidence"], payload["boxes"]
    if not isinstance(task, str) or task not in {"text", "attribute", "relation", "count", "other"}:
        return None
    if not isinstance(evidence, str) or evidence not in {"sufficient", "insufficient", "unknown"}:
        return None
    parsed_boxes = _parse_box_list(raw_boxes)
    if parsed_boxes is None:
        return None
    boxes, boxes_normalized = parsed_boxes
    normalized = normalized or boxes_normalized
    return ScoutOutput(answer=answer, task=task, evidence=evidence, boxes=boxes,
                       format_normalized=normalized)


def _parse_box_list(raw_boxes: object) -> tuple[tuple[tuple[float, float, float, float], ...], bool] | None:
    """Normalize and validate the same box grammar for both Scout schemas."""
    normalized = False
    while (isinstance(raw_boxes, list) and len(raw_boxes) == 1
           and isinstance(raw_boxes[0], list) and len(raw_boxes[0]) == 1
           and isinstance(raw_boxes[0][0], list)):
        raw_boxes = raw_boxes[0]
        normalized = True
    if raw_boxes == [[]]:
        raw_boxes = []
        normalized = True
    if isinstance(raw_boxes, list) and len(raw_boxes) == 4 and all(
        isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        for value in raw_boxes
    ):
        raw_boxes = [raw_boxes]
        normalized = True
    if not isinstance(raw_boxes, list) or len(raw_boxes) > 2:
        return None
    boxes: list[tuple[float, float, float, float]] = []
    for raw_box in raw_boxes:
        if not isinstance(raw_box, list) or len(raw_box) != 4:
            return None
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in raw_box
        ):
            return None
        x1, y1, x2, y2 = (float(value) for value in raw_box)
        if x1 >= x2 or y1 >= y2:
            return None
        boxes.append((x1, y1, x2, y2))
    return tuple(boxes), normalized


def parse_region_output(text: object) -> RegionOutput | None:
    """Parse only task and original-coordinate boxes, without an answer field.

    Schema checks reject prose, answers, duplicate fields and nonfinite values.
    The legacy Scout's bracket and box-list normalization rules also apply.
    Geometry bounds and pixel conversion remain the crop policy's responsibility.
    """
    if not isinstance(text, str):
        return None
    body = text.strip()
    normalized = False
    if body.startswith("```json\n") and body.endswith("```"):
        body = body[len("```json\n"):-3].strip()
        normalized = True
    try:
        payload = json.loads(body, object_pairs_hook=_reject_duplicate_keys,
                             parse_constant=_reject_non_finite)
    except json.JSONDecodeError:
        payload = _normalize_box_brackets(body, region_only=True)
        if payload is None:
            return None
        normalized = True
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict) or set(payload) != {"task", "boxes"}:
        return None
    task = payload["task"]
    if not isinstance(task, str) or task not in {"text", "attribute", "relation", "count", "other"}:
        return None
    parsed_boxes = _parse_box_list(payload["boxes"])
    if parsed_boxes is None:
        return None
    boxes, boxes_normalized = parsed_boxes
    return RegionOutput(task=task, boxes=boxes,
                        format_normalized=normalized or boxes_normalized)
