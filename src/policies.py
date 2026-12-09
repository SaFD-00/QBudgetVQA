"""Deterministic visual-token-budgeted policies for multiple-choice VQA."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .contracts import CallResult, PolicyResult, View
from .image_ops import (
    InvalidBox,
    as_rgb,
    crop_from_original,
    full_view_image,
    prepare_crop_boxes,
    tile_crops_2x2,
)
from .output_parser import answer_from_logits, parse_answer_text, parse_evidence_answer, parse_region_output, parse_scout_output

_PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"
_VALID_POLICIES = {"global", "uniform", "fixed_crop", "adaptive_global", "global_evidence", "raw_localized_crop", "question_routed"}
_STANDALONE_EVIDENCE_ANSWER = re.compile(
    r"[ \t]*(?:(?:Final[ \t]+)?Answer[ \t]*:[ \t]*)?[ABCD][.!]?[ \t]*",
    re.IGNORECASE,
)


def _remove_standalone_answer_lines(text: str) -> tuple[str, list[str]]:
    """Remove only whole answer lines, preserving every other character.

    This does not extract facts, correct prose, or interpret option letters
    inside an observation. The original output remains in the call record.
    """
    kept, removed = [], []
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        if _STANDALONE_EVIDENCE_ANSWER.fullmatch(body) is not None:
            removed.append(body)
        else:
            kept.append(line)
    return "".join(kept), removed


def _prompt(name: str) -> str:
    return (_PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8")


def _selected_prompt(policy: Mapping[str, Any], key: str, default: str) -> str:
    """Select a tracked prompt file relative to the project's prompts folder."""
    filename = policy.get(key, f"{default}.txt")
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError(f"policy.{key} must name a prompt file")
    path = (_PROMPT_DIR / (filename if Path(filename).suffix else f"{filename}.txt")).resolve()
    # Keeping templates in this directory makes the runner's source hash cover
    # every selected prompt, including resume verification.
    if path.parent != _PROMPT_DIR.resolve() or path.suffix != ".txt":
        raise ValueError(f"policy.{key} must be a .txt file directly inside prompts/")
    return path.read_text(encoding="utf-8")


def _sections(config: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]:
    policy = config.get("policy", config)
    budget = config.get("budget", {})
    inference = config.get("inference", {})
    if not isinstance(policy, Mapping) or not isinstance(budget, Mapping) or not isinstance(inference, Mapping):
        raise TypeError("config policy, budget, and inference entries must be mappings")
    return policy, budget, inference


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _instance_limit(budget: Mapping[str, Any]) -> int:
    value = budget.get("instance_limit", budget.get("limit"))
    return _positive_int(value, "budget.instance_limit")


def _choices_text(choices: Mapping[str, Any] | Sequence[Any]) -> str:
    labels = ("A", "B", "C", "D")
    if isinstance(choices, Mapping):
        if set(choices) != set(labels):
            raise ValueError("choices must have exactly the A, B, C, and D keys")
        values = [choices[label] for label in labels]
    elif isinstance(choices, Sequence) and not isinstance(choices, (str, bytes)) and len(choices) == 4:
        values = list(choices)
    else:
        raise TypeError("choices must be a four-item sequence or an A–D mapping")
    return "\n".join(f"{label}. {value}" for label, value in zip(labels, values))


def _format_question(template: str, question: str, choices: Mapping[str, Any] | Sequence[Any], **kwargs: str) -> str:
    if not isinstance(question, str):
        raise TypeError("question must be a string")
    return template.format(question=question, choices=_choices_text(choices), **kwargs)


def _view_description(label: str, bbox: tuple[int, int, int, int] | None) -> str:
    if bbox is None:
        return f"{label}: overview of the full original image."
    x1, y1, x2, y2 = bbox
    return (
        f"{label}: crop from original pixel coordinates "
        f"[x1={x1}, y1={y1}, x2={x2}, y2={y2}] (origin at top-left)."
    )


def _call_visual_tokens(result: CallResult) -> int:
    usage = result.usage
    if not isinstance(usage, Mapping) or "visual_tokens" not in usage:
        raise ValueError("Backend CallResult.usage must contain actual visual_tokens")
    visual_tokens = usage["visual_tokens"]
    if isinstance(visual_tokens, bool) or not isinstance(visual_tokens, int) or visual_tokens < 0:
        raise ValueError("usage.visual_tokens must be a non-negative integer")
    return visual_tokens


def _infer(
    backend: Any,
    *,
    views: list[View],
    prompt: str,
    stage: str,
    max_new_tokens: int,
    budget_limit: int,
    cumulative_before: int,
    answer_mode: str = "choice_first",
) -> tuple[CallResult, int]:
    planned = sum(view.token_limit for view in views)
    if (views and planned <= 0) or cumulative_before + planned > budget_limit:
        raise AssertionError(
            f"Planned {stage} view budget {planned} after {cumulative_before} exceeds {budget_limit}"
        )
    kwargs = dict(views=views, prompt=prompt, stage=stage, max_new_tokens=max_new_tokens)
    if answer_mode != "choice_first":
        kwargs["answer_mode"] = answer_mode
    result = backend.infer(**kwargs)
    actual = _call_visual_tokens(result)
    if actual > planned:
        raise AssertionError(f"Backend used {actual} visual tokens for views capped at {planned}")
    cumulative = cumulative_before + actual
    if cumulative > budget_limit:
        raise AssertionError(f"Actual cumulative visual tokens {cumulative} exceed {budget_limit}")
    return result, cumulative


def _answer_and_source(result: CallResult) -> tuple[str, str]:
    answer = parse_answer_text(result.text)
    if answer is not None:
        return answer, "text"
    answer = answer_from_logits(result.choice_logits)
    if answer is not None:
        return answer, "choice_logits"
    raise ValueError("Could not parse an A–D answer and this call has no usable choice logits")


def _prior_calibration_alpha(policy: Mapping[str, Any], inference: Mapping[str, Any]) -> float | None:
    """Validate the opt-in setting without changing any absent-setting path."""
    if "prior_calibration_alpha" not in policy:
        return None
    alpha = policy["prior_calibration_alpha"]
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not 0 <= alpha <= 2
        or not math.isfinite(alpha)
    ):
        raise ValueError("policy.prior_calibration_alpha must be finite numeric between 0 and 2")
    name = policy.get("name")
    if name != "global" and not (
        name == "global_evidence" and policy.get("evidence_mode", "joint") == "joint_clean_reader"
    ):
        raise ValueError("prior calibration supports only global or global_evidence joint_clean_reader")
    if _positive_int(inference.get("reader_max_new_tokens", 1), "inference.reader_max_new_tokens") != 1:
        raise ValueError("prior calibration requires inference.reader_max_new_tokens=1")
    return float(alpha)


def _calibration_logits(result: CallResult, role: str) -> dict[str, float]:
    logits = result.choice_logits
    values = {}
    for choice in "ABCD":
        value = logits.get(choice) if isinstance(logits, Mapping) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Prior calibration requires finite raw A-D logits for {role}")
        try:
            number = float(value)
        except OverflowError as error:
            raise ValueError(f"Prior calibration requires finite raw A-D logits for {role}") from error
        if not math.isfinite(number):
            raise ValueError(f"Prior calibration requires finite raw A-D logits for {role}")
        values[choice] = number
    return values


def _calibrated_answer(
    observed: CallResult,
    prior: CallResult,
    alpha: float,
    prior_prompt: str,
    *,
    observed_source_prefix: str = "",
) -> tuple[str, dict[str, Any]]:
    """Postprocess same-call raw logits; never rewrite either model response."""
    observed_logits = _calibration_logits(observed, "observed call")
    prior_logits = _calibration_logits(prior, "prior call")
    corrected = {choice: observed_logits[choice] - alpha * prior_logits[choice] for choice in "ABCD"}
    if not all(math.isfinite(score) for score in corrected.values()):
        raise ValueError("Prior calibration produced non-finite corrected A-D scores")
    # max preserves the ABCD iteration order for exact ties.
    answer = max("ABCD", key=corrected.__getitem__)
    observed_answer, observed_source = _answer_and_source(observed)
    prior_answer, prior_source = _answer_and_source(prior)
    return answer, {
        "alpha": alpha,
        "decision_rule": "argmax(observed_raw_logit - alpha * prior_raw_logit)",
        "tie_break": "ABCD",
        "observed_answer": observed_answer,
        "observed_parse_status": f"{observed_source_prefix}{observed_source}",
        "prior_answer": prior_answer,
        "prior_parse_status": prior_source,
        "observed_logits": observed_logits,
        "prior_logits": prior_logits,
        "corrected_scores": corrected,
        "prior_prompt": prior_prompt,
    }


def _logits_confidence(choice_logits: Mapping[str, Any]) -> tuple[str, float, float] | None:
    if any(
        isinstance(choice_logits.get(choice), bool)
        or not isinstance(choice_logits.get(choice), (int, float))
        or not math.isfinite(choice_logits[choice])
        for choice in ("A", "B", "C", "D")
    ):
        return None
    values = [float(choice_logits[choice]) for choice in ("A", "B", "C", "D")]
    maximum = max(values)
    exp_values = [math.exp(value - maximum) for value in values]
    total = sum(exp_values)
    probabilities = [value / total for value in exp_values]
    ranked = sorted(zip(("A", "B", "C", "D"), probabilities), key=lambda item: (-item[1], item[0]))
    return ranked[0][0], ranked[0][1], ranked[0][1] - ranked[1][1]


def _early_stop_settings(policy: Mapping[str, Any]) -> tuple[bool, float, float]:
    setting = policy.get("early_stop", False)
    if isinstance(setting, Mapping):
        enabled = bool(setting.get("enabled", False))
        default_probability = setting.get("min_probability", 0.8)
        default_margin = setting.get("min_margin", 0.25)
    else:
        enabled = bool(setting)
        thresholds = policy.get("early_stop_thresholds", {})
        if not isinstance(thresholds, Mapping):
            raise TypeError("policy.early_stop_thresholds must be a mapping")
        default_probability = thresholds.get("min_probability", 0.8)
        default_margin = thresholds.get("min_margin", 0.25)
    probability, margin = default_probability, default_margin
    if (
        isinstance(probability, bool)
        or not isinstance(probability, (int, float))
        or not math.isfinite(probability)
        or not 0 <= probability <= 1
    ):
        raise ValueError("early-stop min_probability must be between 0 and 1")
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not math.isfinite(margin) or not 0 <= margin <= 1:
        raise ValueError("early-stop min_margin must be between 0 and 1")
    return enabled, float(probability), float(margin)


def _adaptive_thresholds(policy: Mapping[str, Any]) -> tuple[float, float]:
    thresholds = policy.get("early_stop_thresholds", {})
    if not isinstance(thresholds, Mapping):
        raise TypeError("policy.early_stop_thresholds must be a mapping")
    probability = thresholds.get("min_probability", 0.8)
    margin = thresholds.get("min_margin", 0.25)
    if (
        isinstance(probability, bool)
        or not isinstance(probability, (int, float))
        or not math.isfinite(probability)
        or not 0 <= probability <= 1
    ):
        raise ValueError("early-stop min_probability must be between 0 and 1")
    if (
        isinstance(margin, bool)
        or not isinstance(margin, (int, float))
        or not math.isfinite(margin)
        or not 0 <= margin <= 1
    ):
        raise ValueError("early-stop min_margin must be between 0 and 1")
    return float(probability), float(margin)


def _finish(
    policy_name: str,
    call: CallResult,
    calls: list[CallResult],
    visual_tokens: int,
    budget_limit: int,
    *,
    metadata: dict[str, Any] | None = None,
) -> PolicyResult:
    answer, parse_source = _answer_and_source(call)
    details = {
        "policy": policy_name,
        "budget_limit": budget_limit,
        "visual_tokens": visual_tokens,
        "parse_status": parse_source,
        "call_count": len(calls),
    }
    if metadata:
        details.update(metadata)
    return PolicyResult(answer=answer, calls=[result.to_dict() for result in calls], metadata=details)


def _make_uniform_views(image, global_tokens: int, local_tokens: int) -> list[View]:
    local_caps = [local_tokens // 4 + (1 if index < local_tokens % 4 else 0) for index in range(4)]
    views = [View(full_view_image(image), global_tokens, label="overview", bbox=None)]
    for index, ((crop, box), cap) in enumerate(zip(tile_crops_2x2(image), local_caps), start=1):
        views.append(View(crop, cap, label=f"tile_{index}", bbox=box))
    return views


def _fixed_crop_boxes(
    image,
    scout,
    padding: float,
    min_short_side_fraction: float,
    bounds_tolerance: float,
    iou_threshold: float,
) -> tuple[list[tuple[int, int, int, int]] | None, str | None]:
    if scout is None:
        return None, "invalid_scout_output"
    if scout.task == "count":
        return None, "count_uses_coverage_fallback"
    if not scout.boxes:
        return None, "no_localized_boxes"
    try:
        boxes = prepare_crop_boxes(
            scout.boxes,
            image.size,
            padding=padding,
            min_short_side_fraction=min_short_side_fraction,
            bounds_tolerance=bounds_tolerance,
            iou_threshold=iou_threshold,
        )
    except (InvalidBox, TypeError, ValueError):
        return None, "invalid_box"
    if scout.task == "relation" and len(boxes) != 2:
        return None, "relation_requires_two_distinct_boxes"
    if not boxes or len(boxes) > 2:
        return None, "invalid_box_count"
    return boxes, None


def _make_reader_views(image, boxes, global_tokens: int, local_tokens: int) -> tuple[list[View], str]:
    full = View(full_view_image(image), global_tokens, label="overview", bbox=None)
    if boxes is None:
        tile_caps = [local_tokens // 4 + (1 if index < local_tokens % 4 else 0) for index in range(4)]
        views = [full]
        for index, ((crop, box), cap) in enumerate(zip(tile_crops_2x2(image), tile_caps), start=1):
            views.append(View(crop, cap, label=f"fallback_tile_{index}", bbox=box))
        return views, "fallback_tiles"
    local_caps = [local_tokens // len(boxes) + (1 if index < local_tokens % len(boxes) else 0) for index in range(len(boxes))]
    views = [full]
    for index, (box, cap) in enumerate(zip(boxes, local_caps), start=1):
        views.append(View(crop_from_original(image, box), cap, label=f"crop_{index}", bbox=box))
    return views, "guided_crops"


def _question_routes(policy: Mapping[str, Any], budget_limit: int) -> tuple[re.Pattern[str], dict[str, Mapping[str, Any]]]:
    """Validate both fixed leaf routes before any model call can begin."""
    pattern = policy.get("question_pattern")
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError("policy.question_pattern must be a non-empty regex string")
    try:
        compiled = re.compile(pattern, re.IGNORECASE)
    except re.error as error:
        raise ValueError("policy.question_pattern must be a valid regex") from error
    if compiled.search("") is not None:
        raise ValueError("policy.question_pattern must not match an empty question")

    routes = {}
    for branch in ("matched", "default"):
        child = policy.get(branch)
        if not isinstance(child, Mapping) or set(child) != {"policy", "budget", "inference"}:
            raise ValueError(f"policy.{branch} must contain only policy, budget, and inference mappings")
        child_policy, child_budget, child_inference = _sections(child)
        child_name = child_policy.get("name")
        if child_name not in {"global", "global_evidence"}:
            raise ValueError(f"policy.{branch} must be a non-recursive global or global_evidence child")
        _prior_calibration_alpha(child_policy, child_inference)
        child_limit = _instance_limit(child_budget)
        child_mean_limit = _positive_int(child_budget.get("limit"), f"policy.{branch}.budget.limit")
        if child_mean_limit != child_limit:
            raise ValueError(f"policy.{branch} child budget.limit must equal its instance_limit")
        global_tokens = _positive_int(
            child_policy.get("reader_global_tokens", child_limit),
            f"policy.{branch}.policy.reader_global_tokens",
        )
        if child_limit > budget_limit or global_tokens > child_limit:
            raise AssertionError(f"policy.{branch} child view or instance cap exceeds its enclosing budget")
        _positive_int(child_inference.get("reader_max_new_tokens", 1), f"policy.{branch}.inference.reader_max_new_tokens")
        if child_name == "global_evidence":
            mode = child_policy.get("evidence_mode", "joint")
            if mode not in {"joint", "caption_reader", "joint_clean_reader"}:
                raise ValueError("policy.evidence_mode must be joint, caption_reader, or joint_clean_reader")
            malformed = child_policy.get("malformed_action", "fail")
            if malformed not in {"fail", "text_reader"}:
                raise ValueError("policy.malformed_action must be fail or text_reader")
            _positive_int(child_inference.get("evidence_max_new_tokens", 160), f"policy.{branch}.inference.evidence_max_new_tokens")
            _selected_prompt(child_policy, "prompt_template", "evidence_caption" if mode == "caption_reader" else "evidence_joint")
            if mode in {"caption_reader", "joint_clean_reader"} or malformed == "text_reader":
                reader_default = "evidence_clean_reader" if mode == "joint_clean_reader" else "evidence_reader"
                _selected_prompt(child_policy, "reader_prompt_template", reader_default)
        else:
            _selected_prompt(child_policy, "prompt_template", "global")
        routes[branch] = child
    return compiled, routes


def run_policy(
    image,
    question: str,
    choices: Mapping[str, Any] | Sequence[Any],
    backend: Any,
    config: dict[str, Any],
) -> PolicyResult:
    """Run one stateless policy instance under its actual cumulative token cap.

    ``config`` is the complete YAML mapping (with ``policy``, ``budget``, and
    ``inference`` sections), or a policy mapping with a sibling ``budget``.
    The backend must report actual image-token usage in every CallResult.
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")
    policy, budget, inference = _sections(config)
    name = policy.get("name")
    if name not in _VALID_POLICIES:
        raise ValueError(f"policy.name must be one of {sorted(_VALID_POLICIES)}")
    calibration_alpha = _prior_calibration_alpha(policy, inference)
    image = as_rgb(image)
    budget_limit = _instance_limit(budget)
    choices_text = _choices_text(choices)
    reader_max = _positive_int(inference.get("reader_max_new_tokens", 1), "inference.reader_max_new_tokens")

    if name == "question_routed":
        if not isinstance(question, str):
            raise TypeError("question must be a string")
        pattern, routes = _question_routes(policy, budget_limit)
        match = pattern.search(question)
        branch = "matched" if match is not None else "default"
        child = run_policy(image, question, choices, backend, routes[branch])
        return PolicyResult(
            answer=child.answer,
            calls=child.calls,
            metadata={
                **child.metadata,
                "policy": name,
                "budget_limit": budget_limit,
                "routed_policy": child.metadata["policy"],
                "routed_budget_limit": child.metadata["budget_limit"],
                "question_routing": {
                    "pattern": policy["question_pattern"],
                    "ignore_case": True,
                    "branch": branch,
                    "matched_text": match.group(0) if match is not None else None,
                    "match_span": list(match.span()) if match is not None else None,
                },
            },
        )

    if name == "global_evidence":
        global_tokens = _positive_int(policy.get("reader_global_tokens", budget_limit), "policy.reader_global_tokens")
        if global_tokens > budget_limit:
            raise AssertionError("Evidence view token limit exceeds budget.instance_limit")
        mode = policy.get("evidence_mode", "joint")
        malformed = policy.get("malformed_action", "fail")
        if mode not in {"joint", "caption_reader", "joint_clean_reader"}:
            raise ValueError("policy.evidence_mode must be joint, caption_reader, or joint_clean_reader")
        if malformed not in {"fail", "text_reader"}:
            raise ValueError("policy.malformed_action must be fail or text_reader")
        evidence_max = _positive_int(inference.get("evidence_max_new_tokens", 160), "inference.evidence_max_new_tokens")
        template = _selected_prompt(policy, "prompt_template", "evidence_caption" if mode == "caption_reader" else "evidence_joint")
        prompt = _format_question(template, question, choices)
        calibration_reader_template = None
        if calibration_alpha is not None:
            calibration_reader_template = _selected_prompt(policy, "reader_prompt_template", "evidence_clean_reader")
            prior_prompt = _format_question(calibration_reader_template, question, choices, evidence="N/A")
        evidence_call, consumed = _infer(
            backend, views=[View(full_view_image(image), global_tokens, label="overview", bbox=None)],
            prompt=prompt, stage="evidence", max_new_tokens=evidence_max,
            budget_limit=budget_limit, cumulative_before=0, answer_mode="free_text",
        )
        calls = [evidence_call]
        answer = parse_evidence_answer(evidence_call.text) if mode != "caption_reader" else None
        source = "marked_evidence_answer"
        used_reader = mode in {"caption_reader", "joint_clean_reader"} or (answer is None and malformed == "text_reader")
        clean_metadata = {}
        if used_reader:
            reader_evidence = evidence_call.text
            if mode == "joint_clean_reader":
                reader_evidence, removed_lines = _remove_standalone_answer_lines(evidence_call.text)
                clean_metadata = {
                    "visual_answer": answer,
                    "removed_answer_lines": removed_lines,
                    "reader_evidence": reader_evidence,
                    "reader_evidence_empty": not reader_evidence.strip(),
                }
                if not reader_evidence.strip():
                    reader_evidence = "[No factual observations remain after removing standalone answer lines.]"
            reader_default = "evidence_clean_reader" if mode == "joint_clean_reader" else "evidence_reader"
            reader_template = (calibration_reader_template if calibration_alpha is not None
                               else _selected_prompt(policy, "reader_prompt_template", reader_default))
            reader_prompt = _format_question(reader_template, question, choices, evidence=reader_evidence)
            if mode == "joint_clean_reader":
                clean_metadata["reader_input"] = reader_prompt
            reader_call, consumed = _infer(
                backend, views=[], prompt=reader_prompt, stage="evidence_reader",
                max_new_tokens=reader_max, budget_limit=budget_limit, cumulative_before=consumed,
            )
            calls.append(reader_call)
            if calibration_alpha is None:
                answer, reader_source = _answer_and_source(reader_call)
                source = f"text_reader_{reader_source}"
            else:
                prior_call, consumed = _infer(
                    backend, views=[], prompt=prior_prompt, stage="evidence_prior",
                    max_new_tokens=1, budget_limit=budget_limit, cumulative_before=consumed,
                )
                calls.append(prior_call)
                answer, calibration = _calibrated_answer(
                    reader_call, prior_call, calibration_alpha, prior_prompt,
                    observed_source_prefix="text_reader_",
                )
                clean_metadata["prior_calibration"] = calibration
                source = "prior_calibrated_logits"
        if answer is None:
            raise ValueError("Evidence output has no strict terminal Answer: A-D or JSON answer")
        return PolicyResult(
            answer=answer, calls=[call.to_dict() for call in calls],
            metadata={"policy": name, "budget_limit": budget_limit, "visual_tokens": consumed,
                      "call_count": len(calls), "parse_status": source, "evidence_mode": mode,
                      "text_reader_used": used_reader, "malformed_action": malformed,
                      **clean_metadata},
        )

    if name == "adaptive_global":
        scout_tokens = _positive_int(policy.get("scout_tokens"), "policy.scout_tokens")
        reader_global_tokens = _positive_int(
            policy.get("reader_global_tokens"), "policy.reader_global_tokens"
        )
        if scout_tokens + reader_global_tokens > budget_limit:
            raise AssertionError("Adaptive-global view token limits exceed budget.instance_limit")
        min_probability, min_margin = _adaptive_thresholds(policy)
        prompt = _format_question(_selected_prompt(policy, "prompt_template", "global"), question, choices)
        scout_call, consumed = _infer(
            backend,
            views=[View(full_view_image(image), scout_tokens, label="overview", bbox=None)],
            prompt=prompt,
            stage="adaptive_scout",
            max_new_tokens=reader_max,
            budget_limit=budget_limit,
            cumulative_before=0,
        )
        confidence = (
            _logits_confidence(scout_call.choice_logits)
            if isinstance(scout_call.choice_logits, Mapping)
            else None
        )
        scout_answer = parse_answer_text(scout_call.text)
        escalation_reason: str | None = None
        if confidence is None:
            escalation_reason = "missing_or_nonfinite_logits"
            scout_probability = None
            scout_margin = None
        else:
            logits_answer, scout_probability, scout_margin = confidence
            if scout_answer is None:
                escalation_reason = "missing_scout_answer"
            elif scout_answer != logits_answer:
                escalation_reason = "answer_disagrees_with_logits"
            elif scout_probability < min_probability or scout_margin < min_margin:
                escalation_reason = "confidence_below_threshold"

        thresholds_metadata = {
            "min_probability": min_probability,
            "min_margin": min_margin,
        }
        if escalation_reason is None:
            return _finish(
                name,
                scout_call,
                [scout_call],
                consumed,
                budget_limit,
                metadata={
                    "early_stopped": True,
                    "escalated": False,
                    "early_stop_reason": "gate_passed",
                    "scout_probability": scout_probability,
                    "scout_margin": scout_margin,
                    "early_stop_thresholds": thresholds_metadata,
                },
            )

        reader_call, consumed = _infer(
            backend,
            views=[View(full_view_image(image), reader_global_tokens, label="overview", bbox=None)],
            prompt=prompt,
            stage="adaptive_reader",
            max_new_tokens=reader_max,
            budget_limit=budget_limit,
            cumulative_before=consumed,
        )
        return _finish(
            name,
            reader_call,
            [scout_call, reader_call],
            consumed,
            budget_limit,
            metadata={
                "early_stopped": False,
                "escalated": True,
                "early_stop_reason": escalation_reason,
                "scout_probability": scout_probability,
                "scout_margin": scout_margin,
                "early_stop_thresholds": thresholds_metadata,
            },
        )

    if name == "global":
        global_tokens = _positive_int(policy.get("reader_global_tokens", budget_limit), "policy.reader_global_tokens")
        if global_tokens > budget_limit:
            raise AssertionError("Global view token limit exceeds budget.instance_limit")
        prompt = _format_question(_selected_prompt(policy, "prompt_template", "global"), question, choices)
        result, consumed = _infer(
            backend,
            views=[View(full_view_image(image), global_tokens, label="overview", bbox=None)],
            prompt=prompt,
            stage="global",
            max_new_tokens=reader_max,
            budget_limit=budget_limit,
            cumulative_before=0,
        )
        if calibration_alpha is not None:
            prior_call, consumed = _infer(
                backend, views=[], prompt=prompt, stage="global_prior", max_new_tokens=1,
                budget_limit=budget_limit, cumulative_before=consumed,
            )
            answer, calibration = _calibrated_answer(result, prior_call, calibration_alpha, prompt)
            return PolicyResult(
                answer=answer, calls=[call.to_dict() for call in (result, prior_call)],
                metadata={"policy": name, "budget_limit": budget_limit, "visual_tokens": consumed,
                          "parse_status": "prior_calibrated_logits", "call_count": 2,
                          "prior_calibration": calibration},
            )
        return _finish(name, result, [result], consumed, budget_limit)

    if name == "uniform":
        global_tokens = _positive_int(policy.get("reader_global_tokens", 256), "policy.reader_global_tokens")
        local_tokens = _positive_int(policy.get("reader_local_tokens"), "policy.reader_local_tokens")
        if global_tokens + local_tokens > budget_limit:
            raise AssertionError("Uniform view token limits exceed budget.instance_limit")
        views = _make_uniform_views(image, global_tokens, local_tokens)
        descriptions = "\n".join(
            _view_description(f"View {index}", view.bbox) for index, view in enumerate(views)
        )
        prompt = _format_question(
            _prompt("uniform"), question, choices, view_descriptions=descriptions
        )
        result, consumed = _infer(
            backend,
            views=views,
            prompt=prompt,
            stage="uniform",
            max_new_tokens=reader_max,
            budget_limit=budget_limit,
            cumulative_before=0,
        )
        return _finish(name, result, [result], consumed, budget_limit)

    raw_localization = name == "raw_localized_crop"
    scout_tokens = _positive_int(policy.get("scout_tokens"), "policy.scout_tokens")
    reader_global_tokens = _positive_int(policy.get("reader_global_tokens"), "policy.reader_global_tokens")
    reader_local_tokens = _positive_int(policy.get("reader_local_tokens"), "policy.reader_local_tokens")
    if scout_tokens + reader_global_tokens + reader_local_tokens > budget_limit:
        raise AssertionError("Fixed-crop view token limits exceed budget.instance_limit")
    scout_max = _positive_int(inference.get("scout_max_new_tokens", 128), "inference.scout_max_new_tokens")
    padding = policy.get("padding", 0.15)
    min_crop = policy.get("min_short_side_fraction", 0.05)
    bounds_tolerance = policy.get("bbox_bounds_tolerance", 50.0)
    iou_threshold = policy.get("near_duplicate_iou", 0.9)
    for value, key in ((padding, "padding"), (min_crop, "min_short_side_fraction"), (bounds_tolerance, "bbox_bounds_tolerance"), (iou_threshold, "near_duplicate_iou")):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"policy.{key} must be finite numeric")
    if padding < 0 or min_crop < 0 or bounds_tolerance < 0 or not 0 <= iou_threshold <= 1:
        raise ValueError("Invalid crop geometry setting")

    if raw_localization:
        if not isinstance(question, str):
            raise TypeError("question must be a string")
        scout_prompt = _selected_prompt(policy, "scout_prompt_template", "localize_raw").format(question=question)
    else:
        scout_prompt = _format_question(_prompt("scout"), question, choices)
    scout_call, consumed = _infer(
        backend,
        views=[View(full_view_image(image), scout_tokens, label="scout_overview", bbox=None)],
        prompt=scout_prompt,
        stage="raw_localize" if raw_localization else "scout",
        max_new_tokens=scout_max,
        budget_limit=budget_limit,
        cumulative_before=0,
        answer_mode="free_text" if raw_localization else "choice_first",
    )
    scout = parse_region_output(scout_call.text) if raw_localization else parse_scout_output(scout_call.text)
    scout_valid = scout is not None
    early_enabled, min_probability, min_margin = _early_stop_settings(policy)
    early_enabled = early_enabled and not raw_localization
    confidence = None if raw_localization else _logits_confidence(scout_call.choice_logits)
    early_reason = "disabled"
    if early_enabled:
        if not scout_valid:
            early_reason = "invalid_scout_output"
        elif scout.evidence != "sufficient":
            early_reason = "evidence_not_sufficient"
        elif scout.task in {"text", "relation", "count"}:
            early_reason = "task_requires_reobservation"
        elif confidence is None:
            early_reason = "missing_choice_logits"
        else:
            best_choice, probability, margin = confidence
            if scout.answer != best_choice:
                early_reason = "answer_disagrees_with_logits"
            elif probability < min_probability or margin < min_margin:
                early_reason = "confidence_below_threshold"
            else:
                early_reason = "gate_passed"
                return PolicyResult(
                    answer=scout.answer,
                    calls=[scout_call.to_dict()],
                    metadata={
                        "policy": name,
                        "budget_limit": budget_limit,
                        "visual_tokens": consumed,
                        "parse_status": "scout_valid_early_stop",
                        "call_count": 1,
                        "scout_parse_valid": True,
                        "scout_task": scout.task,
                        "scout_evidence": scout.evidence,
                        "early_stopped": True,
                        "early_stop_reason": early_reason,
                        "scout_probability": probability,
                        "scout_margin": margin,
                    },
                )

    boxes, fallback_reason = _fixed_crop_boxes(
        image,
        scout,
        float(padding),
        float(min_crop),
        float(bounds_tolerance),
        float(iou_threshold),
    )
    views, observation_mode = _make_reader_views(image, boxes, reader_global_tokens, reader_local_tokens)
    descriptions = "\n".join(
        _view_description(f"View {index}", view.bbox) for index, view in enumerate(views)
    )
    reader_prompt = _format_question(
        (_selected_prompt(policy, "reader_prompt_template", "localize_raw_reader")
         if raw_localization else _prompt("reader")),
        question, choices, view_descriptions=descriptions
    )
    reader_call, consumed = _infer(
        backend,
        views=views,
        prompt=reader_prompt,
        stage="reader",
        max_new_tokens=reader_max,
        budget_limit=budget_limit,
        cumulative_before=consumed,
    )
    answer, reader_parse = _answer_and_source(reader_call)
    metadata = {
        "parse_status": reader_parse,
        "call_count": 2,
        "scout_parse_valid": scout_valid,
        "scout_parse_status": ("normalized" if scout.format_normalized else "valid") if scout_valid else "invalid_fallback",
        "scout_task": scout.task if scout else "unknown",
        "scout_evidence": getattr(scout, "evidence", "unknown"),
        "early_stopped": False,
        "early_stop_reason": early_reason,
        "observation_mode": observation_mode,
        "fallback_reason": fallback_reason,
        "crop_boxes": [list(view.bbox) for view in views[1:]],
    }
    if raw_localization:
        metadata.pop("scout_evidence")
        metadata["scout_schema"] = "region_only"
    return PolicyResult(
        answer=answer,
        calls=[scout_call.to_dict(), reader_call.to_dict()],
        metadata={
            "policy": name,
            "budget_limit": budget_limit,
            "visual_tokens": consumed,
            **metadata,
        },
    )
