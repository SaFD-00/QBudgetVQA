"""Frozen, pinned Qwen3-VL inference with durable pre-execution accounting.

Heavy libraries are imported only when QwenBackend is instantiated. Per-view
processing follows the public Qwen3VLProcessor image-placeholder expansion in
transformers 4.57.1, allowing distinct official max_pixels bounds per image.
"""

import math
import re
import time
import uuid
from typing import Any, Callable

from .contracts import CallResult, View
from .token_budget import (
    allocate_token_limits, preprocess_image_with_budget,
    validate_visual_request,
)

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"


def view_messages(views: list[View], prompt: str) -> list[dict[str, Any]]:
    """Expose exactly the image/text ordering used by the official template."""
    content = []
    for i, view in enumerate(views):
        description = f"View {i}: {view.label}."
        if view.bbox is not None:
            description += f" Original-image pixel bounding box: {tuple(view.bbox)}."
        content.extend([{"type": "text", "text": description}, {"type": "image", "image": view.image}])
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def validate_model_config(config: dict[str, Any]) -> dict[str, Any]:
    """Refuse substitutions, mutable revisions, or disallowed inference modes."""
    config = dict(config)
    if config.get("id", MODEL_ID) != MODEL_ID:
        raise ValueError(f"only the original {MODEL_ID} checkpoint is permitted")
    revision = config.get("revision", "")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("model revision must be a pinned full 40-character commit SHA")
    if config.get("dtype", "bfloat16") not in ("bf16", "bfloat16"):
        raise ValueError("the frozen model must use BF16")
    if config.get("attention", "sdpa") != "sdpa":
        raise ValueError("the experiment requires SDPA attention")
    config.update(id=MODEL_ID, dtype="bfloat16", attention="sdpa")
    return config


def validate_choice_token_ids(tokenizer: Any) -> dict[str, int]:
    """A-D confidence is defined only when each letter is one exact token."""
    result = {}
    for letter in "ABCD":
        ids = tokenizer.encode(letter, add_special_tokens=False)
        if len(ids) != 1 or tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        ) != letter:
            raise ValueError(f"choice {letter!r} is not one round-tripping tokenizer token")
        result[letter] = int(ids[0])
    if len(set(result.values())) != 4:
        raise ValueError("A-D must have distinct tokenizer IDs")
    return result


class FirstChoiceTokenConstraint:
    """Constrain only step one, without mutating raw generation logits."""

    def __init__(self, prompt_length: int, choice_ids: list[int], torch_module: Any):
        self.prompt_length = prompt_length
        self.choice_ids = choice_ids
        self.torch = torch_module

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        if input_ids.shape[-1] != self.prompt_length:
            return scores
        constrained = self.torch.full_like(scores, float("-inf"))
        constrained[:, self.choice_ids] = scores[:, self.choice_ids]
        return constrained


class QwenBackend:
    def __init__(
        self, model_config: dict[str, Any], on_event: Callable[[dict[str, Any]], None] | None = None
    ):
        self.config = validate_model_config(model_config)
        self.on_event = on_event
        import torch
        import transformers
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.torch = torch
        self.device = self.config.get("device", "cuda")
        if str(self.device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the configured Qwen device")
        common = {"revision": self.config["revision"], "trust_remote_code": False}
        if self.config.get("cache_dir"):
            common["cache_dir"] = self.config["cache_dir"]
        self.processor = AutoProcessor.from_pretrained(MODEL_ID, use_fast=False, **common)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": self.device}, **common,
        )
        self.model.eval()
        self.model.requires_grad_(False)
        if self.model.config.model_type != "qwen3_vl":
            raise ValueError("loaded model is not the original Qwen3-VL architecture")
        self.image_processor = self.processor.image_processor
        self.patch_size = int(self.image_processor.patch_size)
        self.merge_size = int(self.image_processor.merge_size)
        self.temporal_patch_size = int(self.image_processor.temporal_patch_size)
        vision = self.model.config.vision_config
        expected = (vision.patch_size, vision.spatial_merge_size, vision.temporal_patch_size)
        if (self.patch_size, self.merge_size, self.temporal_patch_size) != expected:
            raise ValueError("official image processor and model vision geometry disagree")
        self.image_token_id = int(self.model.config.image_token_id)
        if int(self.processor.image_token_id) != self.image_token_id:
            raise ValueError("processor and checkpoint disagree on image token ID")
        self.choice_ids = validate_choice_token_ids(self.processor.tokenizer)
        self.provenance = {
            "model_id": MODEL_ID, "model_revision": self.config["revision"],
            "resolved_revision": getattr(self.model.config, "_commit_hash", None),
            "dtype": "bfloat16", "attention": "sdpa",
            "processor_class": type(self.processor).__name__,
            "image_processor_class": type(self.image_processor).__name__,
            "patch_size": self.patch_size, "merge_size": self.merge_size,
            "temporal_patch_size": self.temporal_patch_size,
            "image_token_id": self.image_token_id,
            "torch_version": torch.__version__, "transformers_version": transformers.__version__,
        }
        if self.provenance["resolved_revision"] != self.config["revision"]:
            raise ValueError("loaded checkpoint commit does not match the pinned official revision")

    def _emit(self, event: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(event)

    def _clear_request_state(self) -> None:
        # Qwen caches RoPE deltas on its inner model during generation. They
        # belong only to the current request, like its ephemeral dynamic KV.
        self.model.model.rope_deltas = None

    def _prepare(self, views: list[View], prompt: str) -> tuple[dict[str, Any], dict[str, Any]]:
        started = time.perf_counter()
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be nonempty text")
        image_token = self.processor.image_token
        reserved = [image_token, self.processor.video_token, "<|placeholder|>"]
        if any(token in prompt or any(token in view.label for view in views) for token in reserved):
            raise ValueError("prompt and view labels must not contain reserved visual placeholders")
        assigned = [view.token_limit for view in views]
        request_limit = self.config.get("max_visual_tokens", sum(assigned) if assigned else None)
        limits = allocate_token_limits(assigned, request_limit)
        processed, metadata = [], []
        for view, cap in zip(views, limits):
            batch, info = preprocess_image_with_budget(self.image_processor, view.image, cap)
            source_info = getattr(view.image, "info", {})
            info.update(
                label=view.label, bbox=list(view.bbox) if view.bbox is not None else None,
                input_size=list(view.image.size),
                source_size=list(source_info.get("source_size", view.image.size)),
                source_bbox=source_info.get("source_bbox", view.bbox),
                assigned_token_limit=view.token_limit,
            )
            processed.append(batch)
            metadata.append(info)
        template = self.processor.apply_chat_template(
            view_messages(views, prompt), tokenize=False, add_generation_prompt=True,
        )
        if template.count(image_token) != len(views):
            raise ValueError("chat template image order does not match the supplied views")
        # This is the public official processor's expansion, performed after
        # separately processing each image with its own max_pixels setting.
        chunks = template.split(image_token)
        expanded = chunks[0]
        for info, suffix in zip(metadata, chunks[1:]):
            expanded += image_token * info["visual_tokens"] + suffix
        inputs = dict(self.processor.tokenizer(
            [expanded], padding=False, return_token_type_ids=False,
            return_tensors="pt", add_special_tokens=False,
        ))
        if processed:
            inputs["pixel_values"] = self.torch.cat([x["pixel_values"] for x in processed], dim=0)
            inputs["image_grid_thw"] = self.torch.cat([x["image_grid_thw"] for x in processed], dim=0)
        counts = validate_visual_request(
            inputs, self.merge_size, self.image_token_id, limits, request_limit,
        )
        input_tokens = int(inputs["input_ids"].shape[-1])
        return inputs, {
            "visual_tokens": sum(counts), "visual_tokens_per_view": counts,
            "image_grid_thw": [x["image_grid_thw"] for x in metadata],
            "input_tokens": input_tokens, "input_text_tokens": input_tokens - sum(counts),
            "preprocess_seconds": time.perf_counter() - started,
            "views": metadata, "request_visual_token_limit": request_limit,
        }

    def _memory(self) -> dict[str, int]:
        if not str(self.device).startswith("cuda"):
            return {"peak_memory_allocated_bytes": 0, "peak_memory_reserved_bytes": 0}
        return {
            "peak_memory_allocated_bytes": int(self.torch.cuda.max_memory_allocated(self.device)),
            "peak_memory_reserved_bytes": int(self.torch.cuda.max_memory_reserved(self.device)),
        }

    def infer(
        self, views: list[View], prompt: str, stage: str, max_new_tokens: int,
        *, answer_mode: str = "choice_first",
    ) -> CallResult:
        if answer_mode not in {"choice_first", "free_text"}:
            raise ValueError("answer_mode must be choice_first or free_text")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        inputs, usage = self._prepare(views, prompt)
        call_id = str(uuid.uuid4())
        usage.update(call_id=call_id, stage=stage, provenance=self.provenance,
                     max_new_tokens=max_new_tokens, num_beams=1, do_sample=False,
                     answer_mode=answer_mode, prompt=prompt)
        # The runner's callback must durably journal and authorize this attempt.
        # A callback exception propagates before transfer, forward, or generate.
        self._emit({"event": "call_started", **usage, "usage": dict(usage)})
        started = time.perf_counter()
        generated_tokens = 0
        output = None
        try:
            self._clear_request_state()
            if str(self.device).startswith("cuda"):
                self.torch.cuda.synchronize(self.device)
                self.torch.cuda.reset_peak_memory_stats(self.device)
            device_inputs = {key: value.to(self.device) for key, value in inputs.items()}
            from transformers import LogitsProcessorList
            processors = []
            if answer_mode == "choice_first":
                processors.append(FirstChoiceTokenConstraint(
                    usage["input_tokens"], list(self.choice_ids.values()), self.torch,
                ))
            with self.torch.inference_mode():
                output = self.model.generate(
                    **device_inputs, max_new_tokens=max_new_tokens,
                    do_sample=False, num_beams=1, num_return_sequences=1,
                    use_cache=True, cache_implementation="dynamic", past_key_values=None,
                    return_dict_in_generate=True, output_logits=answer_mode == "choice_first", output_scores=False,
                    logits_processor=LogitsProcessorList(processors),
                )
            if str(self.device).startswith("cuda"):
                self.torch.cuda.synchronize(self.device)
            generated = output.sequences[0, usage["input_tokens"]:]
            generated_tokens = int(generated.shape[0])
            if not generated_tokens:
                raise RuntimeError("Qwen generation returned no tokens")
            # Free-text first-step logits score the start of an observation,
            # not the final answer. Never expose them as choice confidence.
            logits, answer = {}, None
            if answer_mode == "choice_first":
                if not output.logits:
                    raise RuntimeError("Qwen generation returned no first-step logits")
                logits = {letter: float(output.logits[0][0, token].item())
                          for letter, token in self.choice_ids.items()}
                if not all(math.isfinite(value) for value in logits.values()):
                    raise RuntimeError("non-finite raw A-D logits")
                chosen_id = int(generated[0].item())
                answer = next((letter for letter, token in self.choice_ids.items() if token == chosen_id), None)
                if answer is None:
                    raise RuntimeError("first generated token violated the A-D constraint")
            text = self.processor.tokenizer.decode(
                generated, skip_special_tokens=True, clean_up_tokenization_spaces=False,
            )
            usage.update(
                latency_seconds=time.perf_counter() - started,
                generated_tokens=generated_tokens, raw_output=text,
                choice_logits=logits, answer=answer, **self._memory(),
            )
        except BaseException as exc:
            usage.update(
                latency_seconds=time.perf_counter() - started, generated_tokens=generated_tokens,
                error_type=type(exc).__name__, error=str(exc), **self._memory(),
            )
            self._emit({"event": "call_failed", **usage, "usage": dict(usage)})
            raise
        finally:
            self._clear_request_state()
            output = None  # release this request's returned dynamic KV and raw logits
        self._emit({"event": "call_completed", **usage, "usage": dict(usage)})
        return CallResult(text=text, answer=answer, choice_logits=logits, usage=usage)
