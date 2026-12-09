"""Run one independent GPU shard with a durable, conservative visual-call ledger."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import random
import re
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from .data import canonical_json, file_hash, object_hash, read_jsonl, validate_manifest

SCHEMA_VERSION = 1


class BudgetExceeded(RuntimeError):
    """The next call cannot execute without exceeding a cumulative budget."""


def code_hash(root: str | Path | None = None) -> str:
    root = Path(root) if root else Path(__file__).resolve().parent.parent
    digest = hashlib.sha256()
    paths = list((root / "src").rglob("*.py"))
    if (root / "prompts").exists():
        paths.extend(path for path in (root / "prompts").rglob("*") if path.is_file())
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def append_durable(path: str | Path, record: dict) -> None:
    """One append + fsync completes before the caller may start GPU work."""
    payload = (canonical_json(record) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        offset = 0
        while offset < len(payload):
            offset += os.write(fd, payload[offset:])
        os.fsync(fd)
    finally:
        os.close(fd)


def repair_truncated_tail(path: str | Path) -> None:
    """Only an uncommitted trailing fragment may be removed on an explicit resume."""
    path = Path(path)
    if not path.exists():
        return
    with path.open("rb+") as handle:
        content = handle.read()
        if content and not content.endswith(b"\n"):
            last_newline = content.rfind(b"\n")
            fragment = content[last_newline + 1:]
            # A fully written valid record without newline is still committed.
            try:
                json.loads(fragment)
            except (json.JSONDecodeError, UnicodeDecodeError):
                handle.seek(last_newline + 1)
                handle.truncate()
            else:
                handle.seek(0, os.SEEK_END)
                handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())


def event_value(event: dict, field: str, default: Any = 0) -> Any:
    return event.get(field, event.get("usage", {}).get(field, default))


def ledger_summary(events: list[dict], instance_id: str | None = None) -> dict:
    starts, endings = {}, {}
    for event in events:
        if instance_id is not None and event.get("instance_id") != instance_id:
            continue
        kind = event.get("event")
        if kind not in {"call_started", "call_completed", "call_failed"}:
            continue
        call_id = event.get("call_id")
        if not call_id:
            raise ValueError("A visual-call event has no call_id")
        if kind == "call_started":
            if call_id in starts:
                raise ValueError(f"Duplicate call start: {call_id}")
            starts[call_id] = event
        else:
            if call_id in endings:
                raise ValueError(f"Duplicate call completion: {call_id}")
            endings[call_id] = event
    if set(endings) - set(starts):
        raise ValueError("A call completion has no durable start")
    for call_id, ending in endings.items():
        start = starts[call_id]
        if ending.get('instance_id') != start.get('instance_id'):
            raise ValueError('A call completion changed its instance context')
        if event_value(ending, 'visual_tokens', event_value(start, 'visual_tokens')) != event_value(start, 'visual_tokens'):
            raise ValueError('A call completion changed its charged visual tokens')
    if any(not isinstance(event_value(start, 'visual_tokens'), int) or event_value(start, 'visual_tokens') < 0 for start in starts.values()):
        raise ValueError('Invalid durable visual-token count')
    return {"visual_tokens": sum(int(event_value(e, "visual_tokens")) for e in starts.values()),
            "calls": len(starts), "failed_calls": sum(e['event'] == 'call_failed' for e in endings.values()),
            "unresolved_calls": len(set(starts) - set(endings)),
            "generated_tokens": sum(int(event_value(e, "generated_tokens")) for e in endings.values()),
            "input_tokens": sum(int(event_value(e, "input_tokens")) for e in starts.values()),
            "input_text_tokens": sum(int(event_value(e, "input_text_tokens")) for e in starts.values()),
            "latency_seconds": sum(float(event_value(e, "latency_seconds")) for e in endings.values())}


class DurableLedger:
    def __init__(self, path: Path, *, instance_limit: int | None, total_limit: int):
        self.path = path
        self.events = read_jsonl(path) if path.exists() else []
        self.instance_limit = instance_limit
        self.total_limit = total_limit
        self.instance_id = None
        self.attempt = None
        self.total = ledger_summary(self.events)["visual_tokens"]
        self.instance_totals = defaultdict(int)
        self.started = {event['call_id'] for event in self.events if event.get('event') == 'call_started'}
        self.ended = {event['call_id'] for event in self.events if event.get('event') in {'call_completed', 'call_failed'}}
        for event in self.events:
            if event.get("event") == "call_started":
                self.instance_totals[event["instance_id"]] += int(event_value(event, "visual_tokens"))
        if self.total > total_limit or (instance_limit is not None and any(cost > instance_limit for cost in self.instance_totals.values())):
            raise BudgetExceeded("Existing durable attempts already exceed the configured budget")

    def on_event(self, event: dict) -> None:
        event = dict(event)
        event.update(instance_id=self.instance_id, attempt=self.attempt, recorded_at_unix=time.time())
        kind, call_id = event.get("event"), event.get("call_id")
        if self.instance_id is None or self.attempt is None:
            raise RuntimeError("Model called outside an independent instance context")
        if kind == "call_started":
            if not call_id or call_id in self.started:
                raise ValueError("Model call_id must be unique across resumes")
            cost = event_value(event, "visual_tokens", None)
            if not isinstance(cost, int) or cost < 0:
                raise ValueError("call_started must contain a nonnegative integer visual_tokens")
            proposed = self.instance_totals[self.instance_id] + cost
            if self.total + cost > self.total_limit or (self.instance_limit is not None and proposed > self.instance_limit):
                append_durable(self.path, {**event, "event": "budget_rejected", "reason": "cumulative visual budget exceeded"})
                raise BudgetExceeded(f"Call blocked before execution: instance={self.instance_id}, prior={self.instance_totals[self.instance_id]}, requested={cost}")
            append_durable(self.path, event)
            self.events.append(event)
            self.started.add(call_id)
            self.total += cost
            self.instance_totals[self.instance_id] = proposed
        elif kind in {"call_completed", "call_failed"}:
            if call_id not in self.started or call_id in self.ended:
                raise ValueError("Model completion must refer to one unfinished durable call")
            append_durable(self.path, event)
            self.events.append(event)
            self.ended.add(call_id)
        else:
            raise ValueError(f"Unexpected backend event: {kind}")


def shard_stem(index: int, count: int) -> str:
    return f"shard-{index:05d}-of-{count:05d}"


def select_rows(rows: list[dict], split: str, shard: tuple[int, int], limit: int | None = None) -> list[dict]:
    index, count = shard
    if count <= 0 or not 0 <= index < count:
        raise ValueError("Shard must have 0 <= index < count")
    candidates = sorted((row for row in rows if split == "all" or row["split"] == split), key=lambda row: row["instance_id"])
    if limit is not None:
        if limit <= 0:
            raise ValueError("Limit must be positive")
        candidates = candidates[:limit]
    return [row for position, row in enumerate(candidates) if position % count == index]


def validate_config(config: dict) -> None:
    if config["model"]["id"] != "Qwen/Qwen3-VL-2B-Instruct":
        raise ValueError("Only the frozen original Qwen/Qwen3-VL-2B-Instruct is allowed")
    if not re.fullmatch(r"[0-9a-f]{40}", config["model"].get("revision", "")):
        raise ValueError("Model revision must be a pinned 40-character commit")
    budget = config["budget"]
    if not isinstance(budget["limit"], int) or budget["limit"] <= 0:
        raise ValueError("budget.limit must be a positive integer")
    if budget.get("instance_limit") is not None and (not isinstance(budget['instance_limit'], int) or budget['instance_limit'] <= 0):
        raise ValueError("budget.instance_limit must be a positive integer or null")


def run_shard(*, config: dict, manifest: str | Path, run_dir: str | Path, shard: tuple[int, int],
              split: str = "dev", limit: int | None = None, resume: bool = False,
              backend_factory: Callable | None = None, policy: Callable | None = None) -> Path:
    validate_config(config)
    manifest, run_dir = Path(manifest).resolve(), Path(run_dir)
    rows = read_jsonl(manifest)
    validate_manifest(rows)
    selected = select_rows(rows, split, shard, limit)
    run_dir.mkdir(parents=True, exist_ok=True)
    stem = shard_stem(*shard)
    lock = (run_dir / f"{stem}.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError("This shard is already running")
    meta_path = run_dir / f"{stem}.meta.json"
    predictions_path = run_dir / f"{stem}.predictions.jsonl"
    events_path = run_dir / f"{stem}.events.jsonl"
    data_provenance = manifest.parent / "provenance.json"
    metadata = {"schema_version": SCHEMA_VERSION, "config": config, "config_sha256": object_hash(config),
                "manifest_sha256": file_hash(manifest), "code_sha256": code_hash(),
                "data_provenance_sha256": file_hash(data_provenance) if data_provenance.exists() else None,
                "shard_index": shard[0], "shard_count": shard[1], "split": split, "limit": limit,
                "selected_ids": [row['instance_id'] for row in selected], "manifest_instances": len(rows)}
    try:
        if meta_path.exists():
            if not resume:
                raise ValueError("Shard exists; use --resume after verifying its config")
            if json.loads(meta_path.read_text()) != metadata:
                raise ValueError("Resume rejected: config, data, code, prompts, split, or shard selection changed")
            repair_truncated_tail(events_path)
            repair_truncated_tail(predictions_path)
        else:
            if events_path.exists() or predictions_path.exists():
                raise ValueError("Orphan shard logs exist without provenance metadata")
            append_durable(meta_path, metadata)
        predictions = read_jsonl(predictions_path) if predictions_path.exists() else []
        completed_ids = [row['instance_id'] for row in predictions]
        selected_ids = set(metadata["selected_ids"])
        if len(set(completed_ids)) != len(completed_ids) or set(completed_ids) - selected_ids:
            raise ValueError("Predictions contain duplicate or out-of-shard instances")
        ledger = DurableLedger(events_path, instance_limit=config['budget'].get('instance_limit'),
                               total_limit=config['budget']['limit'] * len(selected))
        if any(event.get('instance_id') not in selected_ids for event in ledger.events):
            raise ValueError("Ledger contains an out-of-shard instance")
        for result in predictions:
            if result['usage'] != ledger_summary(ledger.events, result['instance_id']):
                raise ValueError("Committed prediction accounting disagrees with the durable ledger")
        if len(completed_ids) == len(selected):
            return predictions_path
        if backend_factory is None:
            from .model import QwenBackend
            backend_factory = QwenBackend
        if policy is None:
            from .policies import run_policy
            policy = run_policy
        random.seed(config.get('experiment', {}).get('seed', 42))
        backend = backend_factory(config['model'], on_event=ledger.on_event)
        run_started = time.monotonic()
        error_count = sum(result.get('status') != 'ok' for result in predictions)
        for row in selected:
            if row['instance_id'] in completed_ids:
                continue
            ledger.instance_id = row['instance_id']
            ledger.attempt = uuid.uuid4().hex
            start = time.monotonic()
            result = {"instance_id": row['instance_id'], "answer": "", "status": "error",
                      "error": None, "metadata": {}}
            try:
                from PIL import Image
                image_path = manifest.parent / row['image_path']
                if row.get('image_sha256') and file_hash(image_path) != row['image_sha256']:
                    raise ValueError("Image hash changed after dataset preparation")
                with Image.open(image_path) as source_image:
                    image = source_image.convert('RGB')
                    image.load()
                # Evaluation labels and base/permutation metadata never enter policy arguments.
                output = policy(image, row['question'], list(row['choices']), backend, config)
                answer = output.answer
                result.update(answer=answer if answer in {'A', 'B', 'C', 'D'} else '',
                              status='ok' if answer in {'A', 'B', 'C', 'D'} else 'parse_failure',
                              metadata=output.metadata, policy_calls=output.calls)
                if ledger_summary(ledger.events, row['instance_id'])['calls'] == 0:
                    raise RuntimeError("An instance completed without any visual model call")
            except BudgetExceeded:
                raise
            except Exception as exc:
                result.update(answer='', status='error', error=f"{type(exc).__name__}: {exc}")
            result['usage'] = ledger_summary(ledger.events, row['instance_id'])
            result['attempt'] = ledger.attempt
            result['wall_seconds_last_attempt'] = time.monotonic() - start
            append_durable(predictions_path, result)
            completed_ids.append(row['instance_id'])
            error_count += result['status'] != 'ok'
            if len(completed_ids) == 1 or len(completed_ids) % 10 == 0 or len(completed_ids) == len(selected):
                print(canonical_json({'event': 'progress', 'shard': f'{shard[0]}/{shard[1]}',
                                      'completed': len(completed_ids), 'selected': len(selected),
                                      'errors': error_count, 'visual_tokens': ledger.total,
                                      'elapsed_seconds_this_process': round(time.monotonic() - run_started, 3)}), flush=True)
        return predictions_path
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--shard', default='0/1')
    parser.add_argument('--split', choices=['dev', 'holdout', 'all'], default='dev')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    import yaml
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    try:
        shard = tuple(int(part) for part in args.shard.split('/'))
        if len(shard) != 2:
            raise ValueError()
    except ValueError:
        parser.error('--shard must be INDEX/COUNT, for example 0/2')
    print(run_shard(config=config, manifest=args.manifest, run_dir=args.run_dir, shard=shard,
                    split=args.split, limit=args.limit, resume=args.resume))


if __name__ == '__main__':
    main()
