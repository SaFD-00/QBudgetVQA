"""Merge exactly the declared shards after checking provenance and durable costs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import canonical_json, file_hash, object_hash, read_jsonl, write_jsonl
from .run import ledger_summary, shard_stem

COMPATIBILITY_FIELDS = ('schema_version', 'config_sha256', 'manifest_sha256', 'code_sha256',
                        'data_provenance_sha256', 'shard_count', 'split', 'limit', 'manifest_instances')


def merge(run_dir: str | Path, *, shards: int, output: str | Path | None = None,
          allow_partial: bool = False) -> tuple[Path, dict]:
    run_dir = Path(run_dir)
    output = Path(output) if output else run_dir / 'merged.jsonl'
    if shards <= 0:
        raise ValueError('Shard count must be positive')
    combined, reference, selected_ids, prediction_ids = [], None, set(), set()
    shard_sources = []
    uncompleted_usage = []
    config = None
    for index in range(shards):
        stem = shard_stem(index, shards)
        meta_path, predictions_path, events_path = [run_dir / f'{stem}.{suffix}' for suffix in ['meta.json', 'predictions.jsonl', 'events.jsonl']]
        if not meta_path.exists():
            raise ValueError(f'Missing declared shard metadata: {meta_path}')
        metadata = json.loads(meta_path.read_text())
        if object_hash(metadata['config']) != metadata['config_sha256']:
            raise ValueError('Shard configuration content does not match its recorded hash')
        config = metadata['config']
        if metadata['shard_index'] != index or metadata['shard_count'] != shards:
            raise ValueError('Shard identity differs from its file name')
        compatibility = {key: metadata[key] for key in COMPATIBILITY_FIELDS}
        if reference is None:
            reference = compatibility
        elif compatibility != reference:
            raise ValueError('Shards have incompatible config, manifest, code, prompts, or data provenance')
        declared = metadata['selected_ids']
        if len(declared) != len(set(declared)) or selected_ids.intersection(declared):
            raise ValueError('Declared shard instance selections overlap or contain duplicates')
        selected_ids.update(declared)
        results = read_jsonl(predictions_path) if predictions_path.exists() else []
        events = read_jsonl(events_path) if events_path.exists() else []
        ledger_summary(events)  # Also rejects duplicate/malformed starts and endings.
        if any(event.get('instance_id') not in set(declared) for event in events):
            raise ValueError('Ledger contains instances outside declared shard selection')
        for result in results:
            identifier = result['instance_id']
            if identifier in prediction_ids or identifier not in declared:
                raise ValueError('Predictions overlap, duplicate an instance, or contain out-of-shard instances')
            if result['usage'] != ledger_summary(events, identifier):
                raise ValueError(f'Prediction usage disagrees with durable attempts: {identifier}')
            prediction_ids.add(identifier)
            combined.append(result)
        if not allow_partial and set(declared) != {row['instance_id'] for row in results}:
            raise ValueError(f'Shard {index} has missing predictions; use --allow-partial for development only')
        for identifier in set(declared) - {row['instance_id'] for row in results}:
            usage = ledger_summary(events, identifier)
            if usage['calls']:
                uncompleted_usage.append({'instance_id': identifier, 'usage': usage})
        shard_sources.append({"index": index, "metadata_sha256": file_hash(meta_path),
                              "predictions_sha256": file_hash(predictions_path) if predictions_path.exists() else None,
                              "events_sha256": file_hash(events_path) if events_path.exists() else None})
    assert reference is not None
    if not combined:
        raise ValueError('No predictions to merge')
    final_scope = reference['split'] == 'all' and reference['limit'] is None
    if final_scope and (len(selected_ids) != 800 or len(prediction_ids) != 800) and not allow_partial:
        raise ValueError('Final merge requires exactly 800 declared and completed instances')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output, sorted(combined, key=lambda row: row['instance_id']))
    merged_meta = {**reference, "selected_count": len(selected_ids), "prediction_count": len(prediction_ids),
                   "config": config, "uncompleted_attempts": uncompleted_usage,
                   "missing_count": len(selected_ids - prediction_ids), "partial": len(selected_ids) != len(prediction_ids),
                   "shard_sources": shard_sources, "predictions_sha256": file_hash(output)}
    output.with_suffix('.meta.json').write_text(canonical_json(merged_meta) + '\n', encoding='utf-8')
    return output, merged_meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--shards', required=True, type=int)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    output, _ = merge(args.run_dir, shards=args.shards, output=args.output, allow_partial=args.allow_partial)
    print(output)


if __name__ == '__main__':
    main()
