"""Strict exact-match evaluation; partial runs are explicitly development results."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from .data import canonical_json, file_hash, read_jsonl, validate_manifest


def distribution(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "min": None, "p50": None, "p90": None, "p95": None, "p99": None, "max": None}
    ordered = sorted(values)
    def quantile(q: float) -> float:
        position = (len(ordered) - 1) * q
        low, high = math.floor(position), math.ceil(position)
        return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
    return {"mean": sum(values) / len(values), "min": ordered[0], "p50": quantile(.5),
            "p90": quantile(.9), "p95": quantile(.95), "p99": quantile(.99), "max": ordered[-1]}


def evaluate(manifest_rows: list[dict], predictions: list[dict], *, allow_partial: bool = False) -> dict:
    validate_manifest(manifest_rows)
    labels = {row['instance_id']: row for row in manifest_rows}
    ids = [row['instance_id'] for row in predictions]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate predictions are never allowed")
    extra = set(ids) - set(labels)
    missing = set(labels) - set(ids)
    if extra:
        raise ValueError(f"Predictions contain {len(extra)} unknown instances")
    complete = len(labels) == 800 and not missing and len(predictions) == 800
    if not complete and not allow_partial:
        raise ValueError(f"Final evaluation requires exactly 800 matching predictions; manifest={len(labels)}, predictions={len(predictions)}, missing={len(missing)}. Use --allow-partial only for development.")
    if not predictions:
        raise ValueError("No predictions to evaluate")
    correct = {row['instance_id']: (row.get('status') == 'ok' and row.get('answer') == labels[row['instance_id']]['answer'])
               for row in predictions}
    by_category = {}
    for category in ['single', 'cross']:
        subset = [row for row in predictions if labels[row['instance_id']]['category'] == category]
        successes = sum(correct[row['instance_id']] for row in subset)
        by_category[category] = {"correct": successes, "count": len(subset),
                                 "accuracy": successes / len(subset) if subset else None}
    fields = ['visual_tokens', 'calls', 'generated_tokens', 'input_tokens', 'input_text_tokens', 'latency_seconds']
    values = {}
    for field in fields:
        measurements = []
        for row in predictions:
            if field not in row.get('usage', {}):
                raise ValueError(f"Missing {field} accounting for {row['instance_id']}")
            value = row['usage'][field]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {field} accounting")
            measurements.append(value)
        values[field] = distribution(measurements)
        values[field]['total'] = sum(measurements)
    successes = sum(correct.values())
    accuracy = successes / len(predictions)
    unresolved = sum(row['usage'].get('unresolved_calls', 0) for row in predictions)
    failed = sum(row['usage'].get('failed_calls', 0) for row in predictions)
    valid_outputs = all(row.get('status') == 'ok' and row.get('answer') in {'A', 'B', 'C', 'D'} for row in predictions)
    valid_final = complete and valid_outputs and unresolved == 0
    report = {"scope": "final_800" if complete else "development_partial", "complete": complete,
              "valid_final": valid_final, "count": len(predictions), "denominator": len(predictions), "manifest_count": len(labels),
              "missing_count": len(missing), "correct": successes, "accuracy": accuracy,
              "by_category": by_category, "cost": values,
              "statuses": dict(Counter(row.get('status', 'unknown') for row in predictions)),
              "errors": sum(row.get('status') == 'error' for row in predictions),
              "parse_failures": sum(row.get('status') == 'parse_failure' or (row.get('status') == 'ok' and row.get('answer') not in {'A', 'B', 'C', 'D'}) for row in predictions),
              "failed_calls": failed, "unresolved_calls": unresolved,
              "text_and_latency_accounting_complete": unresolved == 0,
              "split_counts": dict(Counter(labels[row['instance_id']]['split'] for row in predictions)),
              "targets": None}
    wall_times = [row['wall_seconds_last_attempt'] for row in predictions if 'wall_seconds_last_attempt' in row]
    report['wall_seconds_last_attempt'] = {**distribution(wall_times), 'measured_count': len(wall_times),
                                           'includes_prior_interrupted_attempts': False}
    if complete:
        mean_tokens = values['visual_tokens']['mean']
        report['targets'] = {"budget_4096_accuracy_71": valid_final and mean_tokens <= 4096 and accuracy >= .71,
                             "budget_2048_accuracy_68": valid_final and mean_tokens <= 2048 and accuracy >= .68}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--predictions', required=True, type=Path)
    parser.add_argument('--metadata', type=Path, help='Merged provenance metadata; automatically located beside merged predictions')
    parser.add_argument('--allow-partial', action='store_true', help='Label incomplete evaluation as development; never check assignment targets')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = evaluate(read_jsonl(args.manifest), read_jsonl(args.predictions), allow_partial=args.allow_partial)
    metadata_path = args.metadata or args.predictions.with_suffix('.meta.json')
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata['manifest_sha256'] != file_hash(args.manifest):
            raise ValueError('Evaluation manifest differs from run provenance')
        if metadata.get('predictions_sha256') and metadata['predictions_sha256'] != file_hash(args.predictions):
            raise ValueError('Predictions changed after merge')
        report['provenance'] = metadata
        pending = metadata.get('uncompleted_attempts', [])
        report['uncompleted_attempts'] = pending
        pending_visual = sum(item['usage']['visual_tokens'] for item in pending)
        report['all_recorded_visual_tokens_including_uncompleted'] = report['cost']['visual_tokens']['total'] + pending_visual
        if pending:
            report.update(valid_final=False, complete=False, scope='development_partial', targets=None)
    else:
        if report['complete'] and not args.allow_partial:
            raise ValueError('Final evaluation requires merged provenance metadata; merge the declared shards first')
        report['provenance'] = {"manifest_sha256": file_hash(args.manifest), "predictions_sha256": file_hash(args.predictions),
                                "run_provenance_verified": False}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(canonical_json(report) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
