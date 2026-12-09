"""Diagnose saved development routes without running or selecting an inference policy."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import file_hash, read_jsonl

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = ROOT / 'data/hrbench/manifest.jsonl'
    labels = {row['instance_id']: row for row in read_jsonl(manifest) if row['split'] == 'dev'}
    result = {'scope': 'posthoc_development_160', 'manifest_sha256': file_hash(manifest),
              'inference_or_policy_selection_performed': False, 'conditions': {}}
    for suffix in ('2k', '4k'):
        adaptive_path = ROOT / f'runs/adaptive/adaptive_global_{suffix}/merged.jsonl'
        baseline_path = ROOT / f'runs/dev/baseline_global_{suffix}/merged.jsonl'
        adaptive = read_jsonl(adaptive_path)
        baseline = {row['instance_id']: row for row in read_jsonl(baseline_path)}
        if len(adaptive) != 160 or {row['instance_id'] for row in adaptive} != set(labels) or set(baseline) != set(labels):
            raise ValueError('Diagnostics need exactly the same 160 development instances')
        for row in adaptive:
            flags = (row['metadata'].get('early_stopped'), row['metadata'].get('escalated'))
            if flags not in ((True, False), (False, True)):
                raise ValueError('Each prediction must take exactly one route')
        stages = {}
        for stage in ('early_stopped', 'escalated'):
            rows = [row for row in adaptive if row['metadata'].get(stage) is True]
            correct = sum(row['answer'] == labels[row['instance_id']]['answer'] for row in rows)
            stages[stage] = {'count': len(rows), 'correct': correct,
                             'accuracy': correct / len(rows) if rows else None,
                             'mean_scout_routing_score': sum(row['metadata']['scout_probability'] for row in rows) / len(rows) if rows else None}
        if sum(value['count'] for value in stages.values()) != 160:
            raise ValueError('Route flags do not form a complete partition')
        transitions = {'both_correct': 0, 'adaptive_only_correct': 0, 'baseline_only_correct': 0, 'both_wrong': 0}
        for row in adaptive:
            key = row['instance_id']
            if row['status'] != 'ok' or baseline[key]['status'] != 'ok':
                raise ValueError('Diagnostics require valid saved predictions')
            a = row['answer'] == labels[key]['answer']
            b = baseline[key]['answer'] == labels[key]['answer']
            name = 'both_correct' if a and b else 'adaptive_only_correct' if a else 'baseline_only_correct' if b else 'both_wrong'
            transitions[name] += 1
        correct = sum(row['answer'] == labels[row['instance_id']]['answer'] for row in adaptive)
        baseline_correct = sum(row['answer'] == labels[key]['answer'] for key, row in baseline.items())
        assert correct == sum(value['correct'] for value in stages.values())
        assert correct - baseline_correct == transitions['adaptive_only_correct'] - transitions['baseline_only_correct']
        result['conditions'][suffix] = {'stages': stages, 'correct': correct,
            'baseline_correct': baseline_correct, 'paired_transitions': transitions,
            'adaptive_predictions_sha256': file_hash(adaptive_path),
            'baseline_predictions_sha256': file_hash(baseline_path)}
    result['limitations'] = [
        'Post-hoc diagnosis of the same development160 used for threshold selection; no independent validation or significance claim.',
        'The four option orderings and shared images are correlated.',
        'scout_probability is an A-D routing softmax score; it is not a calibrated correctness probability.',
        'No labels or paired baseline answers were provided to inference or used to change the frozen final selection.'
    ]
    target = ROOT / 'docs/adaptive-diagnostics.json'
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
