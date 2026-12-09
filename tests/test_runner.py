import copy
import io
import base64
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.contracts import PolicyResult
from src.data import prepare_rows, read_jsonl, write_jsonl
from src.merge_results import merge
from src.run import BudgetExceeded, DurableLedger, append_durable, ledger_summary, run_shard, shard_stem


CONFIG = {'model': {'id': 'Qwen/Qwen3-VL-2B-Instruct', 'revision': 'a' * 40},
          'budget': {'limit': 64, 'instance_limit': 64}, 'policy': {'name': 'global'},
          'experiment': {'seed': 42}}


def prepare_fixture(directory):
    directory = Path(directory)
    buffer = io.BytesIO()
    Image.new('RGB', (32, 32), 'white').save(buffer, format='PNG')
    source = {'index': 0, 'question': 'Which?', 'answer': 'A', 'category': 'single',
              'A': 'one', 'B': 'two', 'C': 'three', 'D': 'four', 'image': base64.b64encode(buffer.getvalue()).decode()}
    rows = prepare_rows([source], directory / 'data', revision='a' * 40, expected_base_count=1)
    manifest = directory / 'data' / 'manifest.jsonl'
    write_jsonl(manifest, rows)
    return manifest, rows


class FakeBackend:
    counter = 0
    def __init__(self, model, on_event):
        self.callback = on_event
    def call(self, *, fail=False):
        FakeBackend.counter += 1
        call_id = f'fake-{FakeBackend.counter}'
        event = {'event': 'call_started', 'call_id': call_id, 'visual_tokens': 16,
                 'input_tokens': 22, 'input_text_tokens': 6}
        self.callback(event)
        self.callback({**event, 'event': 'call_failed' if fail else 'call_completed',
                       'generated_tokens': 2, 'latency_seconds': .1})
        if fail:
            raise RuntimeError('fake generation failure')


def fake_policy(image, question, choices, backend, config):
    assert isinstance(image, Image.Image)
    assert question == 'Which?' and len(choices) == 4
    assert config is CONFIG
    backend.call()
    return PolicyResult('A')


class RunnerTests(unittest.TestCase):
    def test_policy_boundary_and_nonoverlapping_shards_and_merge(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, rows = prepare_fixture(directory)
            run_dir = Path(directory) / 'run'
            for index in range(2):
                run_shard(config=CONFIG, manifest=manifest, run_dir=run_dir, shard=(index, 2),
                          backend_factory=FakeBackend, policy=fake_policy)
            path, metadata = merge(run_dir, shards=2)
            self.assertEqual(len(read_jsonl(path)), 4)
            self.assertEqual(metadata['prediction_count'], 4)
            for prediction in read_jsonl(path):
                self.assertEqual(prediction['usage']['visual_tokens'], 16)
            # Exact resume is idempotent and does not load or execute the backend.
            def forbidden(*args, **kwargs):
                raise AssertionError('Backend should not be loaded')
            run_shard(config=CONFIG, manifest=manifest, run_dir=run_dir, shard=(0, 2), resume=True,
                      backend_factory=forbidden, policy=fake_policy)

    def test_resume_preserves_interrupted_attempt_cost(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, rows = prepare_fixture(directory)
            run_dir = Path(directory) / 'run'
            def interrupted(image, question, choices, backend, config):
                FakeBackend.counter += 1
                backend.callback({'event': 'call_started', 'call_id': f'interrupted-{FakeBackend.counter}', 'visual_tokens': 16})
                raise KeyboardInterrupt('simulated crash')
            with self.assertRaises(KeyboardInterrupt):
                run_shard(config=CONFIG, manifest=manifest, run_dir=run_dir, shard=(0, 1),
                          backend_factory=FakeBackend, policy=interrupted)
            output = run_shard(config=CONFIG, manifest=manifest, run_dir=run_dir, shard=(0, 1), resume=True,
                               backend_factory=FakeBackend, policy=fake_policy)
            first = read_jsonl(output)[0]
            self.assertEqual(first['usage']['visual_tokens'], 32)
            self.assertEqual(first['usage']['unresolved_calls'], 1)
            self.assertEqual(first['usage']['calls'], 2)

    def test_failed_start_charged_and_overflow_stops_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'events.jsonl'
            ledger = DurableLedger(path, instance_limit=20, total_limit=100)
            ledger.instance_id, ledger.attempt = 'instance', 'attempt1'
            ledger.on_event({'event': 'call_started', 'call_id': '1', 'visual_tokens': 16})
            ledger.on_event({'event': 'call_failed', 'call_id': '1', 'visual_tokens': 16})
            resumed = DurableLedger(path, instance_limit=20, total_limit=100)
            resumed.instance_id, resumed.attempt = 'instance', 'attempt2'
            with self.assertRaises(BudgetExceeded):
                resumed.on_event({'event': 'call_started', 'call_id': '2', 'visual_tokens': 16})
            usage = ledger_summary(read_jsonl(path))
            self.assertEqual(usage['visual_tokens'], 16)
            self.assertEqual(usage['failed_calls'], 1)

    def test_resume_changed_config_rejected_and_missing_merge_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, rows = prepare_fixture(directory)
            run_dir = Path(directory) / 'run'
            run_shard(config=CONFIG, manifest=manifest, run_dir=run_dir, shard=(0, 2),
                      backend_factory=FakeBackend, policy=fake_policy)
            changed = copy.deepcopy(CONFIG)
            changed['budget']['limit'] = 128
            with self.assertRaisesRegex(ValueError, 'Resume rejected'):
                run_shard(config=changed, manifest=manifest, run_dir=run_dir, shard=(0, 2), resume=True,
                          backend_factory=FakeBackend, policy=fake_policy)
            with self.assertRaisesRegex(ValueError, 'Missing declared shard'):
                merge(run_dir, shards=2)

    def test_merge_rejects_incompatible_provenance_and_duplicate_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, rows = prepare_fixture(directory)
            run_dir = Path(directory) / 'run'
            for index in range(2):
                run_shard(config=CONFIG, manifest=manifest, run_dir=run_dir, shard=(index, 2),
                          backend_factory=FakeBackend, policy=fake_policy)
            metadata_path = run_dir / (shard_stem(1, 2) + '.meta.json')
            original = metadata_path.read_text()
            metadata = json.loads(original)
            metadata['code_sha256'] = 'different-code'
            metadata_path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                merge(run_dir, shards=2)
            metadata_path.write_text(original)
            predictions = run_dir / (shard_stem(1, 2) + '.predictions.jsonl')
            append_durable(predictions, read_jsonl(predictions)[0])
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                merge(run_dir, shards=2)

    def test_partial_merge_discloses_cost_of_uncompleted_instances(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, rows = prepare_fixture(directory)
            run_dir = Path(directory) / 'run'
            calls = 0
            def interrupted(image, question, choices, backend, config):
                nonlocal calls
                calls += 1
                if calls == 1:
                    backend.call()
                    return PolicyResult('A')
                backend.callback({'event': 'call_started', 'call_id': 'unfinished', 'visual_tokens': 16})
                raise KeyboardInterrupt()
            with self.assertRaises(KeyboardInterrupt):
                run_shard(config=CONFIG, manifest=manifest, run_dir=run_dir, shard=(0, 1),
                          backend_factory=FakeBackend, policy=interrupted)
            path, metadata = merge(run_dir, shards=1, allow_partial=True)
            self.assertEqual(metadata['prediction_count'], 1)
            self.assertEqual(len(metadata['uncompleted_attempts']), 1)
            self.assertEqual(metadata['uncompleted_attempts'][0]['usage']['visual_tokens'], 16)

    def test_failure_prediction_is_wrong_with_all_calls_counted(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, rows = prepare_fixture(directory)
            def failing(image, question, choices, backend, config):
                backend.call(fail=True)
            path = run_shard(config=CONFIG, manifest=manifest, run_dir=Path(directory) / 'run', shard=(0, 1),
                             backend_factory=FakeBackend, policy=failing)
            results = read_jsonl(path)
            self.assertTrue(all(row['status'] == 'error' and row['answer'] == '' for row in results))
            self.assertEqual(sum(row['usage']['visual_tokens'] for row in results), 64)


if __name__ == '__main__':
    unittest.main()
