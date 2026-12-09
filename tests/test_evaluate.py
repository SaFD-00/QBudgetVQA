import copy
import unittest

from src.evaluate import evaluate


def fixture():
    rows, predictions = [], []
    for base in range(200):
        choices = [f'base-{base}-choice-{j}' for j in range(4)]
        for shift in range(4):
            identifier = f'{base}:{shift}'
            answer = 'ABCD'[(-shift) % 4]
            rows.append({'instance_id': identifier, 'base_id': str(base), 'image_id': str(base // 2),
                         'image_path': 'unused.jpg', 'question': f'Q{base}',
                         'choices': choices[shift:] + choices[:shift], 'answer': answer,
                         'category': 'single' if base < 100 else 'cross', 'split': 'dev' if base < 40 else 'holdout'})
            predictions.append({'instance_id': identifier, 'answer': answer, 'status': 'ok',
                                'usage': {'visual_tokens': 2048, 'calls': 2, 'generated_tokens': 30,
                                          'input_tokens': 2100, 'input_text_tokens': 52, 'latency_seconds': 1,
                                          'failed_calls': 0, 'unresolved_calls': 0}})
    return rows, predictions


class EvaluationTests(unittest.TestCase):
    def test_final_denominator_800_and_exact_thresholds(self):
        rows, predictions = fixture()
        for prediction in predictions[568:]:
            prediction['answer'] = 'ABCD'[('ABCD'.index(prediction['answer']) + 1) % 4]
        metrics = evaluate(rows, predictions)
        self.assertEqual(metrics['denominator'], 800)
        self.assertEqual(metrics['accuracy'], .71)
        self.assertEqual(metrics['parse_failures'], 0)
        self.assertEqual(metrics['cost']['visual_tokens']['mean'], 2048)
        self.assertTrue(all(metrics['targets'].values()))
        self.assertEqual(metrics['by_category']['single']['count'], 400)
        self.assertEqual(metrics['by_category']['cross']['count'], 400)

    def test_missing_and_duplicate_never_silently_disappear(self):
        rows, predictions = fixture()
        with self.assertRaisesRegex(ValueError, '800'):
            evaluate(rows, predictions[:-1])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            evaluate(rows, predictions + [predictions[0]], allow_partial=True)
        metrics = evaluate(rows, predictions[:160], allow_partial=True)
        self.assertEqual(metrics['scope'], 'development_partial')
        self.assertEqual(metrics['denominator'], 160)
        self.assertIsNone(metrics['targets'])

    def test_errors_and_failed_attempt_cost_affect_final_metrics(self):
        rows, predictions = fixture()
        predictions[0]['status'] = 'error'
        predictions[0]['usage']['visual_tokens'] = 4096
        predictions[0]['usage']['failed_calls'] = 1
        predictions[0]['usage']['unresolved_calls'] = 1
        metrics = evaluate(rows, predictions)
        self.assertEqual(metrics['correct'], 799)
        self.assertEqual(metrics['errors'], 1)
        self.assertEqual(metrics['failed_calls'], 1)
        self.assertFalse(metrics['text_and_latency_accounting_complete'])
        self.assertFalse(metrics['targets']['budget_2048_accuracy_68'])
        self.assertEqual(metrics['cost']['visual_tokens']['total'], 2048 * 801)

    def test_budget_failure_and_invalid_accounting(self):
        rows, predictions = fixture()
        for prediction in predictions:
            prediction['usage']['visual_tokens'] = 4097
        self.assertFalse(evaluate(rows, predictions)['targets']['budget_4096_accuracy_71'])
        predictions[0]['usage']['visual_tokens'] = -1
        with self.assertRaisesRegex(ValueError, 'Invalid visual_tokens'):
            evaluate(rows, predictions)


if __name__ == '__main__':
    unittest.main()
