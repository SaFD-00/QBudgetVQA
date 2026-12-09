import base64
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.data import LETTERS, decode_image, prepare_rows, validate_manifest


def source_row(index=0, color='red'):
    buffer = io.BytesIO()
    Image.new('RGB', (40, 32), color).save(buffer, format='PNG')
    return {'index': index, 'question': f'Question {index}?', 'answer': 'B', 'category': 'single',
            'A': 'one', 'B': 'two', 'C': 'three', 'D': 'four',
            'image': json.dumps(base64.b64encode(buffer.getvalue()).decode())}


class DataTests(unittest.TestCase):
    def test_original_bytes_and_source_resolution_preserved(self):
        source = source_row()
        with tempfile.TemporaryDirectory() as directory:
            rows = prepare_rows([source], directory, revision='a' * 40, expected_base_count=1)
            self.assertEqual(len(rows), 4)
            self.assertEqual((rows[0]['width'], rows[0]['height']), (40, 32))
            self.assertEqual((Path(directory) / rows[0]['image_path']).read_bytes(), decode_image(source['image']))
            for row in rows:
                self.assertEqual(row['choices'][LETTERS.index(row['answer'])], 'two')
            self.assertEqual({r['answer'] for r in rows}, set(LETTERS))

    def test_expanded_arbitrary_distractors_are_preserved_not_expanded_again(self):
        base = source_row()
        choices = [['two', 'one', 'three', 'four'], ['four', 'two', 'one', 'three'],
                   ['four', 'three', 'two', 'one'], ['one', 'three', 'four', 'two']]
        originals = []
        for index, values in enumerate(choices):
            row = dict(base, index=index, answer=LETTERS[index], cycle_category=str(index))
            row.update(dict(zip(LETTERS, values)))
            originals.append(row)
        with tempfile.TemporaryDirectory() as directory:
            prepared = prepare_rows(originals, directory, revision='a' * 40, expected_base_count=1)
            self.assertEqual(len(prepared), 4)
            self.assertEqual({tuple(row['choices']) for row in prepared}, {tuple(values) for values in choices})
            self.assertEqual(len(list((Path(directory) / 'images').iterdir())), 1)

    def test_image_group_split_is_deterministic_and_never_leaks(self):
        source = [source_row(0, 'red'), source_row(1, 'red'), source_row(2, 'blue'), source_row(3, 'green')]
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            rows = prepare_rows(source, first, revision='a' * 40, expected_base_count=4)
            other = prepare_rows(reversed(source), second, revision='a' * 40, expected_base_count=4)
            self.assertEqual({r['instance_id']: r['split'] for r in rows}, {r['instance_id']: r['split'] for r in other})
            groups = {}
            for row in rows:
                groups.setdefault(row['image_id'], set()).add(row['split'])
            self.assertTrue(all(len(splits) == 1 for splits in groups.values()))

    def test_malformed_answer_mapping_and_duplicate_orders_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = prepare_rows([source_row()], directory, revision='a' * 40, expected_base_count=1)
            broken = copy.deepcopy(rows)
            broken[0]['choices'][0], broken[0]['choices'][1] = broken[0]['choices'][1], broken[0]['choices'][0]
            # Alter the known correct choice rather than relying on its shuffled row position.
            broken[0]['choices'][LETTERS.index(broken[0]['answer'])] = 'incorrect'
            with self.assertRaises(ValueError):
                validate_manifest(broken)
            with self.assertRaises(ValueError):
                validate_manifest(rows + [rows[0]])

    def test_ambiguous_1600_rows_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'source rows'):
                prepare_rows([source_row()] * 8, directory, revision='a' * 40, expected_base_count=1)


if __name__ == '__main__':
    unittest.main()
