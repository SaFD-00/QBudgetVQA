import unittest

from src.output_parser import answer_from_logits, parse_answer, parse_answer_text, parse_scout_output


class OutputParserTests(unittest.TestCase):
    def test_strict_answer_forms(self):
        self.assertEqual(parse_answer_text("B"), "B")
        self.assertEqual(parse_answer_text("Answer: C"), "C")
        self.assertEqual(parse_answer_text("The answer is D."), "D")
        self.assertIsNone(parse_answer_text("b"))
        self.assertIsNone(parse_answer_text("Answer: c"))
        self.assertIsNone(parse_answer_text("I see option A and the blue car."))
        self.assertIsNone(parse_answer_text("The answer is B because it looks right."))

    def test_logits_are_final_fallback_after_strict_text_parsing(self):
        logits = {"A": 0.0, "B": 1.0, "C": 3.0, "D": 2.0}
        self.assertEqual(parse_answer("There may be A or B", logits), "C")
        self.assertEqual(answer_from_logits({"A": 0, "B": 0, "C": 0, "D": 0}), "A")
        self.assertIsNone(answer_from_logits({"A": 1, "B": 0, "C": 0}))

    def test_scout_requires_exact_fields_and_rejects_trailing_text(self):
        valid = 'A\n{"task":"text","evidence":"insufficient","boxes":[[1,2,3,4]]}'
        self.assertEqual(parse_scout_output(valid).task, "text")
        self.assertIsNone(parse_scout_output(valid + "\nextra"))
        self.assertIsNone(parse_scout_output('A\n{"task":"text","evidence":"insufficient","boxes":[],"answer":"A"}'))

    def test_scout_normalizes_json_whitespace_fence_and_flat_single_box(self):
        text = 'A\n```json\n{\n "task":"text", "evidence":"unknown", "boxes":[1,2,3,4]\n}\n```'
        self.assertEqual(parse_scout_output(text).boxes, ((1.0, 2.0, 3.0, 4.0),))
        self.assertIsNone(parse_scout_output(text + '\nExplanation'))

    def test_only_complete_coordinate_quadruples_allow_bracket_normalization(self):
        malformed = 'A\n{"task":"text","evidence":"unknown","boxes":[[[480,410,515,465]]}'
        parsed = parse_scout_output(malformed)
        self.assertEqual(parsed.boxes, ((480.0, 410.0, 515.0, 465.0),))
        self.assertTrue(parsed.format_normalized)
        self.assertIsNone(parse_scout_output(malformed.replace('515,465', '515')))
        self.assertIsNone(parse_scout_output(malformed.replace(']]}', ']],"extra":1}')))

    def test_scout_rejects_duplicate_fields_extra_boxes_and_non_json(self):
        self.assertIsNone(parse_scout_output('A\n{"task":"text","task":"other","evidence":"unknown","boxes":[]}'))
        self.assertIsNone(parse_scout_output('A\n{"task":"text","evidence":"unknown","boxes":[[1,2,3,4],[2,3,4,5],[3,4,5,6]]}'))
        self.assertIsNone(parse_scout_output("A\nnot json"))
        self.assertIsNone(parse_scout_output('A\n{"task":"text","evidence":"unknown","boxes":[[1,2,3,NaN]]}'))


if __name__ == "__main__":
    unittest.main()
