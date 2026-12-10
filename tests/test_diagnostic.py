import unittest

from diagnostic import QUESTIONS, diagnostic_score
from learning import load_data, make_plan


class DiagnosticTests(unittest.TestCase):
    def test_question_bank_references_current_topics(self):
        topics, _ = load_data()
        self.assertLessEqual(set(QUESTIONS), {topic["id"] for topic in topics})
        for questions in QUESTIONS.values():
            for _, options, correct in questions:
                self.assertIn(correct, range(len(options)))

    def test_partial_submission_does_not_produce_score(self):
        self.assertIsNone(diagnostic_score("python", [0, None]))

    def test_scored_topic_changes_plan_gap(self):
        score = diagnostic_score("sql", [2, 1])
        self.assertEqual(score, 50)
        topics, _ = load_data()
        plan = make_plan(topics, ["sql"], {"sql": score}, 6, 2)
        self.assertEqual(plan["topics"][0]["gap"], 0.375)
