import unittest

from evaluate_ranking import evaluate


class RankingEvaluationTests(unittest.TestCase):
    def test_zero_scores_are_misses_and_second_place_receives_partial_credit(self):
        topics = [{"id": "sql"}, {"id": "python"}]
        cases = [
            {"query": "ranked", "relevant": ["sql"]},
            {"query": "unmatched", "relevant": ["python"]},
        ]
        scores = {"ranked": {"sql": 0.5, "python": 0.8}, "unmatched": {"python": 0}}
        result = evaluate(topics, cases, scores.__getitem__)
        self.assertEqual(result["hit_at_1"], 0)
        self.assertEqual(result["hit_at_3"], 0.5)
        self.assertEqual(result["mrr"], 0.25)
        self.assertEqual(result["missed_at_3"], ["unmatched"])
