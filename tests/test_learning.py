import unittest
from learning import daily_schedule, load_data, make_plan, validate_topics, relevance


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.topics, self.resources = load_data()

    def test_budget_and_prerequisites(self):
        plan = make_plan(self.topics, ["ml"], {}, 2, 7)
        self.assertLessEqual(plan["allocated_hours"], 2)
        ml = next(t for t in plan["topics"] if t["id"] == "ml")
        self.assertEqual(ml["status"], "prerequisite-blocked")

    def test_mastered_prerequisites(self):
        scores = dict.fromkeys(["python", "statistics", "linear-algebra", "pandas"], 90)
        plan = make_plan(self.topics, ["ml"], scores, 12, 7)
        ml = next(t for t in plan["topics"] if t["id"] == "ml")
        self.assertEqual(ml["allocated_hours"], 12)
        self.assertEqual(ml["status"], "planned")

    def test_unknown_is_not_mastered(self):
        plan = make_plan(self.topics, ["sql"], {}, 1, 7)
        self.assertIsNone(plan["topics"][0]["score"])
        self.assertEqual(plan["topics"][0]["status"], "partial")

    def test_zero_budget(self):
        self.assertEqual(make_plan(self.topics, ["nlp"], {}, 0, 7)["allocated_hours"], 0)

    def test_daily_schedule_preserves_order_and_allocated_time(self):
        scores = dict.fromkeys(["statistics", "linear-algebra", "pandas"], 90)
        plan = make_plan(self.topics, ["ml"], scores, 9.25, 3)
        sessions = daily_schedule(plan, 3)
        self.assertEqual(sum(s["Minutes"] for s in sessions), 555)
        self.assertEqual([s["Day"] for s in sessions], sorted(s["Day"] for s in sessions))
        self.assertEqual(
            [sum(s["Minutes"] for s in sessions if s["Day"] == day) for day in (1, 2, 3)],
            [195, 180, 180],
        )
        self.assertEqual(
            list(dict.fromkeys(s["Topic"] for s in sessions)),
            [t["title"] for t in plan["topics"] if t["allocated_hours"]],
        )

    def test_daily_schedule_empty_and_sparse(self):
        self.assertEqual(daily_schedule(make_plan(self.topics, ["sql"], {}, 0, 7), 7), [])
        sessions = daily_schedule(make_plan(self.topics, ["sql"], {}, 0.25, 7), 7)
        self.assertEqual([(s["Day"], s["Minutes"]) for s in sessions], [(1, 15)])

    def test_daily_limits_skip_unavailable_days(self):
        plan = make_plan(self.topics, ["sql"], {}, 1.75, 3)
        sessions = daily_schedule(plan, 3, [0, 2, 5])
        self.assertEqual([(s["Day"], s["Minutes"]) for s in sessions], [(2, 30), (3, 75)])
        with self.assertRaises(ValueError):
            daily_schedule(plan, 3, [0, 2, 4])

    def test_relevance(self):
        s = relevance(self.topics, "sql database")
        self.assertGreater(s["sql"], s["deep-learning"])

    def test_cycle(self):
        bad = [{"id": "a", "hours": 1, "prerequisites": ["a"]}]
        with self.assertRaises(ValueError):
            validate_topics(bad)

    def test_invalid_score(self):
        with self.assertRaises(ValueError):
            make_plan(self.topics, ["sql"], {"sql": 120}, 1, 7)

    def test_semantic_blend(self):
        s = relevance(self.topics, "sql", {"python": 1.})
        self.assertGreaterEqual(s["python"], .5)


if __name__ == "__main__":
    unittest.main()
