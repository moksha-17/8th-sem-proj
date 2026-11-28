import unittest
from learning import load_data, make_plan, daily_schedule


class DeadlineTests(unittest.TestCase):
    def setUp(self):
        self.topics, _ = load_data()

    def test_earliest_goal_propagates_to_prerequisite(self):
        p = make_plan(self.topics, ["ml", "pandas"], {}, 30, 14,
                      goal_deadlines={"ml": 10, "pandas": 2})
        rows = {t["id"]: t for t in p["topics"]}
        self.assertEqual(rows["python"]["deadline_day"], 2)
        self.assertEqual(rows["statistics"]["deadline_day"], 10)
        self.assertEqual(rows["ml"]["deadline_day"], 10)

    def test_earlier_independent_goal_first(self):
        p = make_plan(self.topics, ["python", "sql"], {}, 1, 14,
                      goal_deadlines={"sql": 2})
        self.assertEqual(p["topics"][0]["id"], "sql")

    def test_late_sessions_are_flagged(self):
        p = make_plan(self.topics, ["sql"], {}, 6, 6,
                      goal_deadlines={"sql": 1})
        sessions = daily_schedule(p, 6)
        self.assertEqual(sum(s["Minutes"] for s in sessions), 360)
        self.assertTrue(any(s["Late"] for s in sessions))
        self.assertFalse(sessions[0]["Late"])

    def test_invalid_deadlines(self):
        for invalid in (0, 15, 1.5, True):
            with self.assertRaises(ValueError):
                make_plan(self.topics, ["sql"], {}, 1, 14,
                          goal_deadlines={"sql": invalid})
        with self.assertRaises(ValueError):
            make_plan(self.topics, ["sql"], {}, 1, 14,
                      goal_deadlines={"python": 2})
