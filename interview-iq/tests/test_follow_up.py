import json
import unittest
from unittest.mock import Mock

from resume.follow_up import maybe_insert_follow_up


class FollowUpTests(unittest.TestCase):
    def setUp(self):
        self.plan = [
            {
                "id": f"R{i}",
                "category": "technical",
                "topic": topic,
                "question": f"Explain {topic}",
            }
            for i, topic in enumerate(["Java", "Redis", "Python", "SQL"])
        ]
        self.result = {
            "answer": "I used a semaphore to prevent duplicate form submissions.",
            "evaluation": {"quality": {"score": 52.5, "ratings": {"depth": 1}}},
            "feedback": "Explain your trade-offs.",
        }
        self.client = Mock()

    def insert(self, i=0):
        maybe_insert_follow_up(self.plan, i, self.result, self.client)

    def test_semaphore_and_no_recursion(self):
        self.insert()
        self.insert()
        self.insert(1)
        self.assertEqual(len(self.plan), 5)
        self.assertIn("different JVMs", self.plan[1]["question"])
        self.assertEqual(self.plan[2]["topic"], "Redis")
        self.client.generate.assert_not_called()

    def test_generated_and_budget(self):
        self.insert()
        self.result["answer"] = "I cache records with Redis."
        self.client.generate.return_value = json.dumps(
            {
                "evidence": "cache records",
                "question": "When you cache records, how do you test recovery from a failure?",
            }
        )
        self.insert(2)
        self.assertEqual(self.plan[3]["parent_id"], "R1")
        self.insert(4)
        self.assertEqual(len(self.plan), 6)
        self.client.generate.assert_called_once()

    def test_strong_or_unavailable(self):
        for quality in (None, {"score": 75}, {"score": 100}):
            self.result["evaluation"]["quality"] = quality
            self.insert()
        self.assertEqual(len(self.plan), 4)
        self.client.generate.assert_not_called()

    def test_invalid_or_unrelated(self):
        self.client.generate.side_effect = [
            TimeoutError(),
            "bad JSON",
            json.dumps({"evidence": "Docker", "question": "How did you test Docker?"}),
            json.dumps(
                {
                    "evidence": "semaphore",
                    "question": "How would you debug this failure?",
                }
            ),
        ]
        for _ in range(4):
            self.insert(1)
        self.assertEqual(len(self.plan), 4)

    def test_final_slot_can_expand(self):
        self.result["answer"] = "I measured SQL latency."
        self.client.generate.return_value = json.dumps(
            {
                "evidence": "SQL latency",
                "question": "How do you verify a recovery in SQL latency?",
            }
        )
        self.insert(3)
        self.assertEqual(self.plan[-1]["id"], "R3-F")
