import unittest
from unittest.mock import Mock

from agents.interviewer_agent import BANK, InterviewerAgent


def row(key, score):
    return {
        "question_id": key,
        "topic": BANK[key]["topic"],
        "relevance_score": score,
        "evaluation": {"score_relevance": {"missing_keywords": []}},
    }


class TestInterviewer(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.agent = InterviewerAgent(self.client)

    def test_allowed_choice(self):
        self.client.generate.return_value = "Q001-advanced"
        selected = self.agent.select([row("Q001", 60)])
        self.assertEqual(selected["id"], "Q001-advanced")

    def test_invalid_choice(self):
        self.client.generate.return_value = "Q001"
        for score, expected in [(20, "foundation"), (40, "applied"), (80, "advanced")]:
            selected = self.agent.select([row("Q001", score)])
            self.assertEqual(selected["level"], expected)

    def test_outage_and_cap(self):
        self.client.generate.side_effect = TimeoutError()
        history = []
        for _ in range(4):
            selected = self.agent.select(history)
            history.append(row(selected["id"], 20))
        self.assertEqual(len({r["question_id"] for r in history}), 4)
        self.assertEqual(sum(r["topic"] == "Kafka" for r in history), 3)
        self.assertIsNone(self.agent.select(history))

    def test_high_score_can_rotate(self):
        self.client.generate.return_value = "Q004"
        self.assertEqual(self.agent.select([row("Q001", 100)])["id"], "Q004")
