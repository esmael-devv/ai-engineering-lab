import json
import unittest
from unittest.mock import Mock

from agents.interviewer_agent import InterviewerAgent
from agents.quality import BEHAVIOR, TECH, assess
from interview_bank import INTERVIEW_BANK


class TestQuality(unittest.TestCase):
    def judge(self, scores, verdict="substantive", index=0):
        client = Mock()
        client.generate.return_value = json.dumps({
            "scores": scores, "verdict": verdict, "feedback": "Explain the failure mode."
        })
        return assess(client, INTERVIEW_BANK[index], "demo")[0]

    def test_caps(self):
        self.assertEqual(self.judge(dict.fromkeys(TECH, 4), "list_only")["score"], 20)
        self.assertEqual(self.judge(dict.fromkeys(TECH, 4), "major_error")["score"], 39)

    def test_weights(self):
        scores = dict.fromkeys(TECH, 0)
        scores["correctness"] = 4
        self.assertEqual(self.judge(scores)["score"], 40)
        self.assertEqual(self.judge(dict.fromkeys(BEHAVIOR, 4), index=1)["score"], 100)

    def test_invalid(self):
        for bad in (True, 5, -1, 1.5, "2"):
            self.assertIsNone(self.judge(dict.fromkeys(TECH, bad)))
        self.assertIsNone(self.judge({}))
        client = Mock()
        client.generate.return_value = "Invalid JSON"
        self.assertIsNone(assess(client, INTERVIEW_BANK[0], "demo")[0])

    def test_zero_overrides_keywords(self):
        client = Mock()
        client.generate.return_value = "invalid"
        history = [{
            "question_id": "Q001", "topic": "Kafka", "relevance_score": 100,
            "evaluation": {"quality": {"score": 0}, "score_relevance": {"missing_keywords": []}},
        }]
        self.assertEqual(InterviewerAgent(client).select(history)["level"], "foundation")
