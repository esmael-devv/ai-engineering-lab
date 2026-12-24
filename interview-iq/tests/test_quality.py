import json
import unittest
from unittest.mock import Mock

from agents.interviewer_agent import InterviewerAgent
from agents.quality import BEHAVIOR, TECH, assess
from interview_bank import INTERVIEW_BANK


class TestQuality(unittest.TestCase):
    def judge(self, scores, verdict="substantive", index=0):
        client = Mock()
        client.generate.return_value = json.dumps(
            {
                "scores": scores,
                "verdict": verdict,
                "feedback": "Explain the failure mode.",
            }
        )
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
        history = [
            {
                "question_id": "Q001",
                "topic": "Kafka",
                "relevance_score": 100,
                "evaluation": {
                    "quality": {"score": 0},
                    "score_relevance": {"missing_keywords": []},
                },
            }
        ]
        self.assertEqual(
            InterviewerAgent(client).select(history)["level"], "foundation"
        )

    def test_behavioral_retry(self):
        client = Mock()
        valid = json.dumps(
            {
                "verdict": "substantive",
                "scores": dict.fromkeys(BEHAVIOR, 3),
                "feedback": "Explain the outcome.",
            }
        )
        client.generate.side_effect = [valid.replace("ownership", "task"), valid]
        result, _ = assess(client, INTERVIEW_BANK[1], "demo")
        self.assertEqual(result["score"], 75)
        self.assertEqual(client.generate.call_count, 2)

    def test_fenced_response(self):
        client = Mock()
        client.generate.return_value = (
            "```json\n"
            + json.dumps(
                {
                    "verdict": "substantive",
                    "scores": dict.fromkeys(TECH, 3),
                    "feedback": "Explain the outcome.",
                }
            )
            + "\n```"
        )
        self.assertEqual(assess(client, INTERVIEW_BANK[0], "demo")[0]["score"], 75)
        client.generate.assert_called_once()

    def test_bounded_retry_private_logs(self):
        client = Mock()
        client.generate.return_value = "private content"
        with self.assertLogs("agents.quality", level="WARNING") as logs:
            result, _ = assess(client, INTERVIEW_BANK[1], "private content")
        self.assertIsNone(result)
        self.assertEqual(client.generate.call_count, 2)
        self.assertNotIn("private content", str(logs.output))
