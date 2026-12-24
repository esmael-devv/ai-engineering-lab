"""Run manually. Uses three live model requests, independent of the tool selector."""

from agents.quality import assess
from core.config import load_settings
from core.llm_client import LLMClient
from interview_bank import INTERVIEW_BANK
from tools.relevance_scorer import score_relevance

CASES = [
    ("terms", 100, "Idempotency, event ID, deduplication, offset, transactions."),
    (
        "incorrect",
        100,
        (
            "Idempotency is unnecessary. I would ignore the event ID, disable "
            "deduplication, commit the offset before processing and avoid transactions entirely."
        ),
    ),
    (
        "paraphrase",
        0,
        (
            "I would assign every incoming message a unique identifier and enforce a "
            "unique constraint in the database. The business operation and recording "
            "of that identifier would happen atomically so that replaying the same "
            "message cannot produce duplicate business effects."
        ),
    ),
]


def main():
    client = LLMClient(load_settings())
    question = INTERVIEW_BANK[0]
    scores = []
    try:
        for name, expected, answer in CASES:
            keywords = score_relevance(answer, question["expected_keywords"])["score"]
            quality, feedback = assess(client, question, answer)
            print(name, "keywords:", keywords, "quality:", quality, feedback)
            if keywords != expected or quality is None:
                raise SystemExit("Check question bank or judge response.")
            scores.append(quality["score"])
    finally:
        client.close()
    if not (scores[0] <= 20 and scores[1] <= 39 and scores[2] >= 60):
        raise SystemExit("Review ratings. Quality thresholds missed.")
    print("Calibration smoke test passed")


if __name__ == "__main__":
    main()
