"""Select from trusted question IDs. Never let model text define a scoring rubric."""

import json
import logging

from openai import OpenAIError

from interview_bank import INTERVIEW_BANK

LOG = logging.getLogger(__name__)


def probe(parent, level, prompt, keywords):
    return {
        **parent,
        "id": f"{parent['id']}-{level}",
        "level": level,
        "question": prompt,
        "expected_keywords": keywords.split("|"),
    }


# Each row has a foundational, applied and advanced probe, in that order.
PROBES = {
    "Q001": [
        (
            "Why might a consumer see the same event twice after a crash?",
            "offset|commit|retry|duplicate",
        ),
        (
            "How would you store an event ID so two consumers cannot both process it?",
            "event id|unique constraint|transaction|insert",
        ),
        (
            "A database write succeeds before the offset commit fails. How do you recover?",
            "offset|replay|idempotency|transaction",
        ),
    ],
    "Q002": [
        (
            "Describe the incident and your specific responsibility.",
            "production|impact|responsible|team",
        ),
        (
            "How did you isolate the root cause and verify your fix?",
            "root cause|metrics|latency|verified",
        ),
        (
            "What trade-off did you make, and how did you prevent a recurrence?",
            "trade-off|monitoring|alert|impact",
        ),
    ],
    "Q003": [
        (
            "How does a queue help when notification traffic spikes?",
            "queue|buffer|workers|backlog",
        ),
        (
            "How would you retry failed notifications without sending duplicates?",
            "retry|backoff|idempotency|message id",
        ),
        (
            "How would you protect healthy tenants when one provider stalls?",
            "timeout|rate limit|isolation|circuit breaker",
        ),
    ],
    "Q004": [
        (
            "Why split a document into chunks before embedding it?",
            "chunks|context|retrieval|embeddings",
        ),
        (
            "How would you debug a relevant passage missing from the top results?",
            "retrieval|chunks|similarity|top k",
        ),
        (
            "How would you measure retrieval quality separately from answer quality?",
            "recall|precision|ground truth|faithfulness",
        ),
    ],
}

LEVELS = ("foundation", "applied", "advanced")
FOLLOW_UPS = [
    probe(base, level, prompt, keywords)
    for base in INTERVIEW_BANK
    for level, (prompt, keywords) in zip(LEVELS, PROBES.get(base["id"], []))
]
BANK = {q["id"]: q for q in INTERVIEW_BANK + FOLLOW_UPS}


class InterviewerAgent:
    def __init__(self, client):
        self.client = client

    def select(self, history):
        if not history:
            return INTERVIEW_BANK[0]
        if len(history) >= len(INTERVIEW_BANK):
            return None

        seen = {row["question_id"] for row in history}
        last = history[-1]
        topic = last["topic"]
        quality = last["evaluation"].get("quality")
        score = quality["score"] if quality else last["relevance_score"]
        level = "foundation" if score < 40 else "applied" if score < 70 else "advanced"
        rotation = [q for q in INTERVIEW_BANK if q["id"] not in seen]
        same = [q for q in FOLLOW_UPS if q["topic"] == topic and q["id"] not in seen]
        if sum(row["topic"] == topic for row in history) >= 3:
            same = []
        target = LEVELS.index(level)
        same.sort(
            key=lambda q: (
                abs(LEVELS.index(q["level"]) - target),
                -LEVELS.index(q["level"]),
            )
        )
        # Prefer the suggested difficulty. For high scores, allow a topic change.
        choices = same[:2] if same and score < 90 else rotation + same[:1]
        if not choices:
            return None
        if len(choices) == 1:
            return choices[0]

        context = {
            "history": [
                [
                    row["topic"],
                    (row["evaluation"].get("quality") or {}).get(
                        "score", row["relevance_score"]
                    ),
                    row["evaluation"]["score_relevance"]["missing_keywords"],
                ]
                for row in history
            ],
            "target_level": level,
            "options": [
                [q["id"], q.get("level", "new topic"), q["question"]] for q in choices
            ],
        }
        try:
            selected = self.client.generate(
                [
                    {
                        "role": "system",
                        "content": (
                            "Choose the best next interview question based on the routing score. "
                            "History rows contain topic, routing score and unmatched terms. "
                            "Prefer the target level. At 90% or higher favor a new topic. "
                            "Return only one exact option ID."
                        ),
                    },
                    {"role": "user", "content": json.dumps(context)},
                ]
            ).strip()
            for option in choices:
                if selected == option["id"]:
                    return option
            LOG.warning("Interviewer returned an invalid ID. Using ranked default.")
        except (OpenAIError, TimeoutError, ValueError) as exc:
            LOG.warning("Interviewer fallback: %s", type(exc).__name__)
        return choices[0]
