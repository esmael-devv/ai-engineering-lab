import json

from agents.evaluator_agent import EvaluatorAgent
from core.config import load_settings
from core.llm_client import LLMClient
from interview_bank import INTERVIEW_BANK


def main():
    settings = load_settings()
    client = LLMClient(settings)
    evaluator = EvaluatorAgent(client)

    try:
        question = INTERVIEW_BANK[0]

        answer = (
            "Um, I would basically implement idempotency "
            "using a unique event ID and maintain a "
            "deduplication table to prevent duplicate "
            "message processing."
        )

        result = evaluator.evaluate(question, answer)

        print("\n=== INTERVIEW IQ ===\n")

        print(json.dumps(result, indent=4))

    finally:
        client.close()


if __name__ == "__main__":
    main()
