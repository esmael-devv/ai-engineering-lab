import json

from agents.coach_agent import CoachAgent
from agents.evaluator_agent import EvaluatorAgent
from core.config import load_settings
from core.llm_client import LLMClient
from core.session_memory import SessionMemory
from interview_bank import INTERVIEW_BANK
from services.interview_session import InterviewSession


def main():
    client = LLMClient(load_settings())

    try:
        session = InterviewSession(
            evaluator=EvaluatorAgent(client),
            coach=CoachAgent(client),
            memory=SessionMemory(),
        )

        answers = [
            (
                INTERVIEW_BANK[0],
                (
                    "I use idempotency with a unique event ID, "
                    "deduplication, offset management "
                    "and transactions."
                ),
            ),
            (
                INTERVIEW_BANK[1],
                "I just fixed it somehow.",
            ),
            (
                INTERVIEW_BANK[2],
                (
                    "I use a queue, load balancer, retry "
                    "mechanism, database and horizontal scaling."
                ),
            ),
        ]

        for question, answer in answers:
            result = session.submit_answer(question, answer)

            print(
                question["topic"],
                result["relevance_score"],
            )

        report = session.generate_final_report()

        print("\n=== SESSION REPORT ===")

        print(json.dumps(report, indent=4))

        assert report["total_questions"] == 3
        assert report["average_relevance"] == 66.67
        assert report["weakest_area"]["question_id"] == "Q002"

        response = session.ask_agent(
            "What is my weakest area? Include the exact topic name and question ID."
        )

        print("\n=== COACH RESPONSE ===")
        print(response)

        assert "Q002" in response
        assert "problem solving" in response.lower()

        print("\nMEMORY CHECK PASSED")

    finally:
        client.close()


if __name__ == "__main__":
    main()
