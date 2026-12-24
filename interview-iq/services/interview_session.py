from langsmith import traceable

from agents.coach_agent import CoachAgent
from agents.evaluator_agent import EvaluatorAgent
from core.session_memory import SessionMemory
from services.report_service import ReportService


class InterviewSession:
    def __init__(
        self,
        evaluator: EvaluatorAgent,
        coach: CoachAgent,
        memory: SessionMemory,
    ):
        self.evaluator = evaluator
        self.coach = coach
        self.memory = memory

    @traceable(name="Submit Interview Answer")
    def submit_answer(
        self,
        question: dict,
        answer: str,
    ) -> dict:
        evaluation = self.evaluator.evaluate(
            question,
            answer,
        )

        self.memory.add(evaluation)

        return evaluation

    @traceable(name="Generate Performance Report")
    def generate_final_report(self) -> dict:
        history = self.memory.get_history()

        return ReportService.generate_final_report(history)

    @traceable(name="Ask Interview Coach")
    def ask_agent(self, question: str) -> str:
        history = self.memory.get_history()

        report = ReportService.generate_final_report(history)

        return self.coach.ask_agent(
            question,
            history,
            report,
        )

    def get_scorecard(self) -> list[dict]:
        return [
            {
                "question_id": item["question_id"],
                "topic": item["topic"],
                "relevance": item["relevance_score"],
                "fillers": item["evaluation"]["detect_filler_words"]["total_fillers"],
            }
            for item in self.memory.get_history()
        ]
