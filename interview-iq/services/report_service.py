from statistics import mean


class ReportService:
    @staticmethod
    def generate_final_report(history: list[dict]) -> dict:
        if not history:
            return {
                "total_questions": 0,
                "average_relevance": None,
                "weakest_area": None,
                "strongest_area": None,
                "total_fillers": 0,
                "performance_history": [],
            }

        scores = [item["relevance_score"] for item in history]

        weakest = min(
            history,
            key=lambda item: item["relevance_score"],
        )

        strongest = max(
            history,
            key=lambda item: item["relevance_score"],
        )

        total_fillers = sum(
            item["evaluation"]["detect_filler_words"]["total_fillers"]
            for item in history
        )

        return {
            "total_questions": len(history),
            "average_relevance": round(mean(scores), 2),
            "weakest_area": {
                "question_id": weakest["question_id"],
                "topic": weakest["topic"],
                "question": weakest["question"],
                "score": weakest["relevance_score"],
                "missing_keywords": weakest["evaluation"]["score_relevance"][
                    "missing_keywords"
                ],
            },
            "strongest_area": {
                "question_id": strongest["question_id"],
                "topic": strongest["topic"],
                "question": strongest["question"],
                "score": strongest["relevance_score"],
            },
            "total_fillers": total_fillers,
            "performance_history": [
                {
                    "topic": item["topic"],
                    "score": item["relevance_score"],
                }
                for item in history
            ],
        }
