from core.session_memory import SessionMemory
from services.report_service import ReportService


def create_evaluation(topic, score):
    return {
        "question_id": topic,
        "topic": topic,
        "question": f"Explain {topic}",
        "answer": "Sample answer",
        "relevance_score": score,
        "evaluation": {
            "detect_filler_words": {
                "total_fillers": 2,
            },
            "score_relevance": {
                "missing_keywords": [],
            },
        },
    }


def test_session_memory():
    memory = SessionMemory()

    memory.add(create_evaluation("Kafka", 80))
    memory.add(create_evaluation("Redis", 40))

    assert memory.count() == 2


def test_session_isolation():
    first = SessionMemory()
    second = SessionMemory()

    first.add(create_evaluation("Kafka", 80))

    assert first.count() == 1
    assert second.count() == 0
    assert first.session_id != second.session_id


def test_memory_defensive_copy():
    memory = SessionMemory()

    memory.add(create_evaluation("Kafka", 80))

    history = memory.get_history()

    history[0]["relevance_score"] = 0

    assert memory.get_history()[0]["relevance_score"] == 80


def test_weakest_is_not_latest():
    memory = SessionMemory()

    memory.add(create_evaluation("Kafka", 90))
    memory.add(create_evaluation("Redis", 20))
    memory.add(create_evaluation("AWS", 100))

    report = ReportService.generate_final_report(memory.get_history())

    assert report["weakest_area"]["topic"] == "Redis"
    assert report["strongest_area"]["topic"] == "AWS"
    assert report["average_relevance"] == 70
    assert report["total_fillers"] == 6


def test_empty_history():
    report = ReportService.generate_final_report([])

    assert report["total_questions"] == 0
    assert report["weakest_area"] is None
    assert report["average_relevance"] is None


def test_clear_memory():
    memory = SessionMemory()

    memory.add(create_evaluation("Kafka", 90))
    memory.clear()

    assert memory.count() == 0
