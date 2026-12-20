import pytest

from tools.filler_detector import detect_filler_words
from tools.relevance_scorer import score_relevance
from tools.star_analyzer import check_star_structure


def test_filler_detection():
    result = detect_filler_words("Um I basically use Kafka and um Redis")

    assert result["total_fillers"] == 3
    assert result["filler_counts"]["um"] == 2
    assert result["filler_percentage"] == 37.5


def test_no_fillers():
    result = detect_filler_words("I implemented Kafka consumers.")

    assert result["total_fillers"] == 0


def test_empty_answer():
    result = detect_filler_words("")

    assert result["total_words"] == 0
    assert result["filler_percentage"] == 0


def test_filler_case_insensitive():
    result = detect_filler_words("UM Um um")

    assert result["total_fillers"] == 3


def test_complete_star():
    answer = (
        "Our team faced latency issues. "
        "I was responsible for optimization. "
        "I implemented caching. "
        "As a result latency decreased by 40%."
    )

    result = check_star_structure(answer)

    assert result["score"] == 100
    assert result["complete"] is True


def test_partial_star():
    result = check_star_structure("I implemented caching.")

    assert result["score"] == 25
    assert "result" in result["missing"]


def test_empty_star():
    result = check_star_structure("")

    assert result["score"] == 0


def test_full_relevance():
    result = score_relevance(
        "Kafka uses topics and partitions.",
        ["kafka", "topics", "partitions"],
    )

    assert result["score"] == 100


def test_partial_relevance():
    result = score_relevance(
        "I use Kafka.",
        ["kafka", "redis"],
    )

    assert result["score"] == 50


def test_zero_relevance():
    result = score_relevance(
        "I enjoy playing cricket.",
        ["kafka", "redis"],
    )

    assert result["score"] == 0


def test_multiword_keyword():
    result = score_relevance(
        "I use a unique event ID.",
        ["event id"],
    )

    assert result["score"] == 100


def test_duplicate_keywords():
    result = score_relevance(
        "Kafka",
        ["Kafka", "kafka", "redis"],
    )

    assert result["score"] == 50


def test_partial_word_mismatch():
    result = score_relevance(
        "JavaScript",
        ["java"],
    )

    assert result["score"] == 0


def test_empty_keywords():
    with pytest.raises(ValueError):
        score_relevance("Kafka", [])
