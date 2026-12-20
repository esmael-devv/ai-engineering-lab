import re


def score_relevance(
    answer: str,
    expected_keywords: list[str],
) -> dict:
    keywords = {
        keyword.strip().lower() for keyword in expected_keywords if keyword.strip()
    }

    if not keywords:
        raise ValueError("Expected keywords cannot be empty")

    normalized_answer = answer.lower()

    matched = {
        keyword
        for keyword in keywords
        if re.search(
            rf"(?<!\w){re.escape(keyword)}(?!\w)",
            normalized_answer,
        )
    }

    missing = keywords - matched

    score = round(
        len(matched) / len(keywords) * 100,
        2,
    )

    return {
        "score": score,
        "matched_keywords": sorted(matched),
        "missing_keywords": sorted(missing),
        "total_keywords": len(keywords),
        "matched_count": len(matched),
    }
