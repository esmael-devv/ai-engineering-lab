import re
from collections import Counter

FILLER_WORDS = frozenset(
    {
        "um",
        "uh",
        "like",
        "basically",
        "actually",
        "literally",
        "hmm",
        "erm",
    }
)


def detect_filler_words(answer: str) -> dict:
    tokens = re.findall(r"\b\w+\b", answer.lower())

    filler_counts = Counter(token for token in tokens if token in FILLER_WORDS)

    total_words = len(tokens)
    total_fillers = sum(filler_counts.values())

    filler_percentage = (
        round(total_fillers / total_words * 100, 2) if total_words else 0.0
    )

    return {
        "total_words": total_words,
        "total_fillers": total_fillers,
        "filler_counts": dict(filler_counts),
        "filler_percentage": filler_percentage,
    }
