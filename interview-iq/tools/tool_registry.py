from tools.filler_detector import detect_filler_words
from tools.relevance_scorer import score_relevance
from tools.star_analyzer import check_star_structure

TOOL_REGISTRY = {
    "detect_filler_words": detect_filler_words,
    "check_star_structure": check_star_structure,
    "score_relevance": score_relevance,
}


TOOL_DESCRIPTIONS = {
    "detect_filler_words": (
        "Detect potential filler words and calculate "
        "their frequency in the candidate answer."
    ),
    "check_star_structure": (
        "Evaluate Situation, Task, Action and Result. "
        "Use only for behavioral interview questions."
    ),
    "score_relevance": (
        "Calculate answer relevance against the predefined interview question keywords."
    ),
}


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    }
    for name, description in TOOL_DESCRIPTIONS.items()
]
