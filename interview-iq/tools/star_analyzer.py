import re

STAR_PATTERNS = {
    "situation": [
        r"\bwhen\b",
        r"\bat my previous\b",
        r"\bwe faced\b",
        r"\bthe problem was\b",
        r"\bwe were experiencing\b",
        r"\bour team\b",
    ],
    "task": [
        r"\bi was responsible\b",
        r"\bmy responsibility\b",
        r"\bmy goal\b",
        r"\bi had to\b",
        r"\bi was tasked\b",
        r"\bmy task\b",
    ],
    "action": [
        r"\bi implemented\b",
        r"\bi developed\b",
        r"\bi created\b",
        r"\bi designed\b",
        r"\bi investigated\b",
        r"\bi worked\b",
        r"\bi introduced\b",
    ],
    "result": [
        r"\bas a result\b",
        r"\breduced\b",
        r"\bimproved\b",
        r"\bincreased\b",
        r"\bdecreased\b",
        r"\bachieved\b",
        r"\bsaved\b",
    ],
}


def check_star_structure(answer: str) -> dict:
    normalized_answer = answer.lower()

    components = {
        component: any(re.search(pattern, normalized_answer) for pattern in patterns)
        for component, patterns in STAR_PATTERNS.items()
    }

    present = [name for name, found in components.items() if found]

    missing = [name for name, found in components.items() if not found]

    return {
        "components": components,
        "present": present,
        "missing": missing,
        "score": len(present) * 25,
        "complete": not missing,
    }
