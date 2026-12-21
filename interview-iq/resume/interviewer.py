"""Build interview plans locally from verified technology mentions."""

import re

from resume.chunker import chunk_resume
from resume.parser import ResumeError, parse_resume
from resume.vector_store import ResumeIndex

# Only trusted labels enter downstream prompts. Never copy free-form PDF text.
SKILLS = {
    "Kafka": "Kafka",
    "AWS": "AWS|Amazon Web Services",
    "SQS": "SQS",
    "Java": "Java",
    "Spring Boot": r"Spring\s+Boot",
    "C#": "C#",
    ".NET": r"\.NET",
    "Python": "Python",
    "SQL": "SQL|PostgreSQL|MySQL",
    "Redis": "Redis",
    "Docker": "Docker",
    "Kubernetes": "Kubernetes|K8s",
    "RAG": r"RAG|retrieval[ -]augmented generation",
    "React": "React",
    "Angular": "Angular",
    "C++": r"C\+\+",
    "Spark": "Spark",
    "Azure": "Azure",
    "JavaScript": "JavaScript",
    "Terraform": "Terraform",
}
PATTERNS = {
    skill: re.compile(rf"(?<!\w)(?:{pattern})(?!\w)", re.IGNORECASE)
    for skill, pattern in SKILLS.items()
}
# Retrieval query, category, interview prompt, coverage terms
ROUNDS = [
    (
        "designed architecture implemented service system",
        "technical",
        (
            "Your resume mentions {}. Describe a design decision involving it. "
            "What problem, constraints and alternatives shaped your choice?"
        ),
        ["problem", "constraints", "alternatives", "trade-off"],
    ),
    (
        "production incident debugging reliability monitoring",
        "behavioral",
        (
            "Describe a challenge involving {}. What was your responsibility, "
            "what action did you take, and what was the outcome?"
        ),
        ["challenge", "responsibility", "action", "outcome"],
    ),
    (
        "testing deployment integration failure recovery",
        "technical",
        (
            "For a system using {}, how would you test a failure scenario "
            "and verify recovery? Explain your expected result."
        ),
        ["test", "failure", "recovery", "expected"],
    ),
    (
        "optimization performance metrics improved reduced impact",
        "technical",
        (
            "How would you measure whether a change involving {} improved performance? "
            "Describe your baseline, metric and validation method."
        ),
        ["baseline", "metric", "performance", "validation"],
    ),
]


def build_plan(path, *, index_factory=ResumeIndex):
    chunks = chunk_resume(parse_resume(path))
    candidates = [
        c for c in chunks if any(p.search(c["text"]) for p in PATTERNS.values())
    ]
    if not candidates:
        raise ResumeError(
            "No supported technology found. Try a technical resume or Fixed mode."
        )
    if len(candidates) > 128:
        raise ResumeError("Too much text to index. Upload a shorter resume.")

    plan = []
    used = set()
    with index_factory() as index:
        index.replace(candidates)
        for number, (query, category, prompt, keywords) in enumerate(ROUNDS, 1):
            hits = index.search(query, limit=len(candidates))
            options = [
                (skill, hit)
                for hit in hits
                for skill, pattern in PATTERNS.items()
                if pattern.search(hit["text"])
            ]
            if not options:
                raise ResumeError("No usable matches. Try another PDF.")
            # Preserve similarity order within each group. Prefer new skills.
            skill, hit = min(options, key=lambda pair: pair[0] in used)
            used.add(skill)
            plan.append(
                {
                    "id": f"R{number:03}",
                    "topic": skill,
                    "category": category,
                    "question": prompt.format(skill),
                    "expected_keywords": keywords,
                    "source": f"Page {hit['page_number']} · {hit['section']}",
                }
            )
    return plan
