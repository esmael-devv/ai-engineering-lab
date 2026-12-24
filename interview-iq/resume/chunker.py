"""Page-local, section-aware windows over parse_resume output."""

import re
from collections.abc import Iterator

SECTION_NAMES = {
    "summary": ("summary", "professional summary", "profile", "career objective"),
    "experience": (
        "experience",
        "professional experience",
        "work experience",
        "employment history",
        "work history",
        "relevant experience",
    ),
    "skills": ("skills", "technical skills", "core competencies", "technologies"),
    "education": ("education", "academic background", "qualifications"),
    "projects": ("projects", "personal projects", "selected projects", "key projects"),
    "certifications": ("certifications", "licenses & certifications", "certificates"),
    "awards": ("awards", "achievements", "honors and awards"),
    "publications": ("publications", "research publications"),
}
HEADINGS = {name: section for section, names in SECTION_NAMES.items() for name in names}
WORD = re.compile(r"\S+")


def _sections(pages: list[dict]) -> Iterator[tuple[int, str, str]]:
    section = "general"
    for page in pages:
        number = page["page_number"]
        lines = []
        for line in page["text"].splitlines():
            label, _, rest = line.partition(":")
            heading = HEADINGS.get(" ".join(label.casefold().split()))
            if heading:
                if lines:
                    yield number, section, "\n".join(lines)
                    lines.clear()
                section = heading
                line = rest
            if line.strip():
                lines.append(line.strip())
        if lines:
            yield number, section, "\n".join(lines)


def chunk_resume(
    resume: dict, *, max_words: int = 160, overlap: int = 24
) -> list[dict]:
    """Keep section context across pages, but never mix sources in a chunk.

    IDs are local to one parsed resume. Namespace them by session/document
    before writing to a shared index. Word counts are not model token counts.
    """
    if type(max_words) is not int or type(overlap) is not int:
        raise TypeError("Window and overlap must be integers.")
    if not 0 <= overlap < max_words:
        raise ValueError("Expected 0 <= overlap < max_words.")

    chunks = []
    for number, section, text in _sections(resume["pages"]):
        words = list(WORD.finditer(text))
        for start in range(0, len(words), max_words - overlap):
            end = min(start + max_words, len(words))
            chunks.append(
                {
                    "chunk_id": f"p{number}-c{len(chunks) + 1}",
                    "page_number": number,
                    "section": section,
                    "text": text[words[start].start() : words[end - 1].end()],
                    "word_count": end - start,
                }
            )
            if end == len(words):
                break
    return chunks
