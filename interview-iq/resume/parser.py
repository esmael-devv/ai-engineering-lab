"""Local text extraction. No file contents are logged or sent to a model."""

import re
from pathlib import Path

from pypdf import PdfReader

MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 30


class ResumeError(ValueError):
    """Safe validation message suitable for the upload form."""


def _normalize(text: str) -> str:
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def parse_resume(file_path: str | Path) -> dict:
    """Read a trusted local path and preserve original page numbers, even blanks."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError("Resume file not found.")
    if path.suffix.lower() != ".pdf":
        raise ResumeError("Please select a PDF file.")

    pages = []
    try:
        with path.open("rb") as stream:
            if stream.seek(0, 2) > MAX_BYTES:
                raise ResumeError("Resume exceeds the 10 MiB limit.")
            stream.seek(0)
            if stream.read(5) != b"%PDF-":
                raise ResumeError("Empty file or missing PDF header.")
            stream.seek(0)
            reader = PdfReader(stream)
            if reader.is_encrypted:
                raise ResumeError("Upload a PDF without password protection.")
            if len(reader.pages) > MAX_PAGES:
                raise ResumeError("Resume exceeds the 30-page limit.")
            for number, page in enumerate(reader.pages, start=1):
                text = _normalize(page.extract_text() or "")
                pages.append(
                    {
                        "page_number": number,
                        "text": text,
                        "word_count": len(text.split()),
                    }
                )
    except ResumeError:
        raise
    except Exception as exc:
        # PDF decoders can raise several exception types for damaged streams.
        raise ResumeError("Cannot read this PDF. Export it again and retry.") from exc

    if not any(page["text"] for page in pages):
        raise ResumeError("No readable text. Use OCR for scanned documents.")
    return {"file_name": path.name, "total_pages": len(pages), "pages": pages}
