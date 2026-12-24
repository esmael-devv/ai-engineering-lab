import unittest

from resume.chunker import chunk_resume
from resume.parser import _normalize


def document(*texts):
    return {
        "pages": [
            {"page_number": i, "text": _normalize(text)}
            for i, text in enumerate(texts, 1)
        ]
    }


class ChunkTests(unittest.TestCase):
    def test_headings(self):
        rows = chunk_resume(
            document(
                "Sam\nPROFESSIONAL EXPERIENCE\nBuilt Kafka consumers\nSkills: Java, AWS"
            )
        )
        self.assertEqual(
            [r["section"] for r in rows], ["general", "experience", "skills"]
        )
        self.assertEqual(rows[-1]["text"], "Java, AWS")

    def test_cross_page_context(self):
        rows = chunk_resume(
            document("Experience\nFirst role", "", "Second role\nEducation", "MS CS")
        )
        self.assertEqual(
            [(r["page_number"], r["section"], r["text"]) for r in rows],
            [
                (1, "experience", "First role"),
                (3, "experience", "Second role"),
                (4, "education", "MS CS"),
            ],
        )

    def test_overlap_and_end(self):
        rows = chunk_resume(document("a b c d e f g"), max_words=4, overlap=1)
        self.assertEqual([r["text"] for r in rows], ["a b c d", "d e f g"])

    def test_bullets_and_unknown_headings(self):
        text = "Experience with Java\n• Built APIs\n• Improved latency"
        self.assertEqual(chunk_resume(document(text))[0]["text"], text)

    def test_no_body(self):
        self.assertEqual(chunk_resume(document("", "SKILLS:\nEducation")), [])

    def test_bad_settings(self):
        for size, overlap in [(0, 0), (4, -1), (4, 4), (4, 5)]:
            with self.assertRaises(ValueError):
                chunk_resume(document("data"), max_words=size, overlap=overlap)
        with self.assertRaises(TypeError):
            chunk_resume(document("data"), max_words=True)

    def test_reconstruction(self):
        for count in range(1, 40):
            words = [str(i) for i in range(count)]
            for overlap in range(5):
                rows = chunk_resume(
                    document(" ".join(words)), max_words=5, overlap=overlap
                )
                rebuilt = rows[0]["text"].split()
                for row in rows[1:]:
                    rebuilt.extend(row["text"].split()[overlap:])
                self.assertEqual(rebuilt, words)
                self.assertEqual(len(rows), len({r["chunk_id"] for r in rows}))
                self.assertTrue(all(0 < r["word_count"] <= 5 for r in rows))
