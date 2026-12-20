import unittest

from chromadb.errors import DuplicateIDError

from resume.chunker import chunk_resume
from resume.vector_store import ResumeIndex


def embed(texts):
    # Controlled vectors test real Chroma ranking without downloading a model.
    return [[1.0, 0.0] if "Kafka" in text else [0.0, 1.0] for text in texts]


def chunks(text):
    return chunk_resume({"pages": [{"page_number": 2, "text": text}]})


class IndexTests(unittest.TestCase):
    def test_rank_and_filter(self):
        with ResumeIndex(embed=embed) as index:
            index.replace(chunks("Skills: Python\nExperience: Kafka consumers"))
            first = index.search("Kafka", limit=1)[0]
            self.assertEqual(first["text"], "Kafka consumers")
            self.assertEqual(first["page_number"], 2)
            self.assertAlmostEqual(first["distance"], 0, places=5)
            self.assertEqual(
                index.search("Kafka", section="skills")[0]["text"], "Python"
            )
            self.assertEqual(index.search("Kafka", section="education"), [])

    def test_isolation_with_identical_ids(self):
        with ResumeIndex(embed=embed) as a, ResumeIndex(embed=embed) as b:
            a.replace(chunks("Alice Kafka"))
            b.replace(chunks("Bob Python"))
            self.assertEqual(b.search("Kafka")[0]["text"], "Bob Python")
            b.clear()
            self.assertEqual(b.search("Python"), [])
            self.assertEqual(a.search("Python")[0]["text"], "Alice Kafka")

    def test_replace_and_rollback(self):
        with ResumeIndex(embed=embed) as index:
            index.replace(chunks("old"))
            index.replace(chunks("new"))
            with self.assertRaises(DuplicateIDError):
                index.replace(chunks("a") * 2)
            self.assertEqual([r["text"] for r in index.search("old")], ["new"])

    def test_validation(self):
        with ResumeIndex(embed=embed) as index:
            with self.assertRaises(ValueError):
                index.replace([])
            with self.assertRaises(ValueError):
                index.search(" ")
            with self.assertRaises(ValueError):
                index.search("test", limit=0)
