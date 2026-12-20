"""One in-memory Chroma collection per server-owned interview session."""

from threading import RLock
from uuid import uuid4

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from resume.chunker import chunk_resume
from resume.parser import parse_resume


class ResumeIndex:
    """Keep this object server-side. Close it on reset, expiry or disconnect."""

    def __init__(self, *, embed=None):
        self._client = chromadb.EphemeralClient()
        self._embed = embed if embed is not None else DefaultEmbeddingFunction()
        self._collection = None
        self._lock = RLock()

    def index_pdf(self, path):
        return self.replace(chunk_resume(parse_resume(path)))

    def replace(self, chunks):
        """Stage a complete replacement so a failed upload preserves the previous PDF."""
        if not chunks:
            raise ValueError("No resume content to index.")
        documents = [c["text"] for c in chunks]
        metadata = [
            {key: c[key] for key in ("section", "page_number", "word_count")}
            for c in chunks
        ]
        with self._lock:
            vectors = self._embed([f"{c['section']}: {c['text']}" for c in chunks])
            staged = self._client.create_collection(
                name=f"resume-{uuid4().hex}",
                embedding_function=None,
                configuration={"hnsw": {"space": "cosine"}},
            )
            try:
                staged.add(
                    ids=[c["chunk_id"] for c in chunks],
                    documents=documents,
                    metadatas=metadata,
                    embeddings=vectors,
                )
                self.clear()
            except Exception:
                self._client.delete_collection(staged.name)
                raise
            self._collection = staged
            return len(chunks)

    def search(self, query, *, limit=2, section=None):
        if not query.strip() or type(limit) is not int or limit < 1:
            raise ValueError("Enter a question and a positive result limit.")
        with self._lock:
            if self._collection is None:
                return []
            hits = self._collection.query(
                query_embeddings=self._embed([query.strip()]),
                n_results=min(limit, self._collection.count()),
                where={"section": section} if section else None,
                include=["documents", "metadatas", "distances"],
            )
            return [
                {"chunk_id": key, "text": text, **meta, "distance": distance}
                for key, text, meta, distance in zip(
                    hits["ids"][0],
                    hits["documents"][0],
                    hits["metadatas"][0],
                    hits["distances"][0],
                    strict=True,
                )
            ]

    def clear(self):
        with self._lock:
            if self._collection is not None:
                self._client.delete_collection(self._collection.name)
                self._collection = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.clear()
