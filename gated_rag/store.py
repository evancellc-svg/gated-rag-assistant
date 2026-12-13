"""SQLite-backed chunk store + in-memory vector index."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .chunking import Chunk
from .embeddings import Embedder, HashingTfidfEmbedder, Vector, cosine


@dataclass(frozen=True)
class Retrieved:
    chunk: Chunk
    score: float
    citation: str  # e.g. "K1"


class Index:
    """Chunks + their vectors, searchable by cosine similarity."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder: Embedder = embedder or HashingTfidfEmbedder()
        self.chunks: list[Chunk] = []
        self.vectors: list[Vector] = []

    def build(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        self.embedder.fit([c.text for c in self.chunks])
        self.vectors = [self.embedder.embed(c.text) for c in self.chunks]

    def search(self, query: str, top_k: int = 4, prefer_distinct_docs: bool = True) -> list[Retrieved]:
        query_vector = self.embedder.embed(query)
        scored = sorted(
            ((cosine(query_vector, vec), i) for i, vec in enumerate(self.vectors)),
            reverse=True,
        )
        picked: list[tuple[float, int]] = []
        seen_docs: set[str] = set()
        # First pass: best chunk per document, so multi-topic questions can
        # cite distinct sources. Second pass fills any remaining slots.
        for score, i in scored:
            if len(picked) >= top_k:
                break
            if prefer_distinct_docs and self.chunks[i].doc_id in seen_docs:
                continue
            picked.append((score, i))
            seen_docs.add(self.chunks[i].doc_id)
        if len(picked) < top_k:
            chosen = {i for _, i in picked}
            for score, i in scored:
                if len(picked) >= top_k:
                    break
                if i not in chosen:
                    picked.append((score, i))
        picked.sort(reverse=True)
        return [
            Retrieved(chunk=self.chunks[i], score=score, citation=f"K{rank + 1}")
            for rank, (score, i) in enumerate(picked)
        ]

    # -- persistence -------------------------------------------------------

    def save(self, db_path: str | Path) -> None:
        conn = sqlite3.connect(db_path)
        try:
            conn.executescript(
                """
                DROP TABLE IF EXISTS chunks;
                DROP TABLE IF EXISTS meta;
                CREATE TABLE chunks (
                    chunk_id TEXT PRIMARY KEY, doc_id TEXT, title TEXT,
                    text TEXT, source TEXT, vector TEXT
                );
                CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
                """
            )
            conn.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        c.chunk_id, c.doc_id, c.title, c.text, c.source,
                        json.dumps({str(k): v for k, v in vec.items()}),
                    )
                    for c, vec in zip(self.chunks, self.vectors)
                ],
            )
            idf = getattr(self.embedder, "idf", {})
            conn.executemany(
                "INSERT INTO meta VALUES (?, ?)",
                [
                    ("embedder", type(self.embedder).__name__),
                    ("idf", json.dumps(idf)),
                    ("default_idf", str(getattr(self.embedder, "default_idf", 1.0))),
                ],
            )
            conn.commit()
        finally:
            conn.close()

    @classmethod
    def load(cls, db_path: str | Path) -> "Index":
        conn = sqlite3.connect(db_path)
        try:
            rows = conn.execute(
                "SELECT chunk_id, doc_id, title, text, source, vector FROM chunks"
            ).fetchall()
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        finally:
            conn.close()
        index = cls()
        if isinstance(index.embedder, HashingTfidfEmbedder):
            index.embedder.idf = {k: float(v) for k, v in json.loads(meta.get("idf", "{}")).items()}
            index.embedder.default_idf = float(meta.get("default_idf", 1.0))
        index.chunks = [
            Chunk(chunk_id=r[0], doc_id=r[1], title=r[2], text=r[3], source=r[4])
            for r in rows
        ]
        index.vectors = [
            {int(k): float(v) for k, v in json.loads(r[5]).items()} for r in rows
        ]
        return index
