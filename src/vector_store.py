"""SQLite-persisted vector store using dense TF-IDF + SVD embeddings and cosine similarity."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .chunker import TextChunk


class LocalVectorStore:
    """Persistent SQLite + NumPy vector index for semantic chunk retrieval."""

    def __init__(self, db_path: Path | None = None, embedding_dim: int = 64) -> None:
        self.db_path = db_path
        self.embedding_dim = embedding_dim
        self.chunks: list[TextChunk] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self.embeddings: np.ndarray | None = None

        if self.db_path is not None:
            self._init_db()

    def _init_db(self) -> None:
        assert self.db_path is not None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def index_chunks(self, chunks: list[TextChunk]) -> int:
        """Compute normalized dense embeddings for chunks and persist to SQLite if configured."""
        if not chunks:
            return 0

        self.chunks = list(chunks)
        texts = [c.text for c in self.chunks]

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        tfidf = self.vectorizer.fit_transform(texts)

        max_dim = min(self.embedding_dim, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
        if max_dim >= 2:
            self.svd = TruncatedSVD(n_components=max_dim, random_state=42)
            dense = self.svd.fit_transform(tfidf)
        else:
            self.svd = None
            dense = tfidf.toarray()

        self.embeddings = normalize(dense.astype(np.float64))

        if self.db_path is not None:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("DELETE FROM vector_chunks")
                rows = [
                    (
                        c.chunk_id,
                        c.source,
                        c.chunk_index,
                        c.text,
                        json.dumps(self.embeddings[i].tolist()),
                    )
                    for i, c in enumerate(self.chunks)
                ]
                conn.executemany(
                    "INSERT INTO vector_chunks (chunk_id, source, chunk_index, text, embedding_json) VALUES (?, ?, ?, ?, ?)",
                    rows,
                )
                conn.commit()

        return len(self.chunks)

    def _embed_query(self, query: str) -> np.ndarray:
        if self.vectorizer is None:
            raise RuntimeError("Vector store is empty. Index documents before querying.")
        q_tfidf = self.vectorizer.transform([query])
        q_dense = self.svd.transform(q_tfidf) if self.svd is not None else q_tfidf.toarray()
        return normalize(q_dense.astype(np.float64))[0]

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve top-k most semantically similar chunks via cosine similarity."""
        if not self.chunks or self.embeddings is None:
            return []

        q_vec = self._embed_query(query)
        scores = self.embeddings @ q_vec
        top_idx = np.argsort(scores)[::-1][:top_k]

        results: list[dict[str, Any]] = []
        for idx in top_idx:
            c = self.chunks[int(idx)]
            results.append(
                {
                    "chunk_id": c.chunk_id,
                    "source": c.source,
                    "text": c.text,
                    "score": round(float(scores[int(idx)]), 4),
                }
            )
        return results
