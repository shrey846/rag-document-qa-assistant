"""Tests for RAG Document Q&A Assistant."""

from pathlib import Path
from fastapi.testclient import TestClient

from src.api import app
from src.chunker import chunk_text
from src.rag_engine import RAGEngine
from src.vector_store import LocalVectorStore


def test_chunking_and_vector_retrieval(tmp_path: Path) -> None:
    c1 = chunk_text("Flutter and Kotlin power cross-platform Android mobile applications.", "mobile.txt", chunk_size=120, overlap=20)
    c2 = chunk_text("Vector databases store dense embeddings for fast cosine similarity search in RAG.", "rag.txt", chunk_size=120, overlap=20)
    store = LocalVectorStore(db_path=tmp_path / "test_vec.db")
    indexed = store.index_chunks(c1 + c2)
    assert indexed >= 2

    engine = RAGEngine(store)
    res = engine.ask("How do vector databases support RAG?", top_k=1)
    assert res["contexts"][0]["source"] == "rag.txt"
    assert "vector" in res["answer"].lower()


def test_fastapi_endpoints() -> None:
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    ingest = client.post(
        "/ingest",
        json={"source": "azure_notes.txt", "content": "Microsoft Azure Fundamentals covers cloud compute, storage, and networking basics."},
    )
    assert ingest.status_code == 200

    query = client.post("/query", json={"query": "What does Azure Fundamentals cover?", "top_k": 2})
    assert query.status_code == 200
    assert "azure" in query.json()["answer"].lower()
