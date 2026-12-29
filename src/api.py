"""FastAPI service exposing document ingestion and RAG question-answering endpoints."""

from __future__ import annotations

from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .chunker import chunk_text, load_directory_chunks
from .rag_engine import RAGEngine
from .vector_store import LocalVectorStore

app = FastAPI(title="Document Q&A Assistant (RAG API)", version="1.0.0")

store = LocalVectorStore(db_path=Path("data/vector_index.db"))
sample_dir = Path("sample_docs")
if sample_dir.exists():
    initial_chunks = load_directory_chunks(sample_dir)
    if initial_chunks:
        store.index_chunks(initial_chunks)
engine = RAGEngine(store)


class IngestRequest(BaseModel):
    source: str = Field(..., min_length=1)
    content: str = Field(..., min_length=10)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=3, ge=1, le=10)


@app.get("/health")
def health() -> dict[str, int | str]:
    """Return service status and indexed chunk count."""
    return {"status": "ok", "indexed_chunks": len(store.chunks)}


@app.post("/ingest")
def ingest_document(payload: IngestRequest) -> dict[str, int | str]:
    """Chunk and index a new document into the vector store."""
    new_chunks = chunk_text(payload.content, source=payload.source)
    if not new_chunks:
        raise HTTPException(status_code=400, detail="Document produced no valid text chunks.")
    combined = [c for c in store.chunks if c.source != payload.source] + new_chunks
    total = store.index_chunks(combined)
    return {"source": payload.source, "chunks_added": len(new_chunks), "total_indexed_chunks": total}


@app.post("/query")
def query_rag(payload: QueryRequest) -> dict:
    """Retrieve matching context passages and return a grounded answer."""
    if not store.chunks:
        raise HTTPException(status_code=400, detail="No documents indexed yet.")
    return engine.ask(payload.query, top_k=payload.top_k)
