"""CLI demo for Document Q&A Assistant (RAG Pipeline)."""

from pathlib import Path
from src.chunker import load_directory_chunks
from src.rag_engine import RAGEngine
from src.vector_store import LocalVectorStore


def main() -> None:
    chunks = load_directory_chunks(Path("sample_docs"))
    store = LocalVectorStore(db_path=Path("data/vector_index.db"))
    count = store.index_chunks(chunks)
    engine = RAGEngine(store)

    res = engine.ask("How does RAG use cosine similarity and vector embeddings?", top_k=2)
    print(f"Indexed {count} chunks.")
    print(f"Query : {res['query']}")
    print(f"Answer: {res['answer']}")


if __name__ == "__main__":
    main()
