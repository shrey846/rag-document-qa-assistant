# Document Q&A Assistant (RAG Pipeline)

A lightweight **Retrieval-Augmented Generation (RAG)** document question-answering system built with **Python**, **FastAPI**, **Scikit-learn**, and a **SQLite-persisted Vector Store**.

## Features
- **Overlapping Text Chunking**: Splits `.txt` and `.md` documents into configurable overlapping chunks with source metadata.
- **Local Vector Database**: Computes normalized dense TF-IDF + SVD embeddings persisted in SQLite (`vector_index.db`) and retrieves top-*k* passages via cosine similarity.
- **Grounded Answer Synthesis**: Extracts high-overlap context sentences with source citations.
- **FastAPI REST Service**: Exposes `/health`, `/ingest`, and `/query` endpoints with Pydantic validation.

## Quick Start
```bash
pip install -r requirements.txt
python main.py
uvicorn src.api:app --reload
pytest
```
