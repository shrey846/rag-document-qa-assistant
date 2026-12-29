"""Retrieval-Augmented Generation (RAG) answer synthesis grounded in retrieved context."""

from __future__ import annotations

import re
from typing import Any

from .vector_store import LocalVectorStore


def synthesize_grounded_answer(query: str, contexts: list[dict[str, Any]]) -> str:
    """Construct a concise, citation-backed answer from top retrieved context chunks."""
    if not contexts:
        return "No indexed documents matched your query."

    query_terms = set(re.findall(r"[a-zA-Z0-9]+", query.lower())) - {
        "what", "is", "are", "the", "a", "an", "how", "does", "do", "in", "for", "of", "to", "and"
    }

    ranked_sentences: list[tuple[int, str, str]] = []
    for ctx in contexts:
        sentences = re.split(r"(?<=[.!?])\s+", ctx["text"])
        for sent in sentences:
            sent_clean = sent.strip()
            if not sent_clean:
                continue
            words = set(re.findall(r"[a-zA-Z0-9]+", sent_clean.lower()))
            overlap = len(query_terms & words)
            ranked_sentences.append((overlap, ctx["source"], sent_clean))

    ranked_sentences.sort(key=lambda item: item[0], reverse=True)
    selected = ranked_sentences[:2] if ranked_sentences else []
    if not selected:
        return contexts[0]["text"]

    answer_parts = [f"{sent} (Source: {src})" for _, src, sent in selected]
    return " ".join(answer_parts)


class RAGEngine:
    """Coordinates document retrieval and grounded answer generation."""

    def __init__(self, store: LocalVectorStore) -> None:
        self.store = store

    def ask(self, query: str, top_k: int = 3) -> dict[str, Any]:
        """Retrieve relevant context chunks and synthesize a grounded response."""
        contexts = self.store.search(query, top_k=top_k)
        answer = synthesize_grounded_answer(query, contexts)
        return {
            "query": query,
            "answer": answer,
            "contexts": contexts,
        }
