"""Document loading and overlapping text chunking utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass
class TextChunk:
    """Represents an indexed slice of a source document."""

    chunk_id: str
    source: str
    text: str
    chunk_index: int


def chunk_text(text: str, source: str, chunk_size: int = 420, overlap: int = 80) -> list[TextChunk]:
    """Split text into overlapping character-bounded word chunks."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    words = cleaned.split(" ")
    chunks: list[TextChunk] = []
    start = 0
    idx = 0

    while start < len(words):
        current_words: list[str] = []
        length = 0
        cursor = start
        while cursor < len(words):
            word = words[cursor]
            add_len = len(word) + (1 if current_words else 0)
            if current_words and length + add_len > chunk_size:
                break
            current_words.append(word)
            length += add_len
            cursor += 1

        chunk_str = " ".join(current_words)
        chunks.append(
            TextChunk(
                chunk_id=f"{Path(source).stem}#chunk-{idx}",
                source=source,
                text=chunk_str,
                chunk_index=idx,
            )
        )
        if cursor >= len(words):
            break

        # Step back by approximate overlap words
        overlap_chars = 0
        back_steps = 0
        for w in reversed(current_words):
            if overlap_chars + len(w) > overlap:
                break
            overlap_chars += len(w) + 1
            back_steps += 1
        start = max(start + 1, cursor - back_steps)
        idx += 1

    return chunks


def load_directory_chunks(docs_dir: Path, chunk_size: int = 420, overlap: int = 80) -> list[TextChunk]:
    """Load and chunk all .txt and .md files in a directory."""
    all_chunks: list[TextChunk] = []
    for path in sorted(docs_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
            content = path.read_text(encoding="utf-8")
            all_chunks.extend(chunk_text(content, source=path.name, chunk_size=chunk_size, overlap=overlap))
    return all_chunks
