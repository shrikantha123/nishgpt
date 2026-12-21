"""Schema describing the output of the chunking step."""
from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document


@dataclass
class ChunkingResult:
    """Counts describing the chunks produced from one document."""

    total_chunks: int = 0
    text_chunks: int = 0
    table_chunks: int = 0
    pages: int = 0

    @classmethod
    def from_chunks(cls, chunks: list[Document]) -> "ChunkingResult":
        types = [chunk.metadata.get("type") for chunk in chunks]
        pages = {
            chunk.metadata["page"]
            for chunk in chunks
            if chunk.metadata.get("page") is not None
        }
        return cls(
            total_chunks=len(chunks),
            text_chunks=types.count("text"),
            table_chunks=types.count("table"),
            pages=len(pages),
        )
