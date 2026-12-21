"""Final outcome of ingesting one document."""
from __future__ import annotations

from dataclasses import dataclass, field

from rag.injection.schema.chunking import ChunkingResult
from rag.injection.schema.indexing import IndexingResult


@dataclass
class IngestionResult:
    chunking: ChunkingResult = field(default_factory=ChunkingResult)
    indexing: IndexingResult = field(default_factory=IndexingResult)
