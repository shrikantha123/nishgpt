"""Final outcome of ingesting one document."""
from __future__ import annotations

from dataclasses import dataclass, field

from schema.injetion.chunking import ChunkingResult
from schema.injetion.indexing import IndexingResult


@dataclass
class IngestionResult:
    chunking: ChunkingResult = field(default_factory=ChunkingResult)
    indexing: IndexingResult = field(default_factory=IndexingResult)
