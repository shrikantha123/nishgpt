"""Schema describing the output of the vector-store indexing step."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class IndexingResult:
    """Summary returned by LangChain's ``index()`` call."""

    added: int = 0
    updated: int = 0
    skipped: int = 0
    deleted: int = 0

    @classmethod
    def from_index(cls, summary: dict[str, Any] | None) -> "IndexingResult":
        summary = summary or {}
        return cls(
            added=summary.get("num_added", 0),
            updated=summary.get("num_updated", 0),
            skipped=summary.get("num_skipped", 0),
            deleted=summary.get("num_deleted", 0),
        )
