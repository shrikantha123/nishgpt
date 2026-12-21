"""State of one ingestion job, shaped so any transport can send it as JSON."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from rag.injection.schema.result import IngestionResult


class JobStatus(str, Enum):
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class IngestionJob:
    file_id: str
    filename: str
    status: JobStatus = JobStatus.PROCESSING
    result: IngestionResult | None = None
    error: str | None = None
    error_code: str | None = None
    created_at: str = field(default_factory=utc_now)
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data
