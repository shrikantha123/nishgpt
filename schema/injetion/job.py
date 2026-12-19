"""State of one ingestion job, shaped so any transport can send it as JSON."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from schema.injetion.result import IngestionResult


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class JobStage(str, Enum):
    QUEUED = "queued"
    VALIDATING = "validating"
    CHUNKING = "chunking"
    INDEXING = "indexing"
    DONE = "done"


# Overall progress (0-100) reported when a stage starts.
STAGE_PROGRESS: dict[JobStage, int] = {
    JobStage.QUEUED: 0,
    JobStage.VALIDATING: 10,
    JobStage.CHUNKING: 35,
    JobStage.INDEXING: 70,
    JobStage.DONE: 100,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class IngestionJob:
    file_id: str
    filename: str
    status: JobStatus = JobStatus.QUEUED
    stage: JobStage = JobStage.QUEUED
    progress: int = 0
    result: IngestionResult | None = None
    error: str | None = None
    error_code: str | None = None
    created_at: str = field(default_factory=utc_now)
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        data["stage"] = self.stage.value
        return data
