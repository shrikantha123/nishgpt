"""In-memory job tracking.

This is the single place that knows how an ingestion job progresses. A transport
(polling endpoint, WebSocket, SSE) only has to read ``JobStore.get(file_id)`` and
send ``job.to_dict()``; nothing in the pipeline needs to change.
"""
from __future__ import annotations

from collections import OrderedDict

from schema.injetion import (
    STAGE_PROGRESS,
    IngestionJob,
    IngestionResult,
    JobStage,
    JobStatus,
)
from schema.injetion.job import utc_now


class JobStore:
    """Keeps the most recent jobs; the oldest are dropped first."""

    def __init__(self, max_jobs: int = 200):
        self.max_jobs = max_jobs
        self._jobs: OrderedDict[str, IngestionJob] = OrderedDict()

    def register(self, file_id: str, filename: str) -> IngestionJob:
        job = IngestionJob(file_id=file_id, filename=filename)
        self._jobs[file_id] = job
        while len(self._jobs) > self.max_jobs:
            self._jobs.popitem(last=False)
        return job

    def get(self, file_id: str) -> IngestionJob | None:
        return self._jobs.get(file_id)

    def set_stage(self, file_id: str, stage: JobStage) -> None:
        job = self.get(file_id)
        if job:
            job.status = JobStatus.PROCESSING
            job.stage = stage
            job.progress = STAGE_PROGRESS[stage]

    def complete(self, file_id: str, result: IngestionResult) -> None:
        job = self.get(file_id)
        if job:
            job.status = JobStatus.COMPLETED
            job.stage = JobStage.DONE
            job.progress = 100
            job.result = result
            job.finished_at = utc_now()

    def fail(self, file_id: str, error: str, error_code: str | None = None) -> None:
        job = self.get(file_id)
        if job:
            job.status = JobStatus.FAILED
            job.error = error
            job.error_code = error_code
            job.finished_at = utc_now()
