"""In-memory job tracking.

A job is registered when an upload is accepted and later completed or failed.
Any transport (polling endpoint, WebSocket, SSE) only has to read
``JobStore.get(file_id)`` and send ``job.to_dict()``.
"""
from __future__ import annotations

from collections import OrderedDict

from rag.injection.schema import IngestionJob, IngestionResult, JobStatus
from rag.injection.schema.job import utc_now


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

    def complete(self, file_id: str, result: IngestionResult) -> None:
        job = self.get(file_id)
        if job:
            job.status = JobStatus.COMPLETED
            job.result = result
            job.finished_at = utc_now()

    def fail(self, file_id: str, error: str, error_code: str | None = None) -> None:
        job = self.get(file_id)
        if job:
            job.status = JobStatus.FAILED
            job.error = error
            job.error_code = error_code
            job.finished_at = utc_now()
