from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from exception.exception_handler import register_exception_handlers
from exception.injection_exception import InjectionError, PDFValidationError
from router import injetion as injection_router


# ---------------- FIXTURES ----------------

@pytest.fixture
def mock_injection():
    service = Mock()
    service.save_upload = AsyncMock(return_value=Path("uploads/abc123.pdf"))
    service.ingest_upload = AsyncMock()
    return service


@pytest.fixture
def client(mock_injection):
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(injection_router.router)
    app.dependency_overrides[injection_router.get_injetion] = lambda: mock_injection

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def upload_file(client, filename="valid.pdf", content=b"%PDF-1.4 test"):
    return client.post(
        "/upload",
        files={"file": (filename, content, "application/pdf")},
    )


# ---------------- ROUTER TESTS ----------------

class TestInjectionRouter:

    def test_router_initialization(self):
        assert injection_router.router.tags == ["Injetion"]

    def test_file_upload_success(self, client, mock_injection):
        response = upload_file(client)

        assert response.status_code == 202
        assert response.json() == {
            "file_id": "abc123",
            "filename": "valid.pdf",
            "status": "accepted",
        }
        mock_injection.save_upload.assert_awaited_once()

    def test_ingestion_scheduled_in_background(self, client, mock_injection):
        upload_file(client)

        mock_injection.ingest_upload.assert_awaited_once_with(
            Path("uploads/abc123.pdf"), "valid.pdf"
        )

    def test_validation_error_returns_400(self, client, mock_injection):
        mock_injection.save_upload.side_effect = PDFValidationError("PDF_EMPTY", "empty")

        response = upload_file(client, content=b"")

        assert response.status_code == 400
        assert response.json()["error"] == "PDF_EMPTY"
        mock_injection.ingest_upload.assert_not_awaited()

    def test_save_failure_returns_500(self, client, mock_injection):
        mock_injection.save_upload.side_effect = InjectionError(
            "FILE_SAVE_FAILED", "Failed to save uploaded file"
        )

        response = upload_file(client)

        assert response.status_code == 500
        assert response.json()["error"] == "FILE_SAVE_FAILED"
        mock_injection.ingest_upload.assert_not_awaited()


class TestUploadStatus:
    """The status endpoint exposes the job the pipeline is updating."""

    def test_status_returns_job_with_nested_result(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from dependency.injection_service import get_injetion
        from rag.injection.job_store import JobStore
        from router.injetion import router
        from rag.injection.schema import ChunkingResult, IndexingResult, IngestionResult

        jobs = JobStore()
        jobs.register("abc", "doc.pdf")
        jobs.complete("abc", IngestionResult(
            chunking=ChunkingResult(total_chunks=10, text_chunks=8, table_chunks=2, pages=3),
            indexing=IndexingResult(added=7, updated=0, skipped=3, deleted=0),
        ))
        service = type("S", (), {"jobs": jobs})()
        app = FastAPI()
        app.include_router(router, prefix="/api/v1")
        app.dependency_overrides[get_injetion] = lambda: service
        client = TestClient(app)

        body = client.get("/api/v1/upload/abc/status").json()
        assert body["status"] == "completed"
        assert body["result"]["chunking"]["total_chunks"] == 10
        assert body["result"]["indexing"]["skipped"] == 3
        assert client.get("/api/v1/upload/nope/status").status_code == 404
