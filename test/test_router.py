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
