from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from exception.exception_handler import register_exception_handlers
from exception.injection_exception import PDFValidationError
from router import injetion as injection_router
from settings import Settings


# ---------------- FIXTURES ----------------

@pytest.fixture
def mock_injection():
    service = Mock()
    service.validate_pdf = AsyncMock()
    service.run_injetion = AsyncMock()
    return service


@pytest.fixture
def upload_dir(tmp_path, monkeypatch):
    path = tmp_path / "uploads"
    monkeypatch.setattr(injection_router, "settings", Settings(upload_dir=str(path)))
    return path


@pytest.fixture
def client(mock_injection, upload_dir):
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(injection_router.router)
    app.dependency_overrides[injection_router.get_injetion] = lambda: mock_injection

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


# ---------------- HELPER ----------------

def upload_file(client, filename="valid.pdf", content=b"%PDF-1.4 test"):
    return client.post(
        "/upload",
        files={"file": (filename, content, "application/pdf")},
    )


# ---------------- ROUTER TESTS ----------------

class TestInjectionRouter:

    def test_router_initialization(self):
        assert injection_router.router.tags == ["Injetion"]

    def test_file_upload_success(self, client, mock_injection, upload_dir):
        response = upload_file(client)

        assert response.status_code == 202
        assert response.json()["filename"] == "valid.pdf"
        mock_injection.validate_pdf.assert_awaited_once()
        mock_injection.run_injetion.assert_awaited_once()
        assert mock_injection.run_injetion.await_args.kwargs["source"] == "valid.pdf"

    def test_temp_file_removed_after_ingestion(self, client, upload_dir):
        upload_file(client)

        assert list(upload_dir.glob("*.pdf")) == []

    def test_file_exists_while_ingesting(self, client, mock_injection, upload_dir):
        seen = {}

        async def check_file(path, source):
            seen["exists"] = path.exists()

        mock_injection.run_injetion.side_effect = check_file
        upload_file(client)

        assert seen["exists"] is True

    def test_file_upload_non_pdf_extension(self, client, mock_injection):
        response = upload_file(client, filename="notes.txt")

        assert response.status_code == 400
        mock_injection.run_injetion.assert_not_awaited()

    def test_file_upload_invalid_pdf_returns_400(self, client, mock_injection, upload_dir):
        mock_injection.validate_pdf.side_effect = PDFValidationError(
            "INVALID_PDF_MAGIC_BYTES", "not a pdf"
        )

        response = upload_file(client, content=b"NOT_A_PDF")

        assert response.status_code == 400
        assert response.json()["error"] == "INVALID_PDF_MAGIC_BYTES"
        mock_injection.run_injetion.assert_not_awaited()
        assert list(upload_dir.glob("*.pdf")) == []

    def test_file_upload_empty_file_returns_400(self, client, mock_injection):
        mock_injection.validate_pdf.side_effect = PDFValidationError("PDF_EMPTY", "empty")

        response = upload_file(client, content=b"")

        assert response.status_code == 400

    def test_file_upload_save_failure(self, client, mock_injection):
        with patch.object(injection_router.aiofiles, "open", side_effect=IOError("Save failed")):
            response = upload_file(client)

        assert response.status_code == 500
        assert response.json()["detail"] == "Failed to save file"
        mock_injection.run_injetion.assert_not_awaited()
