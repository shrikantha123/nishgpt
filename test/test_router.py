
import sys
import os

import pytest
import aiofiles

from unittest.mock import Mock, AsyncMock, patch
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

from router import injetion as injection_router


# ---------------- FIXTURES ----------------

@pytest.fixture
def mock_injection():
    service = Mock()
    service.run_injetion = AsyncMock()
    return service


@pytest.fixture
def client(mock_injection):
    app = FastAPI()
    app.include_router(injection_router.router)

    # Replace the real dependency with our mock service
    app.dependency_overrides[
        injection_router.get_injetion
    ] = lambda: mock_injection

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


@pytest.fixture
def valid_pdf(tmp_path):
    path = tmp_path / "valid.pdf"

    # Minimal PDF file content
    path.write_bytes(
        b"%PDF-1.4\n"
        b"1 0 obj\n"
        b"<< /Type /Catalog /Pages 2 0 R >>\n"
        b"endobj\n"
        b"2 0 obj\n"
        b"<< /Type /Pages /Kids [] /Count 0 >>\n"
        b"endobj\n"
        b"trailer\n"
        b"<< /Root 1 0 R >>\n"
        b"%%EOF"
    )

    return path


@pytest.fixture
def empty_pdf(tmp_path):
    path = tmp_path / "empty.pdf"
    path.write_bytes(b"")
    return path


@pytest.fixture
def invalid_pdf(tmp_path):
    path = tmp_path / "invalid.pdf"
    path.write_bytes(b"NOT_A_PDF")
    return path


# ---------------- HELPER ----------------

def upload_file(client, file_path):
    with open(file_path, "rb") as file:
        return client.post(
            "/upload",
            files={
                "file": (
                    file_path.name,
                    file,
                    "application/pdf"
                )
            }
        )


# ---------------- ROUTER TESTS ----------------

class TestInjectionRouter:

    def test_router_initialization(self):
        assert injection_router.router.tags == ["Injetion"]

    def test_file_upload_success(
        self, client, mock_injection, valid_pdf
    ):
        response = upload_file(client, valid_pdf)

        assert response.status_code == 200
        mock_injection.run_injetion.assert_awaited_once()

    def test_file_upload_empty_file(self, client, empty_pdf):
        response = upload_file(client, empty_pdf)

        assert response.status_code in (400, 422)

    def test_file_upload_invalid_pdf(self, client, invalid_pdf):
        response = upload_file(client, invalid_pdf)

        assert response.status_code in (400, 422)

    def test_file_upload_save_failure(
        self, client, valid_pdf
    ):
        with patch(
            "aiofiles.open",
            side_effect=IOError("Save failed")
        ):
            response = upload_file(client, valid_pdf)

        assert response.status_code == 500
