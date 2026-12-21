import json
import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from exception.exception_handler import (
    get_exception_status_code,
    client_initialization_exception_handler,
    injection_exception_handler,
    generic_exception_handler,
    register_exception_handlers,
    EXCEPTION_STATUS_CODES
)
from exception.client_exception import (
    ClientInitializationError,
    EmbeddingClientError,
    RecordManagerError,
    VectorStoreInitError,
    QdrantClientError,
    LLMClientError
)
from exception.injection_exception import (
    InjectionError,
    ChunkingError,
    PDFLoaderError,
    DocumentCleaningError,
    PDFValidationError
)
from fastapi import Request
from fastapi.responses import JSONResponse
from unittest.mock import Mock


class TestExceptionStatusCodes:
    """Tests for exception status code mapping."""

    def test_exception_status_codes_mapping(self):
        """Test that all expected exceptions are mapped."""
        expected_exceptions = [
            ClientInitializationError,
            EmbeddingClientError,
            RecordManagerError,
            VectorStoreInitError,
            QdrantClientError,
            LLMClientError,
            InjectionError,
            ChunkingError,
            PDFLoaderError,
            DocumentCleaningError,
            PDFValidationError
        ]
        for exc_type in expected_exceptions:
            assert exc_type in EXCEPTION_STATUS_CODES

    def test_get_exception_status_code_for_client_errors(self):
        """Test status code for client initialization errors."""
        exc = EmbeddingClientError("TEST", "test")
        status = get_exception_status_code(exc)
        assert status == 500

    def test_get_exception_status_code_for_pdf_loader_error(self):
        """Test status code for PDF loader error (400)."""
        exc = PDFLoaderError("TEST", "test")
        status = get_exception_status_code(exc)
        assert status == 400

    def test_get_exception_status_code_for_pdf_validation_error(self):
        """Test status code for PDF validation error (400)."""
        exc = PDFValidationError("TEST", "test")
        status = get_exception_status_code(exc)
        assert status == 400

    def test_get_exception_status_code_for_unknown_exception(self):
        """Test status code for unknown exception (default 500)."""
        exc = ValueError("Unknown error")
        status = get_exception_status_code(exc)
        assert status == 500


class TestExceptionHandlers:
    """Tests for exception handler functions."""

    @pytest.mark.asyncio
    async def test_client_initialization_exception_handler(self):
        """Test client initialization exception handler."""
        exc = EmbeddingClientError("EMBED_ERROR", "Embedding failed")
        request = Mock(spec=Request)

        response = await client_initialization_exception_handler(request, exc)

        assert isinstance(response, JSONResponse)
        assert response.status_code == 500

    @pytest.mark.asyncio
    async def test_client_initialization_exception_handler_content(self):
        """Test client initialization handler response content."""
        exc = EmbeddingClientError("EMBED_ERROR", "Embedding failed")
        request = Mock(spec=Request)

        response = await client_initialization_exception_handler(request, exc)
        content = response.body.decode() if hasattr(response, 'body') else {}

        assert "EMBED_ERROR" in str(content) or "EMBED_ERROR" in str(response.body)

    @pytest.mark.asyncio
    async def test_injection_exception_handler(self):
        """Test injection exception handler."""
        exc = ChunkingError("CHUNK_ERROR", "Chunking failed")
        request = Mock(spec=Request)

        response = await injection_exception_handler(request, exc)

        assert isinstance(response, JSONResponse)
        assert response.status_code == 500

    @pytest.mark.asyncio
    async def test_injection_exception_handler_content(self):
        """Test injection handler response content."""
        exc = ChunkingError("CHUNK_ERROR", "Chunking failed")
        request = Mock(spec=Request)

        response = await injection_exception_handler(request, exc)

        body = json.loads(response.body)
        assert body["error"] == "CHUNK_ERROR"
        assert body["message"] == "Chunking failed"
        assert body["type"] == "ChunkingError"

    @pytest.mark.asyncio
    async def test_injection_handler_returns_400_for_pdf_errors(self):
        """Subclass status (400) must win over the InjectionError base (500)."""
        response = await injection_exception_handler(
            Mock(spec=Request), PDFValidationError("PDF_EMPTY", "empty")
        )

        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_generic_exception_handler(self):
        """Test generic exception handler."""
        exc = ValueError("Generic error")
        request = Mock(spec=Request)

        response = await generic_exception_handler(request, exc)

        assert isinstance(response, JSONResponse)
        assert response.status_code == 500

    @pytest.mark.asyncio
    async def test_generic_exception_handler_content(self):
        """Test generic handler response content."""
        exc = ValueError("Generic error")
        request = Mock(spec=Request)

        response = await generic_exception_handler(request, exc)

        body = json.loads(response.body)
        assert body["error"] == "INTERNAL_SERVER_ERROR"
        assert "Generic error" not in body["message"]  # internal details must not leak


class TestRegisterExceptionHandlers:
    """Tests for registering exception handlers."""

    def test_register_exception_handlers(self):
        """Test registering all exception handlers."""
        mock_app = Mock()
        mock_app.add_exception_handler = Mock()

        register_exception_handlers(mock_app)

        # ClientInitializationError, InjectionError, RetrievalError, Exception
        assert mock_app.add_exception_handler.call_count == 4

    def test_register_exception_handlers_client_error(self):
        """Test that ClientInitializationError handler is registered."""
        mock_app = Mock()
        mock_app.add_exception_handler = Mock()

        register_exception_handlers(mock_app)

        # Check the calls
        calls = mock_app.add_exception_handler.call_args_list
        exception_types = [call[0][0] for call in calls]

        assert ClientInitializationError in exception_types

    def test_register_exception_handlers_injection_error(self):
        """Test that InjectionError handler is registered."""
        mock_app = Mock()
        mock_app.add_exception_handler = Mock()

        register_exception_handlers(mock_app)

        calls = mock_app.add_exception_handler.call_args_list
        exception_types = [call[0][0] for call in calls]

        assert InjectionError in exception_types

    def test_register_exception_handlers_generic_error(self):
        """Test that generic Exception handler is registered."""
        mock_app = Mock()
        mock_app.add_exception_handler = Mock()

        register_exception_handlers(mock_app)

        calls = mock_app.add_exception_handler.call_args_list
        exception_types = [call[0][0] for call in calls]

        assert Exception in exception_types
