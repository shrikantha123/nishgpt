import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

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
from exception.retrival_exception import (
    RetrievalError,
    VectorStoreError,
    EmbeddingError,
    SearchError
)


class TestClientExceptions:
    """Tests for client exception classes."""

    def test_client_initialization_error_base(self):
        """Test base ClientInitializationError."""
        exc = ClientInitializationError("TEST_ERROR", "Test details", "TestClient")
        assert exc.error_code == "TEST_ERROR"
        assert exc.details == "Test details"
        assert exc.client_type == "TestClient"
        assert "TestClient" in str(exc)

    def test_client_initialization_error_without_client_type(self):
        """Test ClientInitializationError without client type."""
        exc = ClientInitializationError("TEST_ERROR", "Test details")
        assert exc.error_code == "TEST_ERROR"
        assert exc.details == "Test details"
        assert exc.client_type is None

    def test_embedding_client_error(self):
        """Test EmbeddingClientError."""
        exc = EmbeddingClientError("EMBED_ERROR", "Embedding failed")
        assert exc.error_code == "EMBED_ERROR"
        assert exc.client_type == "EmbeddingClient"

    def test_record_manager_error(self):
        """Test RecordManagerError."""
        exc = RecordManagerError("RM_ERROR", "Record manager failed")
        assert exc.error_code == "RM_ERROR"
        assert exc.client_type == "RecordManager"

    def test_vector_store_init_error(self):
        """Test VectorStoreInitError."""
        exc = VectorStoreInitError("VS_ERROR", "Vector store failed")
        assert exc.error_code == "VS_ERROR"
        assert exc.client_type == "VectorStore"

    def test_qdrant_client_error(self):
        """Test QdrantClientError."""
        exc = QdrantClientError("QDRANT_ERROR", "Qdrant failed")
        assert exc.error_code == "QDRANT_ERROR"
        assert exc.client_type == "QdrantClient"

    def test_llm_client_error(self):
        """Test LLMClientError."""
        exc = LLMClientError("LLM_ERROR", "LLM failed")
        assert exc.error_code == "LLM_ERROR"
        assert exc.client_type == "LLMClient"


class TestInjectionExceptions:
    """Tests for injection exception classes."""

    def test_injection_error_base(self):
        """Test base InjectionError."""
        exc = InjectionError("INJ_ERROR", "Injection failed")
        assert exc.error_code == "INJ_ERROR"
        assert exc.details == "Injection failed"
        assert "[INJ_ERROR]" in str(exc)

    def test_chunking_error(self):
        """Test ChunkingError."""
        exc = ChunkingError("CHUNK_ERROR", "Chunking failed")
        assert exc.error_code == "CHUNK_ERROR"
        assert exc.details == "Chunking failed"

    def test_pdf_loader_error(self):
        """Test PDFLoaderError."""
        exc = PDFLoaderError("PDF_ERROR", "PDF loading failed")
        assert exc.error_code == "PDF_ERROR"
        assert exc.details == "PDF loading failed"

    def test_document_cleaning_error(self):
        """Test DocumentCleaningError."""
        exc = DocumentCleaningError("CLEAN_ERROR", "Cleaning failed")
        assert exc.error_code == "CLEAN_ERROR"
        assert exc.details == "Cleaning failed"

    def test_pdf_validation_error(self):
        """Test PDFValidationError."""
        exc = PDFValidationError("VALID_ERROR", "Validation failed")
        assert exc.error_code == "VALID_ERROR"
        assert exc.details == "Validation failed"


class TestRetrievalExceptions:
    """Tests for retrieval exception classes."""

    def test_retrieval_error_base(self):
        """Test base RetrievalError."""
        exc = RetrievalError("RET_ERROR", "Retrieval failed")
        assert exc.error_code == "RET_ERROR"
        assert exc.details == "Retrieval failed"
        assert "[RET_ERROR]" in str(exc)

    def test_vector_store_error(self):
        """Test VectorStoreError."""
        exc = VectorStoreError("VS_ERROR", "Vector store failed")
        assert exc.error_code == "VS_ERROR"
        assert exc.details == "Vector store failed"

    def test_embedding_error(self):
        """Test EmbeddingError."""
        exc = EmbeddingError("EMBED_ERROR", "Embedding failed")
        assert exc.error_code == "EMBED_ERROR"
        assert exc.details == "Embedding failed"

    def test_search_error(self):
        """Test SearchError."""
        exc = SearchError("SEARCH_ERROR", "Search failed")
        assert exc.error_code == "SEARCH_ERROR"
        assert exc.details == "Search failed"


class TestExceptionInheritance:
    """Tests for exception inheritance."""

    def test_client_errors_inherit_from_base(self):
        """Test all client errors inherit from ClientInitializationError."""
        errors = [
            EmbeddingClientError("TEST", "test"),
            RecordManagerError("TEST", "test"),
            VectorStoreInitError("TEST", "test"),
            QdrantClientError("TEST", "test"),
            LLMClientError("TEST", "test")
        ]
        for error in errors:
            assert isinstance(error, ClientInitializationError)

    def test_injection_errors_inherit_from_base(self):
        """Test all injection errors inherit from InjectionError."""
        errors = [
            ChunkingError("TEST", "test"),
            PDFLoaderError("TEST", "test"),
            DocumentCleaningError("TEST", "test"),
            PDFValidationError("TEST", "test")
        ]
        for error in errors:
            assert isinstance(error, InjectionError)

    def test_retrieval_errors_inherit_from_base(self):
        """Test all retrieval errors inherit from RetrievalError."""
        errors = [
            VectorStoreError("TEST", "test"),
            EmbeddingError("TEST", "test"),
            SearchError("TEST", "test")
        ]
        for error in errors:
            assert isinstance(error, RetrievalError)

    def test_all_exceptions_are_exception_instances(self):
        """Test all custom exceptions are Exception instances."""
        exceptions = [
            ClientInitializationError("TEST", "test"),
            EmbeddingClientError("TEST", "test"),
            RecordManagerError("TEST", "test"),
            VectorStoreInitError("TEST", "test"),
            QdrantClientError("TEST", "test"),
            LLMClientError("TEST", "test"),
            InjectionError("TEST", "test"),
            ChunkingError("TEST", "test"),
            PDFLoaderError("TEST", "test"),
            DocumentCleaningError("TEST", "test"),
            PDFValidationError("TEST", "test"),
            RetrievalError("TEST", "test"),
            VectorStoreError("TEST", "test"),
            EmbeddingError("TEST", "test"),
            SearchError("TEST", "test")
        ]
        for exc in exceptions:
            assert isinstance(exc, Exception)
