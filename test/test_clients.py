import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from clients.embedding import get_dense_embedding_client, get_sparse_embedding_client
from clients.llm_client import get_llm_client
from clients.sql_recordmanger import get_sql_record_manager
from clients.vectoreclient import ensure_collection, get_qdrant_client, get_vector_store
from exception.client_exception import (
    EmbeddingClientError,
    LLMClientError,
    RecordManagerError,
    QdrantClientError,
    VectorStoreInitError
)
from settings import Settings
from unittest.mock import Mock, patch


class TestEmbeddingClient:
    """Tests for embedding client functions."""

    def test_get_dense_embedding_client_with_settings(self):
        """Test getting dense embedding client with settings."""
        mock_settings = Mock(spec=Settings)
        mock_settings.dense_embedding_model = "models/embedding-001"
        mock_settings.google_api_key = "test_api_key"
        mock_settings.dense_vector_size = 768

        with patch('clients.embedding.GoogleGenerativeAIEmbeddings') as mock_embeddings:
            result = get_dense_embedding_client(mock_settings)
            mock_embeddings.assert_called_once()
            assert result is not None

    def test_get_dense_embedding_client_with_custom_params(self):
        """Test getting dense embedding client with custom parameters."""
        mock_settings = Mock(spec=Settings)
        mock_settings.dense_embedding_model = "default_model"
        mock_settings.google_api_key = "default_key"
        mock_settings.dense_vector_size = 768

        with patch('clients.embedding.GoogleGenerativeAIEmbeddings') as mock_embeddings:
            result = get_dense_embedding_client(
                mock_settings,
                model="custom_model",
                api_key="custom_key"
            )
            mock_embeddings.assert_called_once()

    def test_get_dense_embedding_client_failure(self):
        """Test dense embedding client initialization failure."""
        mock_settings = Mock(spec=Settings)
        mock_settings.dense_embedding_model = "invalid_model"
        mock_settings.google_api_key = "invalid_key"

        with patch('clients.embedding.GoogleGenerativeAIEmbeddings', side_effect=Exception("API error")):
            with pytest.raises(EmbeddingClientError) as exc_info:
                get_dense_embedding_client(mock_settings)
            assert exc_info.value.error_code == "DENSE_EMBEDDING_INIT_FAILED"

    def test_get_sparse_embedding_client(self):
        """Sparse client is a fastembed model built from the configured name."""
        mock_settings = Mock(spec=Settings)
        mock_settings.sparse_embedding_model = "Qdrant/bm25"

        with patch('clients.embedding.FastEmbedSparse') as mock_sparse:
            result = get_sparse_embedding_client(mock_settings)

        mock_sparse.assert_called_once_with(model_name="Qdrant/bm25")
        assert result is mock_sparse.return_value

    def test_get_sparse_embedding_client_failure(self):
        """Test sparse embedding client initialization failure."""
        mock_settings = Mock(spec=Settings)
        mock_settings.sparse_embedding_model = "bad"

        with patch('clients.embedding.FastEmbedSparse', side_effect=Exception("model error")):
            with pytest.raises(EmbeddingClientError) as exc_info:
                get_sparse_embedding_client(mock_settings)
        assert exc_info.value.error_code == "SPARSE_EMBEDDING_INIT_FAILED"


class TestLLMClient:
    """Tests for LLM client functions."""

    def test_get_llm_client_with_settings(self):
        """Test getting LLM client with settings."""
        mock_settings = Mock(spec=Settings)
        mock_settings.llm_model = "llama3-8b-8192"
        mock_settings.groq_api_key = "test_api_key"
        mock_settings.temperature = 0.7
        mock_settings.max_tokens = 1024

        with patch('clients.llm_client.ChatGroq') as mock_chat:
            result = get_llm_client(mock_settings)
            mock_chat.assert_called_once()
            assert result is not None

    def test_get_llm_client_with_custom_params(self):
        """Test getting LLM client with custom parameters."""
        mock_settings = Mock(spec=Settings)
        mock_settings.llm_model = "default_model"
        mock_settings.groq_api_key = "default_key"
        mock_settings.temperature = 0.5
        mock_settings.max_tokens = 512

        with patch('clients.llm_client.ChatGroq') as mock_chat:
            result = get_llm_client(
                mock_settings,
                model="custom_model",
                api_key="custom_key",
                temperature=0.9,
                max_tokens=2048
            )
            mock_chat.assert_called_once()

    def test_get_llm_client_failure(self):
        """Test LLM client initialization failure."""
        mock_settings = Mock(spec=Settings)
        mock_settings.llm_model = "invalid_model"
        mock_settings.groq_api_key = "invalid_key"

        with patch('clients.llm_client.ChatGroq', side_effect=Exception("Groq error")):
            with pytest.raises(LLMClientError) as exc_info:
                get_llm_client(mock_settings)
            assert exc_info.value.error_code == "LLM_CLIENT_INIT_FAILED"


class TestSQLRecordManager:
    """Tests for SQL record manager functions."""

    def test_get_sql_record_manager_with_settings(self):
        """Test getting SQL record manager with settings."""
        mock_settings = Mock(spec=Settings)
        mock_settings.namespace = "test_namespace"
        mock_settings.db_uri = "sqlite:///test.db"

        with patch('clients.sql_recordmanger.create_engine') as mock_engine, \
             patch('clients.sql_recordmanger.SQLRecordManager') as mock_rm:
            result = get_sql_record_manager(mock_settings)
            mock_engine.assert_called_once()
            mock_rm.assert_called_once()
            assert result is not None

    def test_get_sql_record_manager_with_custom_params(self):
        """Test getting SQL record manager with custom parameters."""
        mock_settings = Mock(spec=Settings)
        mock_settings.namespace = "default_namespace"
        mock_settings.db_uri = "sqlite:///default.db"

        with patch('clients.sql_recordmanger.create_engine') as mock_engine, \
             patch('clients.sql_recordmanger.SQLRecordManager') as mock_rm:
            result = get_sql_record_manager(
                mock_settings,
                namespace="custom_namespace",
                db_uri="sqlite:///custom.db"
            )
            mock_engine.assert_called_once()
            mock_rm.assert_called_once()

    def test_get_sql_record_manager_failure(self):
        """Test SQL record manager initialization failure."""
        mock_settings = Mock(spec=Settings)
        mock_settings.namespace = "test_namespace"
        mock_settings.db_uri = "invalid://uri"

        with patch('clients.sql_recordmanger.create_engine', side_effect=Exception("DB error")):
            with pytest.raises(RecordManagerError) as exc_info:
                get_sql_record_manager(mock_settings)
            assert exc_info.value.error_code == "RECORD_MANAGER_INIT_FAILED"


class TestQdrantClient:
    """Tests for Qdrant client functions."""

    def test_get_qdrant_client_with_settings(self):
        """Test getting Qdrant client with settings."""
        mock_settings = Mock(spec=Settings)
        mock_settings.qdrant_url = "http://localhost:6333"
        mock_settings.qdrant_api_key = "test_key"
        mock_settings.qdrant_location = None

        with patch('clients.vectoreclient.QdrantClient') as mock_client:
            result = get_qdrant_client(mock_settings)
            mock_client.assert_called_once()
            assert result is not None

    def test_get_qdrant_client_with_custom_params(self):
        """Test getting Qdrant client with custom parameters."""
        mock_settings = Mock(spec=Settings)
        mock_settings.qdrant_url = "http://default:6333"
        mock_settings.qdrant_api_key = "default_key"
        mock_settings.qdrant_location = None

        with patch('clients.vectoreclient.QdrantClient') as mock_client:
            result = get_qdrant_client(
                mock_settings,
                url="http://custom:6333",
                api_key="custom_key"
            )
            mock_client.assert_called_once()

    def test_get_qdrant_client_failure(self):
        """Test Qdrant client initialization failure."""
        mock_settings = Mock(spec=Settings)
        mock_settings.qdrant_url = "invalid_url"

        with patch('clients.vectoreclient.QdrantClient', side_effect=Exception("Qdrant error")):
            with pytest.raises(QdrantClientError) as exc_info:
                get_qdrant_client(mock_settings)
            assert exc_info.value.error_code == "QDRANT_CLIENT_INIT_FAILED"


class TestVectorStore:
    """Tests for vector store functions."""

    def test_get_vector_store_with_settings(self):
        """Test getting vector store with settings."""
        mock_settings = Mock(spec=Settings)
        mock_settings.collection_name = "test_collection"
        mock_settings.qdrant_url = "http://localhost:6333"
        mock_settings.qdrant_api_key = "test_key"
        mock_settings.qdrant_location = None

        mock_embeddings = Mock()
        mock_sparse_embeddings = Mock()

        with patch('clients.vectoreclient.get_qdrant_client') as mock_qdrant, \
             patch('clients.vectoreclient.ensure_collection') as mock_ensure, \
             patch('clients.vectoreclient.QdrantVectorStore') as mock_vs:
            result = get_vector_store(
                mock_settings,
                dense_embeddings=mock_embeddings,
                sparse_embeddings=mock_sparse_embeddings
            )
            mock_qdrant.assert_called_once()
            mock_ensure.assert_called_once()
            mock_vs.assert_called_once()
            assert result is not None

    def test_get_vector_store_with_custom_params(self):
        """Test getting vector store with custom parameters."""
        mock_settings = Mock(spec=Settings)
        mock_settings.collection_name = "default_collection"
        mock_settings.qdrant_url = "http://default:6333"
        mock_settings.qdrant_api_key = "default_key"
        mock_settings.qdrant_location = None

        mock_embeddings = Mock()
        mock_sparse_embeddings = Mock()

        with patch('clients.vectoreclient.get_qdrant_client') as mock_qdrant, \
             patch('clients.vectoreclient.ensure_collection') as mock_ensure, \
             patch('clients.vectoreclient.QdrantVectorStore') as mock_vs:
            result = get_vector_store(
                mock_settings,
                collection_name="custom_collection",
                dense_embeddings=mock_embeddings,
                sparse_embeddings=mock_sparse_embeddings,
                url="http://custom:6333",
                api_key="custom_key"
            )
            mock_qdrant.assert_called_once()
            mock_ensure.assert_called_once()
            mock_vs.assert_called_once()

    def test_get_vector_store_failure(self):
        """Test vector store initialization failure."""
        mock_settings = Mock(spec=Settings)
        mock_settings.collection_name = "test_collection"
        mock_settings.qdrant_url = "http://localhost:6333"
        mock_settings.qdrant_api_key = "test_key"
        mock_settings.qdrant_location = None

        mock_embeddings = Mock()
        mock_sparse_embeddings = Mock()

        with patch('clients.vectoreclient.get_qdrant_client', side_effect=Exception("Error")):
            with pytest.raises(VectorStoreInitError) as exc_info:
                get_vector_store(
                    mock_settings,
                    dense_embeddings=mock_embeddings,
                    sparse_embeddings=mock_sparse_embeddings
                )
            assert exc_info.value.error_code == "VECTOR_STORE_INIT_FAILED"


class TestEnsureCollection:
    """Runs against a real in-memory Qdrant client, so wrong API calls fail."""

    def test_creates_hybrid_collection_when_missing(self):
        from qdrant_client import QdrantClient

        client = QdrantClient(":memory:")
        config = Settings(collection_name="docs", dense_vector_size=8)

        ensure_collection(client, config)

        info = client.get_collection("docs")
        assert info.config.params.vectors["dense"].size == 8
        assert "sparse" in info.config.params.sparse_vectors

    def test_is_idempotent(self):
        from qdrant_client import QdrantClient

        client = QdrantClient(":memory:")
        config = Settings(collection_name="docs", dense_vector_size=8)

        ensure_collection(client, config)
        ensure_collection(client, config)

        assert client.collection_exists("docs")
