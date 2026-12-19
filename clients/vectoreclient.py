from functools import lru_cache
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from langchain_core.vectorstores import VectorStore
from qdrant_client import QdrantClient
from langchain_core.embeddings import Embeddings
from typing import Optional
from settings import Settings, settings
from exception.client_exception import QdrantClientError, VectorStoreInitError


@lru_cache(maxsize=10)
def get_qdrant_client(
    settings_obj: Settings,
    url: str | None = None,
    api_key: str | None = None,
    location: str | None = None
) -> QdrantClient:
    """Get cached Qdrant client.

    Args:
        url: Qdrant server URL. If None, uses settings_obj.qdrant_url.
        api_key: Qdrant API key. If None, uses settings_obj.qdrant_api_key.
        location: Qdrant location. If None, uses settings_obj.qdrant_location.
        settings_obj: Settings object. If None, uses default settings.

    Returns:
        Cached QdrantClient instance.
        
    """
    try:
        _settings = settings_obj or settings

        return QdrantClient(
            url=url or _settings.qdrant_url,
            api_key=api_key or _settings.qdrant_api_key,
            location=location or _settings.qdrant_location,
        )
    except Exception as e:
        raise QdrantClientError(
            error_code="QDRANT_CLIENT_INIT_FAILED",
            details=f"Failed to initialize Qdrant client: {e}"
        ) from e
        


@lru_cache(maxsize=10)
def get_vector_store(
    settings_obj: Settings,
    collection_name: str | None = None,
    dense_embeddings: Embeddings | None = None,
    sparse_embeddings: Embeddings | None = None,
    url: str | None = None,
    api_key: str | None = None,
    location: str | None = None
) -> VectorStore:
    """Get cached Qdrant vector store with dense and sparse embeddings.

    Args:
        collection_name: Name of the Qdrant collection. If None, uses settings_obj.collection_name.
        dense_embeddings: Dense embeddings instance to use.
        sparse_embeddings: Sparse embeddings instance for hybrid search.
        url: Qdrant server URL. If None, uses settings_obj.qdrant_url.
        api_key: Qdrant API key. If None, uses settings_obj.qdrant_api_key.
        location: Qdrant location. If None, uses settings_obj.qdrant_location.
        settings_obj: Settings object. If None, uses default settings.

    Returns:
        Cached VectorStore instance.
    """
    try:
        _settings = settings_obj or settings
        return QdrantVectorStore(
            client=get_qdrant_client(_settings, url, api_key, location),
            collection_name=collection_name or _settings.collection_name,
            embedding=dense_embeddings,
            sparse_embedding=sparse_embeddings,
            retrieval_mode=RetrievalMode.HYBRID,
            vector_name="dense",
            sparse_vector_name="sparse",
        )
    except Exception as e:
        raise VectorStoreInitError(
            error_code="VECTOR_STORE_INIT_FAILED",
            details=f"Failed to initialize vector store: {e}"
        ) from e
