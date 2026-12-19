from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, SparseIndexParams, SparseVectorParams, VectorParams

from exception.client_exception import QdrantClientError, VectorStoreInitError
from settings import Settings, settings

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


@lru_cache(maxsize=10)
def get_qdrant_client(
    settings_obj: Settings,
    url: str | None = None,
    api_key: str | None = None,
    location: str | None = None
) -> QdrantClient:
    """Get cached Qdrant client.

    Args:
        settings_obj: Settings object (falls back to the default settings if falsy).
        url: Qdrant server URL. If None, uses settings_obj.qdrant_url.
        api_key: Qdrant API key. If None, uses settings_obj.qdrant_api_key.
        location: Qdrant location. If None, uses settings_obj.qdrant_location.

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


def ensure_collection(
    client: QdrantClient,
    settings_obj: Settings,
    collection_name: str | None = None,
) -> None:
    """Create the hybrid (dense + sparse) collection if it does not exist yet.

    QdrantVectorStore validates that the collection exists when it is constructed,
    so this must run before ``get_vector_store``.
    """
    name = collection_name or settings_obj.collection_name
    if client.collection_exists(name):
        return

    client.create_collection(
        collection_name=name,
        vectors_config={
            DENSE_VECTOR_NAME: VectorParams(size=settings_obj.dense_vector_size, distance=Distance.COSINE)
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: SparseVectorParams(index=SparseIndexParams(on_disk=False))
        },
    )


def get_vector_store(
    settings_obj: Settings,
    collection_name: str | None = None,
    dense_embeddings: Embeddings | None = None,
    sparse_embeddings=None,
    url: str | None = None,
    api_key: str | None = None,
    location: str | None = None
) -> VectorStore:
    """Build a Qdrant vector store with dense and sparse embeddings (hybrid search).

    Not cached: embedding objects are not hashable, so they cannot be lru_cache keys.
    The collection is created first if it is missing.

    Args:
        settings_obj: Settings object (falls back to the default settings if falsy).
        collection_name: Collection name. If None, uses settings_obj.collection_name.
        dense_embeddings: Dense embeddings instance.
        sparse_embeddings: Sparse embeddings instance for hybrid search.
        url, api_key, location: Optional overrides for the Qdrant connection.
    """
    try:
        _settings = settings_obj or settings
        client = get_qdrant_client(_settings, url, api_key, location)
        name = collection_name or _settings.collection_name
        ensure_collection(client, _settings, name)

        return QdrantVectorStore(
            client=client,
            collection_name=name,
            embedding=dense_embeddings,
            sparse_embedding=sparse_embeddings,
            retrieval_mode=RetrievalMode.HYBRID,
            vector_name=DENSE_VECTOR_NAME,
            sparse_vector_name=SPARSE_VECTOR_NAME,
        )
    except Exception as e:
        raise VectorStoreInitError(
            error_code="VECTOR_STORE_INIT_FAILED",
            details=f"Failed to initialize vector store: {e}"
        ) from e
