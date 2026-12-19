from functools import lru_cache
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.embeddings import Embeddings
from settings import Settings, settings
from exception.client_exception import EmbeddingClientError


@lru_cache(maxsize=10)
def get_dense_embedding_client(
    settings_obj: Settings,
    model: str | None = None,
    api_key: str | None = None
) -> Embeddings:
    """Get cached Google Generative AI dense embeddings client.

    Args:
        model: The Google embedding model to use. If None, uses settings_obj.dense_embedding_model.
        api_key: Google API key. If None, uses settings_obj.google_api_key.
        settings_obj: Settings object. If None, uses default settings.

    Returns:
        Cached Embeddings instance.
    """
    try:
        _settings = settings_obj or settings
        return GoogleGenerativeAIEmbeddings(
            model=model or _settings.dense_embedding_model,
            google_api_key=api_key or _settings.google_api_key,
        )
    except Exception as e:
        raise EmbeddingClientError(
            error_code="DENSE_EMBEDDING_INIT_FAILED",
            details=f"Failed to initialize dense embedding client: {e}"
        ) from e


@lru_cache(maxsize=10)
def get_sparse_embedding_client(
    settings_obj: Settings,
    model: str | None = None
):
    """Get cached BM25 sparse embeddings client.

    Args:
        model: The sparse embedding model name. If None, uses settings_obj.sparse_embedding_model.
        settings_obj: Settings object. If None, uses default settings.

    Returns:
        Note: Sparse embedding requires documents at initialization.
        This function is a placeholder for sparse embedding setup.
    """
    try:
        # Sparse embedding requires documents, so this is a placeholder
        # In practice, you would create the retriever with documents
        return None
    except Exception as e:
        raise EmbeddingClientError(
            error_code="SPARSE_EMBEDDING_INIT_FAILED",
            details=f"Failed to initialize sparse embedding client: {e}"
        ) from e
