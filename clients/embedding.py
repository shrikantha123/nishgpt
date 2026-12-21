from functools import lru_cache
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.embeddings import Embeddings
from langchain_qdrant import FastEmbedSparse
from settings import Settings, settings
from exception.client_exception import EmbeddingClientError
import os
from dotenv import load_dotenv
load_dotenv()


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
            google_api_key=api_key or _settings.google_api_key or os.getenv("google_api_key"),
            output_dimensionality=_settings.dense_vector_size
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
    """Get cached fastembed sparse (BM25) embeddings client.

    Args:
        settings_obj: Settings object (falls back to the default settings if falsy).
        model: Sparse model name. If None, uses settings_obj.sparse_embedding_model.

    Returns:
        FastEmbedSparse instance usable for Qdrant hybrid search.
    """
    try:
        _settings = settings_obj or settings
        return FastEmbedSparse(model_name=model or _settings.sparse_embedding_model)
    except Exception as e:
        raise EmbeddingClientError(
            error_code="SPARSE_EMBEDDING_INIT_FAILED",
            details=f"Failed to initialize sparse embedding client: {e}"
        ) from e
