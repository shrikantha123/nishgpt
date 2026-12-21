from typing import TYPE_CHECKING

from exception.client_exception import ClientInitializationError
from settings import Settings

if TYPE_CHECKING:
    from langchain_community.document_compressors.jina_rerank import JinaRerank


def get_reranker(settings_obj: Settings) -> "JinaRerank":
    """Get Jina reranker instance.

    Args:
        settings_obj: Settings instance

    Returns:
        JinaRerank instance

    Raises:
        ClientInitializationError: If reranker initialization fails
    """
    try:
        from langchain_community.document_compressors.jina_rerank import JinaRerank
        return JinaRerank(
            model=settings_obj.reranking_model,
            jina_api_key=settings_obj.jina_api_key,
            top_n=settings_obj.top_n_rerank,
        )
    except ImportError as e:
        raise ClientInitializationError("RERANKER_NOT_AVAILABLE", f"Jina reranker not available: {str(e)}", "Reranker")
    except Exception as e:
        raise ClientInitializationError("RERANKER_INIT_FAILED", f"Failed to initialize Jina Reranker: {str(e)}", "Reranker")
