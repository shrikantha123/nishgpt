from settings import settings
from exception.client_exception import ClientInitializationError
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_jina import JinaRerank


def get_reranker(settings_settings: settings) -> "JinaRerank":
    """Get Jina reranker instance.
    
    Args:
        settings_settings: Settings instance
        
    Returns:
        JinaRerank instance
        
    Raises:
        ClientInitializationError: If reranker initialization fails
    """
    try:
        from langchain_jina import JinaRerank
        return JinaRerank(
            model=settings_settings.reranking_model,
            api_key=settings_settings.jina_api_key,
            top_n=settings_settings.top_n_rerank
        )
    except ImportError as e:
        raise ClientInitializationError("RERANKER_NOT_AVAILABLE", f"langchain_jina not installed: {str(e)}", "Reranker")
    except Exception as e:
        raise ClientInitializationError("RERANKER_INIT_FAILED", f"Failed to initialize Jina Reranker: {str(e)}", "Reranker")
       
