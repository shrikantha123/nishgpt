from fastapi import Depends
from langchain_core.tools import BaseTool
from typing import Optional, TYPE_CHECKING
from settings import settings
from clients.llm_client import get_llm_client
from clients.reranker import get_reranker
from service.orchestrator import Orchestrator

if TYPE_CHECKING:
    from langchain_community.document_compressors.jina_rerank import JinaRerank


def get_orchestrator(
    vectorstore,
    reranker: Optional["JinaRerank"] = None,
    tools: Optional[list[BaseTool]] = None
) -> Orchestrator:
    """Get an orchestrator instance for the request.
    
    Args:
        vectorstore: The vector store instance (from app state)
        reranker: Optional reranker instance
        tools: Optional list of tools
        
    Returns:
        Orchestrator instance
    """
    llm = get_llm_client(settings)
    
    if reranker is None and settings.jina_api_key:
        try:
            reranker = get_reranker(settings)
        except Exception:
            # Reranker optional, continue without it
            pass
    
    return Orchestrator(
        vectorstore=vectorstore,
        llm=llm,
        reranker=reranker,
        tools=tools
    )
