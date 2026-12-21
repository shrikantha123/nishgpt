import asyncio
import logging
from weakref import WeakKeyDictionary
from langchain_core.documents import Document
from typing import TYPE_CHECKING
from exception.retrival_exception import SearchError

if TYPE_CHECKING:
    from langchain_community.document_compressors.jina_rerank import JinaRerank

logger = logging.getLogger(__name__)
_MAX_CONCURRENT_RERANKS = 2
_LOOP_SEMAPHORES: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = WeakKeyDictionary()


def _get_rerank_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _LOOP_SEMAPHORES.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(_MAX_CONCURRENT_RERANKS)
        _LOOP_SEMAPHORES[loop] = sem
    return sem


async def rerank_documents(query: str, documents: list[Document], reranker: "JinaRerank") -> list[Document]:
    """Rerank documents using Jina reranker.
    
    Args:
        query: The original query
        documents: List of documents to rerank
        reranker: JinaRerank instance
        
    Returns:
        List of reranked documents
        
    Raises:
        SearchError: If reranking fails
    """
    try:
        if not documents:
            return []
            
        async with _get_rerank_semaphore():
            ranked_docs = await reranker.acompress_documents(query=query, documents=documents)
        logger.info("Reranking kept %d of %d chunks", len(ranked_docs), len(documents))
        return ranked_docs
        
    except Exception as e:
        logger.exception("Reranking failed")
        raise SearchError("RERANK_FAILED", f"Failed to rerank documents: {str(e)}")
