import logging
import time

from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from settings import settings
from exception.retrival_exception import SearchError, VectorStoreError

logger = logging.getLogger(__name__)


async def retrieve(query: str, vectorstore: QdrantVectorStore) -> list[Document]:
    """Retrieve relevant documents from the vector store based on the query.
    
    Args:
        query: The search query
        vectorstore: The Qdrant vector store instance
        
    Returns:
        List of retrieved documents
        
    Raises:
        VectorStoreError: If vector store operations fail
        SearchError: If search operations fail
    """
    started = time.perf_counter()
    logger.info("Retrieval started (top_k=%d, query_chars=%d)", settings.top_k, len(query))
    try:
        retriever = vectorstore.as_retriever(search_kwargs={"k": settings.top_k})
        docs = await retriever.ainvoke(query)
        
        if docs is None:
            raise SearchError("EMPTY_RESULTS", "No documents retrieved from vector store")
            
        logger.info("Retrieval found %d chunks in %.2fs", len(docs), time.perf_counter() - started)
        if not docs:
            logger.warning("Retrieval returned no chunks; is the knowledge base indexed?")
        return docs
        
    except SearchError:
        raise
    except Exception as e:
        logger.exception("Retrieval (embedding or Qdrant) failed after %.2fs", time.perf_counter() - started)
        raise VectorStoreError("RETRIEVAL_FAILED", f"Failed to retrieve documents: {str(e)}")
