from langchain_core.documents import Document
from typing import TYPE_CHECKING
from exception.retrival_exception import SearchError

if TYPE_CHECKING:
    from langchain_community.document_compressors.jina_rerank import JinaRerank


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
            
        ranked_docs = await reranker.acompress_documents(query=query, documents=documents)
        return ranked_docs
        
    except Exception as e:
        raise SearchError("RERANK_FAILED", f"Failed to rerank documents: {str(e)}")
