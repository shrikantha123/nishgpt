from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from settings import settings
from exception.retrival_exception import SearchError, VectorStoreError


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
    try:
        retriever = vectorstore.as_retriever(search_kwargs={"k": settings.top_k})
        docs = await retriever.ainvoke(query)
        
        if docs is None:
            raise SearchError("EMPTY_RESULTS", "No documents retrieved from vector store")
            
        return docs
        
    except SearchError:
        raise
    except Exception as e:
        raise VectorStoreError("RETRIEVAL_FAILED", f"Failed to retrieve documents: {str(e)}")
