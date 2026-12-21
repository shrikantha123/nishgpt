from langchain_qdrant import QdrantVectorStore
from langchain_core.language_models import BaseLanguageModel
from langchain_core.tools import BaseTool
from langchain_core.messages import BaseMessage
import json
import logging
from typing import Optional, TYPE_CHECKING
from settings import settings

logger = logging.getLogger(__name__)
from rag.retrieval.retrieval import retrieve
from rag.retrieval.reranker import rerank_documents
from rag.generation.generator import generate_response, format_history, format_context
from rag.generation.prompt import get_rag_prompt
from exception.retrival_exception import SearchError

if TYPE_CHECKING:
    from langchain_community.document_compressors.jina_rerank import JinaRerank


def _extract_media(tool_outputs: list[str]) -> tuple[list[str], list[dict]]:
    """Collect image URLs and audio items from the JSON payloads of media tools."""
    images: list[str] = []
    audios: list[dict] = []
    for raw in tool_outputs:
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        images.extend(payload.get("images") or [])
        audios.extend(payload.get("audios") or [])
    return images, audios


class ChatSession:
    """In-memory chat session storage."""
    
    def __init__(self):
        self.sessions: dict[str, list[dict]] = {}
    
    def get_history(self, session_id: str) -> list[dict]:
        """Get conversation history for a session."""
        return self.sessions.get(session_id, [])
    
    def add_message(self, session_id: str, role: str, content: str):
        """Add a message to the session history."""
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        self.sessions[session_id].append({"role": role, "content": content})
    
    def clear_session(self, session_id: str):
        """Clear conversation history for a session."""
        if session_id in self.sessions:
            del self.sessions[session_id]


class Orchestrator:
    """Orchestrates the RAG pipeline for chatbot responses."""
    
    def __init__(
        self,
        vectorstore: QdrantVectorStore,
        llm: BaseLanguageModel,
        reranker: Optional["JinaRerank"] = None,
        tools: Optional[list[BaseTool]] = None
    ):
        self.vectorstore = vectorstore
        self.llm = llm
        self.reranker = reranker
        self.tools = tools or []
        self.chat_db = ChatSession()
    
    async def run_chatbot(
        self,
        query: str,
        session_id: str = "default",
        system_prompt: Optional[str] = None,
        use_reranking: bool = True,
        history: Optional[list] = None
    ) -> dict:
        """Run the chatbot to generate a response for the user query.
        
        Args:
            query: The user's query
            session_id: Session identifier for conversation history
            system_prompt: Optional custom system prompt
            use_reranking: Whether to use reranking
            history: Conversation history sent by the client. When given it is used
                instead of the server-side session store.
            
        Returns:
            Dict containing response and metadata
            
        Raises:
            SearchError: If any step in the pipeline fails
        """
        try:
            # Get conversation history
            use_client_history = history is not None
            if not use_client_history:
                history = self.chat_db.get_history(session_id)
            formatted_history = format_history(history)
            
            # Retrieve documents
            documents = await retrieve(query, self.vectorstore)
            
            # Rerank if enabled and reranker is available (optional: fall back on failure)
            if use_reranking and self.reranker:
                try:
                    documents = await rerank_documents(query, documents, self.reranker)
                except SearchError as exc:
                    logger.warning("Reranking skipped due to error: %s", exc.details)
            
            # Format context
            context = format_context(documents)
            
            # Get prompt template
            prompt = get_rag_prompt(system_prompt)
            
            # Generate response
            generation = await generate_response(
                prompt=prompt,
                llm=self.llm,
                query=query,
                context=context,
                history=formatted_history,
                tools=self.tools if self.tools else None
            )
            
            # Store user message and response in history
            response = generation.content
            if not use_client_history:
                self.chat_db.add_message(session_id, "user", query)
                self.chat_db.add_message(session_id, "assistant", response)

            images, audios = _extract_media(generation.tool_outputs)

            return {
                "response": response,
                "images": images,
                "audios": audios,
                "sources": [doc.metadata for doc in documents if hasattr(doc, 'metadata')],
                "document_count": len(documents)
            }
            
        except SearchError:
            raise
        except Exception as e:
            logger.exception("Chat pipeline failed")
            raise SearchError("ORCHESTRATION_FAILED", f"Failed to run chatbot: {str(e)}")
    
    def clear_session(self, session_id: str):
        """Clear conversation history for a session."""
        self.chat_db.clear_session(session_id)
