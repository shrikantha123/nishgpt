from fastapi import APIRouter, Depends, Request
from schema.chat import ChatRequest, ChatResponse
from service.orchestrator import Orchestrator
from exception.retrival_exception import SearchError
from dependency.chat_dependencies import get_orchestrator

router = APIRouter(tags=["Chat"])


async def get_orchestrator_from_request(request: Request) -> Orchestrator:
    """Dependency to get orchestrator from app state."""
    # Assuming vectorstore is stored in app.state.vectorstore
    vectorstore = request.app.state.vectorstore
    return get_orchestrator(vectorstore=vectorstore)


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    orchestrator: Orchestrator = Depends(get_orchestrator_from_request)
) -> ChatResponse:
    """Chat endpoint that delegates to the orchestrator.
    
    Args:
        request: Chat request with message, history, and optional system prompt
        orchestrator: Orchestrator instance from dependency injection
        
    Returns:
        ChatResponse with the generated response
    """
    result = await orchestrator.run_chatbot(
        query=request.message,
        session_id="default",  # Can be enhanced to use user/session ID
        system_prompt=request.system,
        use_reranking=True
    )
    
    return ChatResponse(
        content=result["response"],
        images=[],
        audios=[]
    )
