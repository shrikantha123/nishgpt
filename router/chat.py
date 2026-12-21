from fastapi import APIRouter, Depends, Request
from schema.chat import AudioItem, ChatRequest, ChatResponse
from service.orchestrator import Orchestrator
from exception.retrival_exception import SearchError
from dependency.chat_dependencies import get_orchestrator
from tools.image_tool import show_images
from tools.audio_tool import show_audios

router = APIRouter(tags=["Chat"])


async def get_orchestrator_from_request(request: Request) -> Orchestrator:
    """Dependency to get orchestrator from app state."""
    vectorstore = request.app.state.vectorstore
    return get_orchestrator(vectorstore=vectorstore, tools=[show_images, show_audios])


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
        system_prompt=request.system,
        use_reranking=True,
        history=request.history,  # the client owns the conversation state
    )
    
    return ChatResponse(
        content=result["response"],
        images=result.get("images", []),
        audios=[AudioItem(**a) for a in result.get("audios", [])],
    )
