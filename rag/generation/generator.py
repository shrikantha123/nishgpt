from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import BaseTool
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from exception.retrival_exception import SearchError


logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """LLM answer plus the raw output of every tool that was called."""
    content: str
    tool_outputs: list[str] = field(default_factory=list)


async def generate_response(
    prompt: ChatPromptTemplate,
    llm: BaseLanguageModel,
    query: str,
    context: str,
    history: list[BaseMessage],
    tools: list[BaseTool] | None = None,
    max_tool_rounds: int = 4
) -> GenerationResult:
    """Generate a response using the LLM with optional tool calling.

    Args:
        prompt: The prompt template to use
        llm: The language model instance
        query: The user's query
        context: The retrieved context from RAG
        history: Conversation history
        tools: Optional list of tools for the LLM to use
        max_tool_rounds: Maximum number of tool calling rounds

    Returns:
        GenerationResult with the final text and any tool outputs

    Raises:
        SearchError: If generation fails
    """
    started = time.perf_counter()
    logger.info("Generation started (context_chars=%d, history_messages=%d)", len(context), len(history))
    try:
        llm_with_tools = llm.bind_tools(tools) if tools else llm
        tools_by_name = {t.name: t for t in (tools or [])}

        formatted_prompt = await prompt.ainvoke({
            "query": query,
            "context": context,
            "history": history
        })
        # Keep the whole conversation (system + history + question) in the
        # message list so follow-up LLM calls after a tool run still see it.
        messages: list[BaseMessage] = list(formatted_prompt.to_messages())
        tool_outputs: list[str] = []

        response = await llm_with_tools.ainvoke(messages)

        for _ in range(max_tool_rounds):
            tool_calls = getattr(response, "tool_calls", None)
            if not tools or not tool_calls:
                break

            messages.append(response)
            for call in tool_calls:
                tool = tools_by_name.get(call["name"])
                if tool is None:
                    logger.warning("LLM asked for an unknown tool: %s", call["name"])
                    messages.append(ToolMessage(
                        content=f"Tool {call['name']} not found",
                        tool_call_id=call["id"],
                    ))
                    continue
                logger.info("Calling tool %s", call["name"])
                tool_message = await tool.ainvoke(call)  # returns a ToolMessage
                messages.append(tool_message)
                tool_outputs.append(str(tool_message.content))

            response = await llm_with_tools.ainvoke(messages)

        if not response.content:
            logger.warning("LLM returned an empty reply")
        logger.info("Generation finished in %.2fs (tools_used=%d)", time.perf_counter() - started, len(tool_outputs))
        return GenerationResult(
            content=response.content if hasattr(response, "content") else str(response),
            tool_outputs=tool_outputs,
        )

    except Exception as e:
        logger.exception("Generation (LLM or tool) failed after %.2fs", time.perf_counter() - started)
        raise SearchError("GENERATION_FAILED", f"Failed to generate response: {str(e)}")


def format_history(history: list) -> list[BaseMessage]:
    """Format conversation history to LangChain messages.
    
    Args:
        history: List of message dicts or ChatMessage objects with 'role' and 'content'
        
    Returns:
        List of LangChain BaseMessage objects
    """
    messages = []
    for item in history:
        # Handle both dict and object (Pydantic model)
        if hasattr(item, 'role'):
            role = item.role
            content = item.content
        else:
            role = item.get("role")
            content = item.get("content", "")
            
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def format_context(documents: list) -> str:
    """Format retrieved documents into a context string.
    
    Args:
        documents: List of retrieved documents
        
    Returns:
        Formatted context string
    """
    if not documents:
        return "No relevant documents found."
    
    context_parts = []
    for i, doc in enumerate(documents, 1):
        content = doc.page_content if hasattr(doc, 'page_content') else str(doc)
        metadata = getattr(doc, 'metadata', None) or {}
        details = [f"type: {metadata.get('type') or metadata.get('content_type') or 'text'}"]
        if metadata.get("page") is not None:
            details.append(f"page: {metadata['page'] + 1}")  # stored 0-indexed
        if metadata.get("source"):
            details.append(f"source: {Path(str(metadata['source'])).name}")
        context_parts.append(f"Note {i}\nMetadata: {', '.join(details)}\nContent:\n{content}")
    
    return "\n\n".join(context_parts)
