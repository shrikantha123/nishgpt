from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.tools import BaseTool
from langchain_core.runnables import RunnableConfig
from typing import Callable
from exception.retrival_exception import SearchError


async def generate_response(
    prompt: ChatPromptTemplate,
    llm: BaseLanguageModel,
    query: str,
    context: str,
    history: list[BaseMessage],
    tools: list[BaseTool] | None = None,
    max_tool_rounds: int = 4
) -> str:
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
        The generated response text
        
    Raises:
        SearchError: If generation fails
    """
    try:
        messages = []
        
        # Build messages from prompt
        if tools:
            llm_with_tools = llm.bind_tools(tools)
        else:
            llm_with_tools = llm
            
        # Format the prompt with context and history
        formatted_prompt = await prompt.ainvoke({
            "query": query,
            "context": context,
            "history": history
        })
        
        response = await llm_with_tools.ainvoke(formatted_prompt)
        
        # Handle tool calls if present
        if tools and response.tool_calls:
            messages.append(response)
            for _ in range(max_tool_rounds):
                if not response.tool_calls:
                    break
                    
                for call in response.tool_calls:
                    tool_name = call["name"]
                    tool_args = call["args"]
                    
                    # Find and execute the tool
                    tool = next((t for t in tools if t.name == tool_name), None)
                    if tool:
                        tool_result = await tool.ainvoke(tool_args)
                        messages.append(tool_result)
                    else:
                        messages.append(f"Tool {tool_name} not found")
                
                # Get next response
                response = await llm_with_tools.ainvoke(messages)
                messages.append(response)
        
        return response.content if hasattr(response, 'content') else str(response)
        
    except Exception as e:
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
        context_parts.append(f"Document {i}:\n{content}")
    
    return "\n\n".join(context_parts)
