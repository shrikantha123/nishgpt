from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

DEFAULT_SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided context.
Use the retrieved documents to answer the user's question. If the context doesn't contain the answer,
say that you don't have enough information to answer accurately.
If the user asks to see pictures or to hear songs, use the matching tool instead of describing them."""

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", DEFAULT_SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{query}"),
    ("system", "Context: {context}")
])


def get_rag_prompt(system_prompt: str | None = None) -> ChatPromptTemplate:
    """Get the RAG prompt template.

    Args:
        system_prompt: Optional custom system prompt

    Returns:
        ChatPromptTemplate for RAG
    """
    if system_prompt:
        # SystemMessage is used as-is (not parsed as a template), so a custom
        # prompt containing "{" or "}" cannot break formatting.
        return ChatPromptTemplate.from_messages([
            SystemMessage(content=system_prompt),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{query}"),
            ("system", "Context: {context}")
        ])
    return RAG_PROMPT
