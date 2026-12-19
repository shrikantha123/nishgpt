from functools import lru_cache
from langchain_groq import ChatGroq
from langchain_core.language_models.chat_models import BaseChatModel
from settings import Settings, settings
from exception.client_exception import LLMClientError


@lru_cache(maxsize=10)
def get_llm_client(
    settings_obj: Settings,
    model: str | None = None,
    api_key: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None
) -> BaseChatModel:
    """Get cached Groq LLM client.

    Args:
        model: The Groq model to use. If None, uses settings_obj.llm_model.
        api_key: Groq API key. If None, uses settings_obj.groq_api_key.
        temperature: Sampling temperature. If None, uses settings_obj.temperature.
        max_tokens: Maximum tokens to generate. If None, uses settings_obj.max_tokens.
        settings_obj: Settings object. If None, uses default settings.

    Returns:
        Cached BaseChatModel instance.
    """
    try:
        _settings = settings_obj or settings
        return ChatGroq(
            model=model or _settings.llm_model,
            groq_api_key=api_key or _settings.groq_api_key,
            temperature=temperature if temperature is not None else _settings.temperature,
            max_tokens=max_tokens if max_tokens is not None else _settings.max_tokens,
        )
    except Exception as e:
        raise LLMClientError(
            error_code="LLM_CLIENT_INIT_FAILED",
            details=f"Failed to initialize LLM client: {e}"
        ) from e
