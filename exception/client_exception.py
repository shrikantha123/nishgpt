class ClientInitializationError(Exception):
    """Base exception class for client initialization errors.
    
    Attributes:
        error_code (str): Code identifying the error type
        details (str): Detailed error message
        client_type (str): Type of client that failed to initialize
    """
    
    def __init__(self, error_code: str, details: str, client_type: str = None):
        self.error_code = error_code
        self.details = details
        self.client_type = client_type
        message = f"[{error_code}] {details}"
        if client_type:
            message = f"[{error_code}] {client_type}: {details}"
        super().__init__(message)


class EmbeddingClientError(ClientInitializationError):
    """Exception raised when embedding client initialization fails."""
    
    def __init__(self, error_code: str, details: str):
        super().__init__(error_code, details, "EmbeddingClient")


class RecordManagerError(ClientInitializationError):
    """Exception raised when SQL record manager initialization fails."""
    
    def __init__(self, error_code: str, details: str):
        super().__init__(error_code, details, "RecordManager")


class VectorStoreInitError(ClientInitializationError):
    """Exception raised when vector store initialization fails."""

    def __init__(self, error_code: str, details: str):
        super().__init__(error_code, details, "VectorStore")


class QdrantClientError(ClientInitializationError):
    """Exception raised when Qdrant client initialization fails."""

    def __init__(self, error_code: str, details: str):
        super().__init__(error_code, details, "QdrantClient")


class LLMClientError(ClientInitializationError):
    """Exception raised when LLM client initialization fails."""

    def __init__(self, error_code: str, details: str):
        super().__init__(error_code, details, "LLMClient")
