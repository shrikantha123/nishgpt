class RetrievalError(Exception):
    """Base exception class for retrieval module errors.
    
    Attributes:
        error_code (str): Code identifying the error type
        details (str): Detailed error message
    """
    
    def __init__(self, error_code: str, details: str):
        self.error_code = error_code
        self.details = details
        super().__init__(f"[{error_code}] {details}")


class VectorStoreError(RetrievalError):
    """Exception raised when vector store operations fail."""
    
    def __init__(self, error_code: str, details: str):
        super().__init__(error_code, details)


class EmbeddingError(RetrievalError):
    """Exception raised when embedding operations fail."""
    
    def __init__(self, error_code: str, details: str):
        super().__init__(error_code, details)


class SearchError(RetrievalError):
    """Exception raised when search/retrieval operations fail."""
    
    def __init__(self, error_code: str, details: str):
        super().__init__(error_code, details)
