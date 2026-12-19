class InjectionError(Exception):
    """Base exception class for injection module errors.
    
    Attributes:
        error_code (str): Code identifying the error type
        details (str): Detailed error message
    """
    
    def __init__(self, error_code: str, details: str):
        self.error_code = error_code
        self.details = details
        super().__init__(f"[{error_code}] {details}")


class ChunkingError(InjectionError):
    """Exception raised when chunking operations fail."""
    
    def __init__(self, error_code: str, details: str):
        super().__init__(error_code, details)


class PDFLoaderError(InjectionError):
    """Exception raised when PDF loading operations fail."""
    
    def __init__(self, error_code: str, details: str):
        super().__init__(error_code, details)


class DocumentCleaningError(InjectionError):
    """Exception raised when document cleaning operations fail."""
    
    def __init__(self, error_code: str, details: str):
        super().__init__(error_code, details)


class PDFValidationError(InjectionError):
    """Exception raised when PDF validation fails."""
    
    def __init__(self, error_code: str, details: str):
        super().__init__(error_code, details)
