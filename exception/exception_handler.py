import logging

from fastapi import Request, status
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

from exception.client_exception import (
    ClientInitializationError,
    EmbeddingClientError,
    RecordManagerError,
    VectorStoreInitError,
    QdrantClientError,
    LLMClientError
)
from exception.injection_exception import (
    InjectionError,
    ChunkingError,
    PDFLoaderError,
    DocumentCleaningError,
    PDFValidationError
)
from exception.retrival_exception import RetrievalError


# Mapping of exception types to HTTP status codes
EXCEPTION_STATUS_CODES = {
    ClientInitializationError: status.HTTP_500_INTERNAL_SERVER_ERROR,
    EmbeddingClientError: status.HTTP_500_INTERNAL_SERVER_ERROR,
    RecordManagerError: status.HTTP_500_INTERNAL_SERVER_ERROR,
    VectorStoreInitError: status.HTTP_500_INTERNAL_SERVER_ERROR,
    QdrantClientError: status.HTTP_500_INTERNAL_SERVER_ERROR,
    LLMClientError: status.HTTP_500_INTERNAL_SERVER_ERROR,
    InjectionError: status.HTTP_500_INTERNAL_SERVER_ERROR,
    ChunkingError: status.HTTP_500_INTERNAL_SERVER_ERROR,
    PDFLoaderError: status.HTTP_400_BAD_REQUEST,
    DocumentCleaningError: status.HTTP_500_INTERNAL_SERVER_ERROR,
    PDFValidationError: status.HTTP_400_BAD_REQUEST,
    RetrievalError: status.HTTP_500_INTERNAL_SERVER_ERROR,
}


def get_exception_status_code(exception: Exception) -> int:
    """Get the appropriate HTTP status code for an exception type.

    Args:
        exception: The exception instance

    Returns:
        HTTP status code
    """
    # Walk the MRO so the most specific class wins (PDFLoaderError before InjectionError).
    for exc_type in type(exception).__mro__:
        if exc_type in EXCEPTION_STATUS_CODES:
            return EXCEPTION_STATUS_CODES[exc_type]
    return status.HTTP_500_INTERNAL_SERVER_ERROR


async def client_initialization_exception_handler(request: Request, exc: ClientInitializationError):
    """Handle client initialization errors."""
    return JSONResponse(
        status_code=get_exception_status_code(exc),
        content={
            "error": exc.error_code,
            "message": exc.details,
            "client_type": exc.client_type,
            "type": exc.__class__.__name__
        }
    )


async def injection_exception_handler(request: Request, exc: InjectionError):
    """Handle injection errors."""
    return JSONResponse(
        status_code=get_exception_status_code(exc),
        content={
            "error": exc.error_code,
            "message": exc.details,
            "type": exc.__class__.__name__
        }
    )


async def retrieval_exception_handler(request: Request, exc: RetrievalError):
    """Handle retrieval errors."""
    logger.error("Retrieval/generation error %s: %s", exc.error_code, exc.details)
    return JSONResponse(
        status_code=get_exception_status_code(exc),
        content={
            "error": exc.error_code,
            "message": exc.details,
            "type": exc.__class__.__name__
        }
    )


async def generic_exception_handler(request: Request, exc: Exception):
    """Handle generic uncaught exceptions without leaking internal details."""
    logger.exception("Unhandled exception", exc_info=exc)
    return JSONResponse(
        status_code=get_exception_status_code(exc),
        content={
            "error": "INTERNAL_SERVER_ERROR",
            "message": "An unexpected error occurred.",
            "type": exc.__class__.__name__
        }
    )


def register_exception_handlers(app):
    """Register all exception handlers with the FastAPI app.

    Args:
        app: FastAPI application instance
    """
    app.add_exception_handler(ClientInitializationError, client_initialization_exception_handler)
    app.add_exception_handler(InjectionError, injection_exception_handler)
    app.add_exception_handler(RetrievalError, retrieval_exception_handler)
    app.add_exception_handler(Exception, generic_exception_handler)
