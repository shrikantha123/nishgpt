from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging
from pathlib import Path
import os

from settings import settings
from rag.injection.injection import Injetion
from clients.embedding import get_dense_embedding_client, get_sparse_embedding_client
from clients.sql_recordmanger import get_sql_record_manager
from clients.vectoreclient import get_qdrant_client, get_vector_store
from router.injetion import router as injection_router
from router.frontend import router as frontend_router
from router.chat import router as chat_router
from exception.exception_handler import register_exception_handlers
from fastapi.staticfiles import StaticFiles

# Without this, INFO logs are dropped and never show up in Render.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events."""
    # Startup: Initialize injection service
    print("Starting up...")

    # Create upload directory if it doesn't exist
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)

    # Create static/audio directory if it doesn't exist
    audio_dir = settings.base_dir / settings.audio_dir
    audio_dir.mkdir(parents=True, exist_ok=True)

    # Create static/thumbnails directory if it doesn't exist
    thumbnail_dir = settings.base_dir / settings.thumbnail_dir
    thumbnail_dir.mkdir(parents=True, exist_ok=True)

    # Initialize clients
    dense_embeddings = get_dense_embedding_client(settings)
    sparse_embeddings = get_sparse_embedding_client(settings)
    record_manager = get_sql_record_manager(settings)
    qdrant_client = get_qdrant_client(settings)
    # get_vector_store creates the collection if it does not exist yet.
    vector_store = get_vector_store(
        settings,
        dense_embeddings=dense_embeddings,
        sparse_embeddings=sparse_embeddings
    )

    # Create injection service instance
    injection_service = Injetion(
        record_manager=record_manager,
        settings=settings,
        vectorestore=vector_store,
        client=qdrant_client
    )

    # Store injection service and clients in app state for dependency injection and cleanup
    app.state.injetion = injection_service
    app.state.qdrant_client = qdrant_client
    app.state.record_manager = record_manager
    app.state.vectorstore = vector_store

    print("Injection service initialized successfully")
    # Yielded state is exposed as request.state, which get_injetion reads.
    yield {"injetion": injection_service}

    # Shutdown: Cleanup resources
    print("Shutting down...")
    try:
        # Close Qdrant client connection
        if hasattr(app.state, 'qdrant_client') and app.state.qdrant_client:
            app.state.qdrant_client.close()
            print("Qdrant client closed successfully")

        # Cleanup record manager engine if it has a dispose method
        if hasattr(app.state, 'record_manager') and app.state.record_manager:
            if hasattr(app.state.record_manager, 'engine'):
                app.state.record_manager.engine.dispose()
                print("Record manager engine disposed successfully")

        print("Cleanup completed successfully")
    except Exception as e:
        print(f"Error during shutdown cleanup: {e}")


# Create FastAPI app with lifespan
app = FastAPI(
    title="NishGPT API",
    description="Document processing and injection API",
    version="1.0.0",
    lifespan=lifespan
)

# Register exception handlers
register_exception_handlers(app)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins (and then enable credentials)
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(injection_router, prefix="/api/v1")
app.include_router(chat_router, prefix="/api/v1")
app.include_router(frontend_router)

app.mount(
    "/static",
    StaticFiles(directory=settings.base_dir / "static"),
    name="static",
)


@app.get("/")
async def root():
    """Root endpoint."""
    return {"message": "NishGPT API is running", "version": "1.0.0"}


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}

app.mount("/injest_ui", StaticFiles(directory="frontend",html=True), name="app")
app.mount("/site", StaticFiles(directory=settings.base_dir / "site", html=True), name="site")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
