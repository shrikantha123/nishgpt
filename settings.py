from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Main configuration settings for document processing.

    Values can be overridden with ``NISHGPT_<FIELD>`` environment variables
    or a ``.env`` file.
    """

    model_config = SettingsConfigDict(
        env_prefix="NISHGPT_",
        env_file=".env",
        extra="ignore",
        frozen=True,
    )

    # Chunking settings
    chunk_size: int = Field(default=700, description="Size of text chunks")
    chunk_overlap: int = Field(default=90, description="Overlap between chunks")

    # Document filtering
    min_char_length: int = Field(default=30, description="Minimum character length for documents")
    max_pdf_size: int = Field(default=50 * 1024 * 1024, description="Maximum PDF file size in bytes (default: 50MB)")

    # Embedding settings
    google_api_key: str | None = Field(default=None, description="Google API key for embeddings")
    dense_embedding_model: str = Field(default="models/embedding-001", description="Dense embedding model name")
    dense_vector_size: int = Field(default=768, description="Dimension of the dense embedding vectors")
    sparse_embedding_model: str = Field(default="Qdrant/bm25", description="Sparse (fastembed) embedding model name")

    # LLM settings
    groq_api_key: str | None = Field(default=None, description="Groq API key for LLM")
    llm_model: str = Field(default="llama3-70b-8192", description="LLM model name")
    temperature: float = Field(default=0.7, description="LLM sampling temperature")
    max_tokens: int | None = Field(default=None, description="Maximum tokens for LLM generation")

    # VectorDB settings
    qdrant_url: str | None = Field(default=None, description="Qdrant server URL")
    qdrant_api_key: str | None = Field(default=None, description="Qdrant API key")
    qdrant_location: str | None = Field(default=None, description="Qdrant location")
    collection_name: str = Field(default="documents", description="Qdrant collection name")

    # SQL Record Manager settings
    db_uri: str = Field(default="sqlite:///record_manager_cache.sql", description="Database URI for record manager")
    namespace: str = Field(default="nishgpt/docs", description="Namespace for record manager")

    # Upload settings
    upload_dir: str = Field(default="uploads", description="Directory for uploaded files")


# Default settings instance
settings = Settings()
