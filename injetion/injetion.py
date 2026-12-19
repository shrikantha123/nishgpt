import asyncio
import logging
from functools import partial
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.indexing import index

from clients.vectoreclient import ensure_collection
from exception.injection_exception import InjectionError
from injetion.chunking import chunk_documents
from injetion.cleaning import run_cleaning_pipeline
from injetion.loading import load_pdf_with_tables
from injetion.validation import validate_pdf

logger = logging.getLogger(__name__)


class Injetion:
    """Ingestion pipeline: validate -> load -> clean -> chunk -> index into the vector store."""

    def __init__(self, record_manager, settings, vectorestore, client):
        self.record_manager = record_manager
        self.settings = settings
        self.vectorestore = vectorestore
        self.client = client

    async def run_injetion(self, doc: Path, source: str | None = None) -> int:
        """Ingest a PDF end to end.

        Args:
            doc: Path to the PDF on disk.
            source: Stable name stored as the ``source`` metadata (e.g. the original
                file name). The record manager uses it to replace older versions of
                the same document. Defaults to the file name.

        Returns:
            Number of chunks indexed.

        Raises:
            PDFValidationError: If the PDF is invalid.
            InjectionError: If the PDF has no usable content or indexing fails.
        """
        await self.validate_pdf(doc)
        chunks = await asyncio.to_thread(self._build_chunks, doc, source or doc.name)
        if not chunks:
            raise InjectionError(
                error_code="NO_CONTENT",
                details="No usable text or tables were found in the PDF"
            )

        await self.insert_document(chunks)
        logger.info("Indexed %d chunks from %s", len(chunks), source or doc.name)
        return len(chunks)

    async def validate_pdf(self, doc: Path) -> None:
        await validate_pdf(doc, self.settings.max_pdf_size)

    def _build_chunks(self, doc: Path, source: str) -> list[Document]:
        """Blocking CPU/IO work: load, clean text, and chunk text + tables."""
        text_docs, table_docs = load_pdf_with_tables(str(doc))
        for item in (*text_docs, *table_docs):
            item.metadata["source"] = source

        # Only text is cleaned; whitespace normalisation would flatten Markdown tables.
        cleaned_text_docs = run_cleaning_pipeline(text_docs, config=self.settings)
        return chunk_documents(cleaned_text_docs, table_docs, self.settings)

    async def insert_document(self, chunks: list[Document]) -> None:
        """Insert chunks into the vector store with incremental indexing.

        Args:
            chunks: Documents to insert; each must carry a ``source`` metadata field.

        Raises:
            InjectionError: If insertion fails.
        """
        try:
            # Single quick call: fine to run directly on the event loop.
            ensure_collection(self.client, self.settings)
            # Embedding + DB writes are slow and blocking, so keep them off the loop.
            await asyncio.to_thread(
                partial(
                    index,
                    chunks,
                    self.record_manager,
                    self.vectorestore,
                    cleanup="incremental",
                    source_id_key="source",
                )
            )
        except InjectionError:
            raise
        except Exception as exc:
            raise InjectionError(
                error_code="DOCUMENT_INSERTION_FAILED",
                details=f"Failed to insert document: {exc}"
            ) from exc
