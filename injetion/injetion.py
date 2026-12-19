import asyncio
import logging
import uuid
from functools import partial
from pathlib import Path

import aiofiles
from fastapi import UploadFile
from langchain_core.documents import Document
from langchain_core.indexing import index

from clients.vectoreclient import ensure_collection
from exception.injection_exception import InjectionError, PDFValidationError
from injetion.chunking import chunk_documents
from injetion.cleaning import run_cleaning_pipeline
from injetion.loading import load_pdf_with_tables
from injetion.job_store import JobStore
from schema.injetion import ChunkingResult, IndexingResult, IngestionResult, JobStage
from injetion.validation import validate_pdf

logger = logging.getLogger(__name__)

READ_CHUNK_SIZE = 1024 * 1024  # 1 MB


class Injetion:
    """Injection service: handles uploaded files and the ingestion pipeline.

    Upload side: extension/size checks -> save -> PDF validation -> temp-file cleanup.
    Pipeline: validate -> load -> clean -> chunk -> index into the vector store.
    """

    def __init__(self, record_manager, settings, vectorestore, client):
        self.record_manager = record_manager
        self.settings = settings
        self.vectorestore = vectorestore
        self.client = client
        self.jobs = JobStore()

    async def save_upload(self, file: UploadFile) -> Path:
        """Check, save and validate an uploaded PDF; return the saved temp path.

        The file is deleted again if anything fails, so callers only ever receive
        a path to a valid PDF.

        Raises:
            PDFValidationError: Wrong extension, file too large, or invalid PDF.
            InjectionError: The file could not be written to disk.
        """
        filename = file.filename or ""
        if not filename.lower().endswith(".pdf"):
            raise PDFValidationError("INVALID_FILE_EXTENSION", "Only .pdf files are supported")

        upload_dir = Path(self.settings.upload_dir)
        file_path = upload_dir / f"{uuid.uuid4()}.pdf"

        try:
            upload_dir.mkdir(parents=True, exist_ok=True)
            await self._write_upload(file, file_path)
            await self.validate_pdf(file_path)
        except OSError as exc:
            file_path.unlink(missing_ok=True)
            logger.exception("Failed to save upload %s", filename)
            raise InjectionError(
                error_code="FILE_SAVE_FAILED",
                details="Failed to save uploaded file"
            ) from exc
        except BaseException:
            file_path.unlink(missing_ok=True)
            raise

        self.jobs.register(file_path.stem, filename)
        return file_path

    async def ingest_upload(self, file_path: Path, source: str) -> None:
        """Background task: ingest a saved upload, then always delete the temp file."""
        try:
            await self.run_injetion(file_path, source=source)
        except Exception as exc:
            logger.exception("Ingestion failed for %s", source)
            self.jobs.fail(
                file_path.stem,
                str(getattr(exc, "details", None) or exc),
                getattr(exc, "error_code", None),
            )
        finally:
            file_path.unlink(missing_ok=True)

    async def _write_upload(self, file: UploadFile, file_path: Path) -> None:
        """Stream the upload to disk, enforcing the size limit while writing."""
        max_size = self.settings.max_pdf_size
        written = 0

        async with aiofiles.open(file_path, "wb") as buffer:
            while chunk := await file.read(READ_CHUNK_SIZE):
                written += len(chunk)
                if written > max_size:
                    raise PDFValidationError(
                        "PDF_SIZE_EXCEEDED",
                        f"PDF file size exceeds maximum allowed size ({max_size} bytes)"
                    )
                await buffer.write(chunk)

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
        job_id = doc.stem
        self.jobs.set_stage(job_id, JobStage.VALIDATING)
        await self.validate_pdf(doc)
        self.jobs.set_stage(job_id, JobStage.CHUNKING)
        chunks = await asyncio.to_thread(self._build_chunks, doc, source or doc.name)
        if not chunks:
            raise InjectionError(
                error_code="NO_CONTENT",
                details="No usable text or tables were found in the PDF"
            )

        self.jobs.set_stage(job_id, JobStage.INDEXING)
        index_result = await self.insert_document(chunks)
        self.jobs.complete(
            job_id,
            IngestionResult(
                chunking=ChunkingResult.from_chunks(chunks),
                indexing=IndexingResult.from_index(
                    index_result if isinstance(index_result, dict) else None
                ),
            ),
        )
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

    async def insert_document(self, chunks: list[Document]) -> dict | None:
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
            return await asyncio.to_thread(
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
