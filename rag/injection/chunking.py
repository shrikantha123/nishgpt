import uuid
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from exception.injection_exception import ChunkingError
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from settings import Settings, settings


# Regex separators, tried in order: numbered items (Q&A), paragraphs, lines, sentences, words.
TEXT_SEPARATORS = [r"\n\d+\.\s+", r"\n\n", r"\n", r"\. ", r" ", ""]


def _stable_chunk_id(metadata: dict, text: str) -> str:
    """Deterministic chunk id from source, page and content (same input -> same id)."""
    key = f"{metadata.get('source')}|{metadata.get('page')}|{text}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def enrich_metadata(
    document: Document,
    doc_type: str,
    **additional_metadata
) -> Document:
    """Enrich document metadata with type and additional fields.

    Args:
        document: Document object to enrich
        doc_type: Type of document ("text" or "table")
        **additional_metadata: Additional metadata fields to add

    Returns:
        Document with enriched metadata
    """
    document.metadata = {
        **document.metadata,
        "type": doc_type,
        **additional_metadata
    }
    return document


def chunk_structured_text(
    documents: list[Document],
    config: Settings = None
) -> list[Document]:
    """Split text documents into enriched chunks.

    Uses RecursiveCharacterTextSplitter with numbered-item (Q&A) aware separators.
    Attaches type, chunk_id, chunk_index, char_count and word_count. Metadata is
    deterministic so re-ingesting the same file produces identical record hashes.
    """
    if config is None:
        config = settings
    chunk_size = config.chunk_size
    chunk_overlap = config.chunk_overlap

    if chunk_size <= chunk_overlap:
        raise ChunkingError(
            reason="chunk_size must be strictly greater than chunk_overlap.",
            error_code="INVALID_CHUNK_CONFIG",
            details={"chunk_size": chunk_size, "chunk_overlap": chunk_overlap},
        )

    if not documents:
        return []

    try:
        recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=TEXT_SEPARATORS,
            is_separator_regex=True,
            keep_separator="start",
        )

        raw_chunks = recursive_splitter.split_documents(documents)

        enriched_chunks = []
        for idx, chunk in enumerate(raw_chunks):
            text = chunk.page_content.strip()
            if not text:
                continue

            enriched_chunks.append(
                enrich_metadata(
                    Document(page_content=text, metadata=dict(chunk.metadata)),
                    "text",
                    chunk_id=_stable_chunk_id(chunk.metadata, text),
                    chunk_index=idx,
                    char_count=len(text),
                    word_count=len(text.split()),
                )
            )

        return enriched_chunks
    except ChunkingError:
        raise
    except Exception as exc:
        raise ChunkingError(
            reason=f"Failed while chunking structured text: {exc}",
            error_code="TEXT_CHUNKING_FAILED",
            details={
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "original_error": str(exc),
            },
        ) from exc


def filter_table_pages(text_docs: list[Document], table_docs: list[Document]) -> list[Document]:
    """Removes text documents from pages that have tables (to avoid duplication)."""
    if not table_docs:
        return text_docs
    
    # Get page numbers that have tables
    table_pages = {doc.metadata.get("page") for doc in table_docs}
    
    # Filter out text docs from those pages
    filtered_docs = [
        doc for doc in text_docs 
        if doc.metadata.get("page") not in table_pages
    ]
    
    return filtered_docs


def chunk_documents(
    text_docs: list[Document],
    table_docs: list[Document],
    config: Settings = None
) -> list[Document]:
    """Orchestrates chunking for both text and table documents.

    Args:
        text_docs: Text documents from PDF
        table_docs: Table documents extracted from PDF
        config: Settings configuration

    Returns:
        Combined list of chunked documents (text + tables)
    """
    if config is None:
        config = settings

    # Filter out pages with tables from text chunking to avoid duplication
    filtered_text_docs = filter_table_pages(text_docs, table_docs)

    # Chunk tables (keep them whole)
    table_chunks = prepare_table_documents(table_docs)

    # Chunk text with Q&A-aware splitting
    text_chunks = chunk_structured_text(filtered_text_docs, config)

    # Combine and return
    return table_chunks + text_chunks


def prepare_table_documents(documents: list[Document]) -> list[Document]:
    """Keeps each extracted Markdown table whole and enriches it with standard metadata."""
    if not documents:
        return []

    try:
        enriched_tables = []

        for idx, doc in enumerate(documents):
            table_text = doc.page_content.strip()
            if not table_text:
                continue

            # Estimate row count (total lines minus header and separator line)
            lines = [line for line in table_text.splitlines() if line.strip()]
            row_count = max(0, len(lines) - 2)

            enriched_tables.append(
                enrich_metadata(
                    Document(page_content=table_text, metadata=dict(doc.metadata)),
                    "table",
                    chunk_id=_stable_chunk_id(doc.metadata, table_text),
                    chunk_index=idx,
                    char_count=len(table_text),
                    word_count=len(table_text.split()),
                    row_count=row_count,
                )
            )

        return enriched_tables
    except Exception as exc:
        raise ChunkingError(
            reason=f"Failed while preparing whole table documents: {exc}",
            error_code="TABLE_PREPARATION_FAILED",
            details={"original_error": str(exc)},
        ) from exc
