from rag.injection.chunking import chunk_structured_text, prepare_table_documents, filter_table_pages, chunk_documents
from rag.injection.loading import load_pdf_with_pypdfloader, load_pdf_with_tables
from settings import Settings, settings
import pytest
from pathlib import Path

PDF_PATH = str(Path(__file__).resolve().parent.parent / "doc" / "nishmitha_knowledge_base.pdf")


def test_extract_text():
    """Test text extraction from PDF."""
    documents = load_pdf_with_pypdfloader(PDF_PATH)

    assert len(documents) > 0, "Documents should be loaded"
    assert all(len(doc.page_content) > 0 for doc in documents), "All documents should have content"
    assert all(doc.metadata.get("source") for doc in documents), "All documents should have source metadata"

    print(f"Loaded {len(documents)} text documents")


def test_extract_tables():
    """Test table extraction from PDF."""
    from rag.injection.loading import extract_tables_with_fitz
    table_docs = extract_tables_with_fitz(PDF_PATH)

    assert len(table_docs) > 0, "Tables should be extracted"
    assert all(len(doc.page_content) > 0 for doc in table_docs), "All tables should have content"
    assert all(doc.metadata.get("content_type") == "table" for doc in table_docs), "All docs should be marked as tables"

    print(f"Extracted {len(table_docs)} tables")
    for i, table in enumerate(table_docs):
        print(f"Table {i+1} (Page {table.metadata['page']}): {len(table.page_content)} chars")


def test_filter_table_pages():
    """Test filtering out pages that contain tables."""
    text_docs, table_docs = load_pdf_with_tables(PDF_PATH)

    filtered_text_docs = filter_table_pages(text_docs, table_docs)

    # Get page numbers with tables
    table_pages = {doc.metadata.get("page") for doc in table_docs}
    filtered_pages = {doc.metadata.get("page") for doc in filtered_text_docs}

    # Filtered docs should not include any table pages
    assert len(filtered_text_docs) < len(text_docs), "Some pages should be filtered out"
    assert table_pages.isdisjoint(filtered_pages), "No table pages should remain in filtered text docs"

    print(f"Original text docs: {len(text_docs)}, Filtered: {len(filtered_text_docs)}")
    print(f"Table pages removed: {table_pages}")


def test_chunk_structured_text():
    """Test chunking of structured text with Q&A splitter."""
    documents = load_pdf_with_pypdfloader(PDF_PATH)
    chunks = chunk_structured_text(documents, settings)

    assert len(chunks) > 0, "Chunks should be generated"
    assert all(len(chunk.page_content) > 0 for chunk in chunks), "All chunks should have content"
    assert all(chunk.metadata.get("type") == "text" for chunk in chunks), "All chunks should be type 'text'"
    assert all(chunk.metadata.get("chunk_id") for chunk in chunks), "All chunks should have chunk_id"
    assert all(chunk.metadata.get("char_count") for chunk in chunks), "All chunks should have char_count"

    print(f"Generated {len(chunks)} text chunks")
    for num,chunk in enumerate(chunks):
        print("=" * 50)
        print(f"Chunk {num+1}")
        print(chunk.page_content)
        print("=" * 50)


def test_prepare_table_documents():
    """Test table document preparation (keeps tables whole)."""
    from rag.injection.loading import extract_tables_with_fitz
    table_docs = extract_tables_with_fitz(PDF_PATH)
    prepared_tables = prepare_table_documents(table_docs)

    assert len(prepared_tables) == len(table_docs), "Table count should match"
    assert all(doc.metadata.get("type") == "table" for doc in prepared_tables), "All should be type 'table'"
    assert all(doc.metadata.get("row_count") for doc in prepared_tables), "All should have row_count"

    print(f"Prepared {len(prepared_tables)} table documents")


def test_chunk_documents_all():
    """Test complete chunking pipeline: load, filter, chunk text & tables, combine."""
    text_docs, table_docs = load_pdf_with_tables(PDF_PATH)
    all_chunks = chunk_documents(text_docs, table_docs, settings)

    assert len(all_chunks) > 0, "Chunks should be generated"

    # Verify we have both text and table chunks
    text_chunks = [c for c in all_chunks if c.metadata.get("type") == "text"]
    table_chunks = [c for c in all_chunks if c.metadata.get("type") == "table"]

    assert len(text_chunks) > 0, "Should have text chunks"
    assert len(table_chunks) > 0, "Should have table chunks"

    # Verify no duplication (filtered pages removed)
    original_pages = {doc.metadata.get("page") for doc in text_docs}
    chunk_pages = {chunk.metadata.get("page") for chunk in text_chunks if chunk.metadata.get("page")}
    table_pages = {doc.metadata.get("page") for doc in table_docs}

    # Table pages should not be in text chunks
    assert table_pages.isdisjoint(chunk_pages), "Table pages should not appear in text chunks"

    print(f"Total chunks: {len(all_chunks)}")
    print(f"Text chunks: {len(text_chunks)}")
    print(f"Table chunks: {len(table_chunks)}")

    # Print sample chunks
    for num,chunk in enumerate(all_chunks):
        print("=" * 50)
        print(f"Chunk {num+1} ({chunk.metadata.get('type')}):")
        print(chunk.page_content)
        print("=" * 50)

def test_table_pages_match_text_pages_zero_indexed():
    """Table and text pages must use the same indexing so the right pages are filtered."""
    text_docs, table_docs = load_pdf_with_tables(PDF_PATH)
    kept = filter_table_pages(text_docs, table_docs)

    table_pages = {d.metadata["page"] for d in table_docs}
    removed = {d.metadata["page"] for d in text_docs} - {d.metadata["page"] for d in kept}

    assert removed == table_pages


def test_chunk_ids_are_stable_across_runs():
    """Same PDF -> same chunks and metadata, so the record manager can dedupe."""
    first = chunk_documents(*load_pdf_with_tables(PDF_PATH), settings)
    second = chunk_documents(*load_pdf_with_tables(PDF_PATH), settings)

    assert [c.metadata for c in first] == [c.metadata for c in second]


def test_numbered_items_are_split_on_regex_separator():
    from langchain_core.documents import Document

    text = "A" * 30 + "\n1. " + "B" * 30
    chunks = chunk_structured_text(
        [Document(page_content=text, metadata={"source": "s", "page": 0})],
        Settings(chunk_size=40, chunk_overlap=0),
    )

    assert [c.page_content for c in chunks] == ["A" * 30, "1. " + "B" * 30]
