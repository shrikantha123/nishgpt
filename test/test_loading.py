import pytest
import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rag.injection.loading import load_pdf_with_pypdfloader, extract_tables_with_fitz, load_pdf_with_tables


PDF_PATH = str(Path(__file__).resolve().parent.parent / "doc" / "nishmitha_knowledge_base.pdf")


def test_load_pdf_with_pypdfloader():
    """Test loading PDF with PyPDFLoader."""
    documents = load_pdf_with_pypdfloader(PDF_PATH)
    
    assert isinstance(documents, list), "Should return a list of documents"
    assert len(documents) > 0, "Should load at least one document"
    assert hasattr(documents[0], 'page_content'), "Document should have page_content"
    assert hasattr(documents[0], 'metadata'), "Document should have metadata"
    assert len(documents[0].page_content) > 0, "Document content should not be empty"


def test_extract_tables_with_fitz():
    """Test extracting tables with fitz."""
    tables = extract_tables_with_fitz(PDF_PATH)
    
    assert isinstance(tables, list), "Should return a list of tables"
    assert all(hasattr(table, 'page_content') for table in tables), "Each table should have page_content"
    assert all(hasattr(table, 'metadata') for table in tables), "Each table should have metadata"
    assert all('page' in table.metadata for table in tables), "Each table should have page number in metadata"

    


def test_load_pdf_with_tables():
    """Test loading PDF with both text and tables."""
    text_docs, tables = load_pdf_with_tables(PDF_PATH)
    
    assert isinstance(text_docs, list), "text_docs should be a list"
    assert isinstance(tables, list), "tables should be a list"
    assert len(text_docs) > 0, "Should load at least one text document"
    assert all(hasattr(doc, 'page_content') for doc in text_docs), "Text docs should have page_content"
   