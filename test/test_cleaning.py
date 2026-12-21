import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from langchain_core.documents import Document
from rag.injection.cleaning import (
    remove_headers_footers,
    clean_decorative_symbols,
    fix_hyphenation,
    normalize_whitespace,
    filter_empty_documents,
    run_cleaning_pipeline,
)
from exception.injection_exception import DocumentCleaningError
from settings import Settings


def test_remove_headers_footers():
    """Test removing headers and footers from documents."""
    doc = Document(
        page_content="Page 1 of 10\nSome content\nPage 2\nMore content\r\n",
        metadata={"source": "test.pdf"}
    )
    result = remove_headers_footers([doc])
    
    assert len(result) == 1
    assert "Page 1 of 10" not in result[0].page_content
    assert "Page 2" not in result[0].page_content
    assert "Some content" in result[0].page_content
    assert "\r\n" not in result[0].page_content

    


def test_remove_headers_footers_custom_patterns():
    """Test removing headers with custom patterns."""
    doc = Document(
        page_content="CONFIDENTIAL\nContent here\nFooter text",
        metadata={"source": "test.pdf"}
    )
    result = remove_headers_footers([doc], patterns=[r"CONFIDENTIAL", r"Footer"])
    
    assert len(result) == 1
    assert "CONFIDENTIAL" not in result[0].page_content
    assert "Footer" not in result[0].page_content


def test_clean_decorative_symbols():
    """Test cleaning decorative symbols."""
    doc = Document(
        page_content="■ Item 1\n▪ Item 2\n• Item 3\nSome ❤ content 😂",
        metadata={"source": "test.pdf"}
    )
    result = clean_decorative_symbols([doc])
    
    assert len(result) == 1
    assert result[0].page_content.startswith("- Item 1")
    assert "❤" not in result[0].page_content

    print("result:",result[0].page_content)


def test_fix_hyphenation():
    """Test fixing hyphenated words across lines."""
    doc = Document(
        page_content="some-\nword\ncontin-\nued",
        metadata={"source": "test.pdf"}
    )
    result = fix_hyphenation([doc])
    
    assert len(result) == 1
    assert "someword" in result[0].page_content
    assert "continued" in result[0].page_content


def test_normalize_whitespace():
    """Test normalizing whitespace."""
    doc = Document(
        page_content="Line 1\n\n\n  Line 2\n    Line 3",
        metadata={"source": "test.pdf"}
    )
    result = normalize_whitespace([doc])
    
    assert len(result) == 1
    assert "\n  " not in result[0].page_content


def test_filter_empty_documents():
    """Test filtering empty documents."""
    docs = [
        Document(page_content="This is long enough content", metadata={"source": "test.pdf"}),
        Document(page_content="   ", metadata={"source": "test.pdf"}),
        Document(page_content="Short", metadata={"source": "test.pdf"}),
    ]
    config = Settings(min_char_length=10)
    result = filter_empty_documents(docs, config=config)

    assert len(result) == 1
    assert "This is long enough content" in result[0].page_content



def test_filter_empty_documents_custom_min_length():
    """Test filtering with custom minimum length."""
    docs = [
        Document(page_content="Long content here", metadata={"source": "test.pdf"}),
        Document(page_content="Short", metadata={"source": "test.pdf"}),
    ]
    config = Settings(min_char_length=5)
    result = filter_empty_documents(docs, config=config)

    assert len(result) == 2


def test_run_cleaning_pipeline():
    """Test the full cleaning pipeline."""
    doc = Document(
        page_content="Page 1 of 5\n■ Item 1\nsome-\nword\n\nMore content\nPage 2",
        metadata={"source": "test.pdf"}
    )
    result = run_cleaning_pipeline([doc])
    
    assert len(result) == 1
    assert "Page 1 of 5" not in result[0].page_content
    assert "someword" in result[0].page_content


def test_run_cleaning_pipeline_empty_input():
    """Test pipeline with empty input."""
    result = run_cleaning_pipeline([])
    assert result == []


def test_document_cleaning_error_invalid_regex():
    """Test that invalid regex raises DocumentCleaningError."""
    doc = Document(page_content="Test content", metadata={"source": "test.pdf"})
    
    with pytest.raises(DocumentCleaningError) as exc_info:
        remove_headers_footers([doc], patterns=["[invalid("])
    
    assert exc_info.value.error_code == "INVALID_REGEX"