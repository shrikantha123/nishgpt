
import pytest
import fitz

from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from injetion.injetion import Injetion
from injetion.validation import (
    check_pdf_size,
    check_pdf_magic_bytes,
    check_pdf_empty,
    check_pdf_encrypted,
    validate_pdf,
)
from exception.injection_exception import (
    PDFValidationError,
    InjectionError,
)


# ==================================================
# FIXTURES
# ==================================================

@pytest.fixture
def pdf_file(tmp_path):
    """Create a valid, unencrypted PDF."""

    pdf_path = tmp_path / "test.pdf"

    doc = fitz.open()
    doc.new_page()
    doc.save(pdf_path)
    doc.close()

    return pdf_path


@pytest.fixture
def empty_pdf(tmp_path):
    """Create a valid PDF without pages."""

    pdf_path = tmp_path / "empty.pdf"

    doc = fitz.open()
    doc.save(pdf_path)
    doc.close()

    return pdf_path


@pytest.fixture
def encrypted_pdf(tmp_path):
    """Create a password-protected PDF."""

    pdf_path = tmp_path / "encrypted.pdf"

    doc = fitz.open()
    doc.new_page()

    doc.save(
        pdf_path,
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123",
    )
    doc.close()

    return pdf_path


@pytest.fixture
def injection_dependencies():
    """Create mocked dependencies and injection instance."""

    record_manager = Mock()

    settings = Mock()
    settings.collection_name = "test_collection"
    settings.max_pdf_size = 1000

    vectorstore = Mock()
    client = Mock()

    injection = Injetion(
        record_manager,
        settings,
        vectorstore,
        client,
    )

    return {
        "injection": injection,
        "record_manager": record_manager,
        "settings": settings,
        "vectorstore": vectorstore,
        "client": client,
    }


@pytest.fixture
def chunks():
    """Create sample LangChain documents."""

    return [
        Document(
            page_content="Test content",
            metadata={"source": "test"},
        )
    ]


# ==================================================
# PDF SIZE VALIDATION
# ==================================================

@pytest.mark.asyncio
async def test_check_pdf_size_valid(pdf_file):

    await check_pdf_size(pdf_file, max_size=1000)


@pytest.mark.asyncio
async def test_check_pdf_size_exceeded(tmp_path):

    pdf_path = tmp_path / "large.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n" + b"x" * 1000)

    with pytest.raises(PDFValidationError) as exc:

        await check_pdf_size(pdf_path, max_size=100)

    assert exc.value.error_code == "PDF_SIZE_EXCEEDED"


# ==================================================
# PDF MAGIC BYTE VALIDATION
# ==================================================

@pytest.mark.asyncio
async def test_check_pdf_magic_bytes_valid(pdf_file):

    await check_pdf_magic_bytes(pdf_file)


@pytest.mark.asyncio
async def test_check_pdf_magic_bytes_invalid(tmp_path):

    pdf_path = tmp_path / "invalid.pdf"
    pdf_path.write_bytes(b"NOT_A_PDF")

    with pytest.raises(PDFValidationError) as exc:

        await check_pdf_magic_bytes(pdf_path)

    assert exc.value.error_code == "INVALID_PDF_MAGIC_BYTES"


# ==================================================
# PDF EMPTY VALIDATION
# ==================================================

@pytest.mark.asyncio
async def test_check_pdf_empty_valid(pdf_file):

    await check_pdf_empty(pdf_file)


@pytest.mark.asyncio
async def test_check_pdf_empty_file(empty_pdf):

    with pytest.raises(PDFValidationError) as exc:

        await check_pdf_empty(empty_pdf)

    assert exc.value.error_code == "PDF_EMPTY"


# ==================================================
# PDF ENCRYPTION VALIDATION
# ==================================================

@pytest.mark.asyncio
async def test_check_pdf_encrypted_valid(pdf_file):

    await check_pdf_encrypted(pdf_file)


@pytest.mark.asyncio
async def test_check_pdf_encrypted_failure(encrypted_pdf):

    with pytest.raises(PDFValidationError):

        await check_pdf_encrypted(encrypted_pdf)


# ==================================================
# COMPREHENSIVE PDF VALIDATION
# ==================================================

@pytest.mark.asyncio
async def test_validate_pdf_comprehensive(pdf_file):

    await validate_pdf(pdf_file, max_size=1000)


@pytest.mark.asyncio
async def test_validate_pdf_size_failure(tmp_path):

    pdf_path = tmp_path / "large.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n" + b"x" * 1000)

    with pytest.raises(PDFValidationError) as exc:

        await validate_pdf(pdf_path, max_size=100)

    assert exc.value.error_code == "PDF_SIZE_EXCEEDED"


# ==================================================
# INJECTION INITIALIZATION
# ==================================================

def test_injection_initialization(injection_dependencies):

    injection = injection_dependencies["injection"]

    assert injection.record_manager is injection_dependencies["record_manager"]
    assert injection.settings is injection_dependencies["settings"]
    assert injection.vectorestore is injection_dependencies["vectorstore"]
    assert injection.client is injection_dependencies["client"]


# ==================================================
# INJECTION PDF VALIDATION
# ==================================================

@pytest.mark.asyncio
async def test_validate_pdf_method(injection_dependencies, pdf_file):

    injection = injection_dependencies["injection"]

    await injection.validate_pdf(pdf_file)


# ==================================================
# DOCUMENT INSERTION
# ==================================================

@pytest.mark.asyncio
async def test_insert_document_success(injection_dependencies, chunks):

    injection = injection_dependencies["injection"]
    client = injection_dependencies["client"]

    client.get_collection.return_value = True

    with patch("injetion.injetion.index") as mock_index:

        await injection.insert_document(chunks)

        mock_index.assert_called_once()


@pytest.mark.asyncio
async def test_insert_document_creates_collection(
    injection_dependencies,
    chunks,
):

    injection = injection_dependencies["injection"]
    client = injection_dependencies["client"]

    client.get_collection.return_value = False

    with patch("injetion.injetion.index") as mock_index:

        await injection.insert_document(chunks)

        client.create_collection.assert_called_once()
        mock_index.assert_called_once()


@pytest.mark.asyncio
async def test_insert_document_failure(injection_dependencies, chunks):

    injection = injection_dependencies["injection"]
    client = injection_dependencies["client"]

    client.get_collection.side_effect = Exception("Connection failed")

    with pytest.raises(InjectionError) as exc:

        await injection.insert_document(chunks)

    assert exc.value.error_code == "DOCUMENT_INSERTION_FAILED"
