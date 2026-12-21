
import pytest
import fitz

from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from rag.injection.injection import Injetion
from rag.injection.validation import (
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
from settings import Settings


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

    from pypdf import PdfWriter  # PyMuPDF refuses to save a zero-page PDF

    pdf_path = tmp_path / "empty.pdf"
    with open(pdf_path, "wb") as f:
        PdfWriter().write(f)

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
def injection_dependencies(tmp_path):
    """Create mocked dependencies and injection instance."""

    record_manager = Mock()

    settings = Settings(
        collection_name="test_collection",
        max_pdf_size=1000,
        upload_dir=str(tmp_path / "uploads"),
    )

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

    # autospec makes the test fail if the call does not match index()'s real signature
    with patch("rag.injection.injection.ensure_collection") as mock_ensure, \
         patch("rag.injection.injection.index", autospec=True) as mock_index:

        await injection.insert_document(chunks)

        mock_ensure.assert_called_once_with(
            injection_dependencies["client"], injection_dependencies["settings"]
        )
        mock_index.assert_called_once_with(
            chunks,
            injection_dependencies["record_manager"],
            injection_dependencies["vectorstore"],
            cleanup="incremental",
            source_id_key="source",
        )


@pytest.mark.asyncio
async def test_insert_document_failure(injection_dependencies, chunks):

    injection = injection_dependencies["injection"]

    with patch(
        "rag.injection.injection.ensure_collection",
        side_effect=Exception("Connection failed"),
    ):
        with pytest.raises(InjectionError) as exc:
            await injection.insert_document(chunks)

    assert exc.value.error_code == "DOCUMENT_INSERTION_FAILED"


# ==================================================
# FULL PIPELINE
# ==================================================

@pytest.mark.asyncio
async def test_run_injetion_indexes_chunks(injection_dependencies, tmp_path):

    injection = injection_dependencies["injection"]

    pdf_path = tmp_path / "text.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "NishGPT knowledge base. " * 5)
    doc.save(pdf_path)
    doc.close()

    with patch.object(injection, "insert_document") as mock_insert:
        count = await injection.run_injetion(pdf_path, source="kb.pdf")

    mock_insert.assert_awaited_once()
    inserted = mock_insert.call_args.args[0]
    assert count == len(inserted) > 0
    assert all(c.metadata["source"] == "kb.pdf" for c in inserted)


@pytest.mark.asyncio
async def test_run_injetion_no_content(injection_dependencies, pdf_file):

    injection = injection_dependencies["injection"]

    with pytest.raises(InjectionError) as exc:
        await injection.run_injetion(pdf_file)

    assert exc.value.error_code == "NO_CONTENT"


@pytest.mark.asyncio
async def test_validate_pdf_encrypted(encrypted_pdf):

    with pytest.raises(PDFValidationError) as exc:
        await validate_pdf(encrypted_pdf, max_size=10_000)

    assert exc.value.error_code == "PDF_ENCRYPTED"


@pytest.mark.asyncio
async def test_validate_pdf_corrupt(tmp_path):

    pdf_path = tmp_path / "corrupt.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\ngarbage")

    with pytest.raises(PDFValidationError) as exc:
        await validate_pdf(pdf_path, max_size=10_000)

    assert exc.value.error_code == "INVALID_PDF"


@pytest.mark.asyncio
async def test_validate_pdf_missing_file(tmp_path):

    with pytest.raises(PDFValidationError) as exc:
        await validate_pdf(tmp_path / "missing.pdf", max_size=10_000)

    assert exc.value.error_code == "PDF_NOT_FOUND"


# ==================================================
# UPLOAD HANDLING
# ==================================================

def make_upload(content: bytes, filename: str = "doc.pdf"):
    import io
    from fastapi import UploadFile

    return UploadFile(file=io.BytesIO(content), filename=filename)


def saved_files(injection):
    return list(Path(injection.settings.upload_dir).glob("*.pdf"))


@pytest.mark.asyncio
async def test_save_upload_success(injection_dependencies, pdf_file):

    injection = injection_dependencies["injection"]

    path = await injection.save_upload(make_upload(pdf_file.read_bytes()))

    assert path.exists()
    assert path.suffix == ".pdf"
    assert path.parent == Path(injection.settings.upload_dir)


@pytest.mark.asyncio
async def test_save_upload_rejects_wrong_extension(injection_dependencies, pdf_file):

    injection = injection_dependencies["injection"]

    with pytest.raises(PDFValidationError) as exc:
        await injection.save_upload(make_upload(pdf_file.read_bytes(), "notes.txt"))

    assert exc.value.error_code == "INVALID_FILE_EXTENSION"
    assert saved_files(injection) == []


@pytest.mark.asyncio
async def test_save_upload_rejects_oversized_file_and_cleans_up(injection_dependencies):

    injection = injection_dependencies["injection"]  # max_pdf_size = 1000

    with pytest.raises(PDFValidationError) as exc:
        await injection.save_upload(make_upload(b"%PDF-1.4" + b"x" * 2000))

    assert exc.value.error_code == "PDF_SIZE_EXCEEDED"
    assert saved_files(injection) == []


@pytest.mark.asyncio
async def test_save_upload_invalid_pdf_is_deleted(injection_dependencies):

    injection = injection_dependencies["injection"]

    with pytest.raises(PDFValidationError) as exc:
        await injection.save_upload(make_upload(b"NOT_A_PDF"))

    assert exc.value.error_code == "INVALID_PDF_MAGIC_BYTES"
    assert saved_files(injection) == []


@pytest.mark.asyncio
async def test_save_upload_disk_failure(injection_dependencies, pdf_file):

    injection = injection_dependencies["injection"]

    with patch("rag.injection.injection.aiofiles.open", side_effect=IOError("disk full")):
        with pytest.raises(InjectionError) as exc:
            await injection.save_upload(make_upload(pdf_file.read_bytes()))

    assert exc.value.error_code == "FILE_SAVE_FAILED"
    assert saved_files(injection) == []


@pytest.mark.asyncio
async def test_ingest_upload_runs_pipeline_and_deletes_file(injection_dependencies, pdf_file):

    injection = injection_dependencies["injection"]
    path = await injection.save_upload(make_upload(pdf_file.read_bytes()))

    with patch.object(injection, "run_injetion") as mock_run:
        await injection.ingest_upload(path, "doc.pdf")

    mock_run.assert_awaited_once_with(path, source="doc.pdf")
    assert not path.exists()


@pytest.mark.asyncio
async def test_ingest_upload_deletes_file_when_ingestion_fails(injection_dependencies, pdf_file):

    injection = injection_dependencies["injection"]
    path = await injection.save_upload(make_upload(pdf_file.read_bytes()))

    with patch.object(injection, "run_injetion", side_effect=InjectionError("X", "boom")):
        await injection.ingest_upload(path, "doc.pdf")  # error is logged, not raised

    assert not path.exists()
