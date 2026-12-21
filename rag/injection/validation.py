from pathlib import Path

import aiofiles
import fitz

from exception.injection_exception import PDFValidationError


PDF_MAGIC_BYTES = {
    b"%PDF-1.0",
    b"%PDF-1.1",
    b"%PDF-1.2",
    b"%PDF-1.3",
    b"%PDF-1.4",
    b"%PDF-1.5",
    b"%PDF-1.6",
    b"%PDF-1.7",
    b"%PDF-2.0",
}


async def check_pdf_size(file_path: Path, max_size: int) -> None:
    """Raise PDFValidationError if the file is missing or larger than ``max_size`` bytes."""
    try:
        file_size = file_path.stat().st_size
    except FileNotFoundError as exc:
        raise PDFValidationError("PDF_NOT_FOUND", f"PDF file not found: {file_path.name}") from exc

    if file_size > max_size:
        raise PDFValidationError(
            "PDF_SIZE_EXCEEDED",
            f"PDF file size ({file_size} bytes) exceeds maximum allowed size ({max_size} bytes)"
        )


async def check_pdf_magic_bytes(file_path: Path) -> None:
    """Raise PDFValidationError if the file does not start with a PDF header."""
    async with aiofiles.open(file_path, "rb") as f:
        header = await f.read(8)

    if not any(header.startswith(magic) for magic in PDF_MAGIC_BYTES):
        raise PDFValidationError(
            "INVALID_PDF_MAGIC_BYTES",
            f"File does not have valid PDF magic bytes. Header: {header[:8]}"
        )


def _inspect_pdf(file_path: Path) -> tuple[int, bool]:
    """Return ``(page_count, is_encrypted)``; raises if the PDF cannot be opened.

    Opening a PDF only reads its header and page tree, so it is quick and runs
    directly on the event loop.
    """
    with fitz.open(str(file_path)) as doc:
        return len(doc), doc.is_encrypted


async def check_pdf_empty(file_path: Path) -> None:
    """Raise PDFValidationError if the PDF is unreadable or has no pages."""
    try:
        page_count, _ = _inspect_pdf(file_path)
    except Exception as exc:
        raise PDFValidationError("INVALID_PDF", f"PDF file could not be read: {file_path.name}") from exc

    if page_count == 0:
        raise PDFValidationError("PDF_EMPTY", f"PDF file has no pages: {file_path.name}")


async def check_pdf_encrypted(file_path: Path) -> None:
    """Raise PDFValidationError if the PDF is password protected."""
    try:
        _, is_encrypted = _inspect_pdf(file_path)
    except Exception:
        # Unreadable files are reported by check_pdf_empty.
        return

    if is_encrypted:
        raise PDFValidationError(
            "PDF_ENCRYPTED",
            f"PDF file is password encrypted and cannot be processed: {file_path.name}"
        )


async def validate_pdf(file_path: Path, max_size: int) -> None:
    """Run all PDF validation checks: size, magic bytes, readable/non-empty, encryption.

    Raises:
        PDFValidationError: If any validation check fails.
    """
    await check_pdf_size(file_path, max_size)
    await check_pdf_magic_bytes(file_path)
    await check_pdf_encrypted(file_path)
    await check_pdf_empty(file_path)
