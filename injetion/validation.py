from pathlib import Path
import asyncio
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
    """Check if PDF file size exceeds maximum allowed size.
    
    Args:
        file_path: Path to the PDF file
        max_size: Maximum allowed file size in bytes
        
    Raises:
        PDFValidationError: If file size exceeds max_size
    """
    file_size = file_path.stat().st_size
    if file_size > max_size:
        raise PDFValidationError(
            "PDF_SIZE_EXCEEDED",
            f"PDF file size ({file_size} bytes) exceeds maximum allowed size ({max_size} bytes)"
        )


async def check_pdf_magic_bytes(file_path: Path) -> None:
    """Check if file has valid PDF magic bytes.
    
    Args:
        file_path: Path to the PDF file
        
    Raises:
        PDFValidationError: If file does not have valid PDF magic bytes
    """
    async with aiofiles.open(file_path, "rb") as f:
        header = await f.read(8)
    
    valid_magic = any(header.startswith(magic) for magic in PDF_MAGIC_BYTES)
    if not valid_magic:
        raise PDFValidationError(
            "INVALID_PDF_MAGIC_BYTES",
            f"File does not have valid PDF magic bytes. Header: {header[:8]}"
        )


async def check_pdf_empty(file_path: Path) -> None:
    """Check if PDF file is empty or has no pages.
    
    Args:
        file_path: Path to the PDF file
        
    Raises:
        PDFValidationError: If PDF is empty or has no pages
    """
    def _check_empty():
        try:
            doc = fitz.open(str(file_path))
            page_count = len(doc)
            doc.close()
            return page_count == 0
        except Exception:
            return True
    
    is_empty = await asyncio.to_thread(_check_empty)
    
    if is_empty:
        raise PDFValidationError(
            "PDF_EMPTY",
            f"PDF file is empty or has no pages: {file_path}"
        )


async def check_pdf_encrypted(file_path: Path) -> None:
    """Check if PDF file is password encrypted.
    
    Args:
        file_path: Path to the PDF file
        
    Raises:
        PDFValidationError: If PDF is password encrypted
    """
    def _check_encrypted():
        try:
            doc = fitz.open(str(file_path))
            is_encrypted = doc.is_encrypted
            doc.close()
            return is_encrypted
        except Exception:
            return False
    
    is_encrypted = await asyncio.to_thread(_check_encrypted)
    
    if is_encrypted:
        raise PDFValidationError(
            "PDF_ENCRYPTED",
            f"PDF file is password encrypted and cannot be processed: {file_path}"
        )


async def validate_pdf(file_path: Path, max_size: int) -> None:
    """Perform comprehensive PDF validation.
    
    This function runs all validation checks:
    1. File size check
    2. Magic bytes check
    3. Empty file check
    4. Encryption check
    
    Args:
        file_path: Path to the PDF file
        max_size: Maximum allowed file size in bytes
        
    Raises:
        PDFValidationError: If any validation check fails
    """
    await check_pdf_size(file_path, max_size)
    await check_pdf_magic_bytes(file_path)
    await check_pdf_empty(file_path)
    await check_pdf_encrypted(file_path)
