from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
import fitz
from exception.injection_exception import PDFLoaderError


def load_pdf_with_pypdfloader(file_path: str) -> list[Document]:
    """Load PDF document using langchain PyPDFLoader.
    
    Args:
        file_path: Path to the PDF file
        
    Returns:
        List of Document objects containing text content
        
    Raises:
        PDFLoaderError: If PDF loading fails
    """
    try:
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        return documents
    except FileNotFoundError as exc:
        raise PDFLoaderError("FILE_NOT_FOUND", f"PDF file not found: {file_path}") from exc
    except Exception as exc:
        raise PDFLoaderError("LOAD_PDF_FAILED", f"Failed to load PDF with PyPDFLoader: {exc}") from exc


def extract_tables_with_fitz(file_path: str) -> list[Document]:
    """Extract tables as Markdown LangChain Documents using fitz (PyMuPDF).

    The ``page`` metadata is 0-indexed, matching PyPDFLoader, so table pages and
    text pages can be compared directly.
    """
    try:
        table_docs = []

        with fitz.open(file_path) as doc:
            for page_num in range(len(doc)):
                page = doc[page_num]
                tables_found = page.find_tables()

                for table_idx, table in enumerate(tables_found):
                    md_table = table.to_markdown().strip()
                    if md_table:
                        table_docs.append(
                            Document(
                                page_content=md_table,
                                metadata={
                                    "source": file_path,
                                    "page": page_num,
                                    "content_type": "table",
                                    "table_index": table_idx,
                                },
                            )
                        )

        return table_docs

    except FileNotFoundError as exc:
        raise PDFLoaderError("FILE_NOT_FOUND", f"PDF file not found: {file_path}") from exc
    except Exception as exc:
        raise PDFLoaderError("TABLE_EXTRACTION_FAILED", f"Failed to extract tables with fitz: {exc}") from exc


def load_pdf_with_tables(file_path: str) -> tuple[list[Document], list[Document]]:
    """Load PDF text and extract Markdown table Documents in one call."""
    text_docs = load_pdf_with_pypdfloader(file_path)
    table_docs = extract_tables_with_fitz(file_path)
    return text_docs, table_docs
