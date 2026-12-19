import re
from langchain_core.documents import Document
from exception.injection_exception import DocumentCleaningError
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from settings import Settings, settings


def remove_headers_footers(
    documents: list[Document],
    patterns: list[str] | None = None
) -> list[Document]:
    """Step 1: Strips repeating headers, footers, and standalone page numbers."""
    default_patterns = [
        r"Page\s+\d+\s+of\s+\d+",
        r"^\s*Page\s+\d+\s*$",
        r"^\s*\d+\s*$",
    ]
    active_patterns = patterns if patterns is not None else default_patterns
    cleaned_docs = []

    try:
        for doc in documents:
            text = doc.page_content.replace("\r\n", "\n").replace("\r", "\n")
            for pattern in active_patterns:
                text = re.sub(pattern, "", text, flags=re.IGNORECASE | re.MULTILINE)

            cleaned_docs.append(Document(page_content=text, metadata=doc.metadata.copy()))
        return cleaned_docs
    except re.error as exc:
        raise DocumentCleaningError("INVALID_REGEX", f"Invalid regex pattern in header/footer removal: {exc}") from exc
    except Exception as exc:
        raise DocumentCleaningError("HEADER_FOOTER_FAILED", f"Failed during header/footer removal: {exc}") from exc


def clean_decorative_symbols(documents: list[Document]) -> list[Document]:
    """Step 2: Converts bullet symbols to Markdown dashes and strips decorative noise."""
    cleaned_docs = []

    try:
        for doc in documents:
            text = doc.page_content
            text = re.sub(r"^\s*[■▪•◆❖]\s*", "- ", text, flags=re.MULTILINE)
            text = re.sub(r"(?<!\w)[■▪❤★☆✦❖]+(?!\w)", "", text)
            text = re.sub(r"^[\s\-=_*]{4,}$", "", text, flags=re.MULTILINE)

            cleaned_docs.append(Document(page_content=text, metadata=doc.metadata.copy()))
        return cleaned_docs
    except Exception as exc:
        raise DocumentCleaningError("SYMBOL_CLEANING_FAILED", f"Failed while cleaning decorative symbols: {exc}") from exc


def fix_hyphenation(documents: list[Document]) -> list[Document]:
    """Step 3: Rejoins words split across lines."""
    cleaned_docs = []

    try:
        for doc in documents:
            text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", doc.page_content)
            cleaned_docs.append(Document(page_content=text, metadata=doc.metadata.copy()))
        return cleaned_docs
    except Exception as exc:
        raise DocumentCleaningError("HYPHENATION_FAILED", f"Failed during de-hyphenation: {exc}") from exc


def normalize_whitespace(documents: list[Document]) -> list[Document]:
    """Step 4: Merges broken line wraps while preserving paragraphs and list items."""
    cleaned_docs = []

    try:
        for doc in documents:
            text = doc.page_content
            text = re.sub(r"\n(?=\s*(?:-|\d+\.)\s+)", "\n\n", text)

            paragraphs = re.split(r"\n\s*\n", text)
            clean_paragraphs = [
                re.sub(r"\s+", " ", p).strip()
                for p in paragraphs
                if p.strip()
            ]

            cleaned_docs.append(
                Document(page_content="\n\n".join(clean_paragraphs), metadata=doc.metadata.copy())
            )
        return cleaned_docs
    except Exception as exc:
        raise DocumentCleaningError("WHITESPACE_NORMALIZATION_FAILED", f"Failed during whitespace normalization: {exc}") from exc


def filter_empty_documents(
    documents: list[Document],
    config: Settings = None
) -> list[Document]:
    """Step 5: Drops blank pages or pages containing only trivial noise."""
    if config is None:
        config = settings
    min_char_length = config.min_char_length
    try:
        return [
            Document(page_content=doc.page_content, metadata=doc.metadata.copy())
            for doc in documents
            if len(doc.page_content.strip()) >= min_char_length
        ]
    except Exception as exc:
        raise DocumentCleaningError("FILTER_EMPTY_FAILED", f"Failed while filtering empty documents: {exc}") from exc


def run_cleaning_pipeline(
    documents: list[Document],
    header_footer_patterns: list[str] | None = None,
    config: Settings = None
) -> list[Document]:
    """Runs all 5 cleaning steps in the optimal sequence."""
    if not documents:
        return []

    docs = remove_headers_footers(documents, header_footer_patterns)
    docs = clean_decorative_symbols(docs)
    docs = fix_hyphenation(docs)
    docs = normalize_whitespace(docs)
    docs = filter_empty_documents(docs, config)
    return docs
