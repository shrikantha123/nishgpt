from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from injetion.chunking import chunk_documents
from injetion.loading import load_pdf_with_tables
from injetion.validation import validate_pdf
from langchain_core.documents import Document
try:
    from langchain.indexes import index
except ImportError:
    try:
        from langchain_classic.indexes import index
    except ImportError:
        index = None
from exception.injection_exception import InjectionError

class Injetion:
    def __init__(self, record_manager, settings, vectorestore, client):
        self.record_manager = record_manager
        self.settings = settings
        self.vectorestore = vectorestore
        self.client = client
    
    async def run_injetion(self, doc: Path):
        await self.validate_pdf(doc)
        text_docs, table_docs = load_pdf_with_tables(str(doc))
        chunk_doc = chunk_documents(text_docs, table_docs)
        


    async def validate_pdf(self, doc: Path):
        await validate_pdf(doc, self.settings.max_pdf_size)
    

    async def insert_document(self, chunks: list[Document]):
        """Insert documents into vector store with incremental indexing.

        Args:
            docs: List of documents to insert

        Raises:
            InjectionError: If injection fails unexpectedly
        """
        if index is None:
            raise InjectionError(
                error_code="INDEX_NOT_AVAILABLE",
                details="langchain.indexes.index is not available in current version"
            )
        try:
            # Check if collection exists
            collection_name = self.settings.collection_name
            if not self.client.get_collection(name=collection_name):
                # Collection doesn't exist, create it
                self.client.create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"}
                )

            # Use langchain index for incremental indexing
            index(
                docs=chunks,
                record_manager=self.record_manager,
                vector_store=self.vectorestore,
                cleanup="incremental",
                source_id="source"
            )

        except InjectionError:
            raise
        except Exception as exc:
            raise InjectionError(
                error_code="DOCUMENT_INSERTION_FAILED",
                details=f"Failed to insert document: {exc}"
            ) from exc



    

    
