import pytest

from clients.embedding import get_dense_embedding_client, get_sparse_embedding_client
from clients.vectoreclient import get_vector_store
from rag.retrieval.retrieval import retrieve
from settings import settings


@pytest.mark.skipif(
    not (settings.google_api_key and (settings.qdrant_url or settings.qdrant_location)),
    reason="needs GOOGLE_API_KEY and a Qdrant connection",
)
@pytest.mark.asyncio
async def test_real_retrieval():
    dense_embeddings = get_dense_embedding_client(settings)
    sparse_embeddings = get_sparse_embedding_client(settings)

    vectorstore = get_vector_store(
        settings,
        dense_embeddings=dense_embeddings,
        sparse_embeddings=sparse_embeddings,
    )

    result = await retrieve("who is nishmitha", vectorstore)

    assert result

    print(f"\nTotal chunks: {len(result)}")
    for i, chunk in enumerate(result, 1):
        print(f"\n{'=' * 50}")
        print(f"CHUNK {i}")
        print(chunk.page_content)
        print("METADATA:", chunk.metadata)
