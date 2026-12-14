import logging
from time import perf_counter
from app.core.config import get_settings
from app.ingestion.web_loader import WebLoader
from app.ingestion.chunker import DocumentChunker
from app.embeddings.embedder import LocalEmbedder
from app.embeddings.document_embedder import DocumentEmbedder
from app.vector_store.qdrant_store import QdrantVectorStore
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
URLS = [
    "https://docs.python.org/3/tutorial/index.html",
    "https://fastapi.tiangolo.com/"
]

def main():
    print("\n" + "=" * 65)
    print("END-TO-END VECTOR INGESTION TEST")
    print("=" * 65)
    start_time = perf_counter()
    settings = get_settings()
   
    # Step 1: Load documentation
    loader = WebLoader()
    documents = loader.load_urls(URLS)
    assert len(documents) == len(URLS), (
        "One or more documentation pages failed to load"
    )
    print(f"\nDocuments loaded: {len(documents)}")

    # Step 2: Initialize embedding model
    embedder = LocalEmbedder()

    # Step 3: Token-aware chunking
    chunker = DocumentChunker(
        chunk_size=settings.CHUNK_SIZE_TOKENS,
        chunk_overlap=settings.CHUNK_OVERLAP_TOKENS,
        length_function=embedder.count_tokens,
        length_unit="tokens"
    )

    chunks = chunker.chunk_documents(documents)
    assert chunks, "No chunks generated"
    print(f"Total chunks: {len(chunks)}")

    # Step 4: Generate document embeddings
    document_embedder = DocumentEmbedder(
        embedder=embedder
    )
    embedded_documents = (
        document_embedder.embed_documents(chunks)
    )
    print(
        f"Total embeddings: "
        f"{len(embedded_documents)}"
    )
    assert len(embedded_documents) == len(chunks)

    # Step 5: Initialize Qdrant
    store = QdrantVectorStore()
    try:
        store.ensure_collection()
        initial_count = store.count_points()
        print(
            f"\nInitial collection count: "
            f"{initial_count}"
        )

        # Step 6: First upsert
        upsert_start = perf_counter()
        upserted = store.upsert_documents(
            embedded_documents
        )
        upsert_latency = perf_counter() - upsert_start
        first_count = store.count_points()
        print(f"Points processed: {upserted}")
        print(
            f"Collection count after first upsert: "
            f"{first_count}"
        )
        print(
            f"Upsert latency: "
            f"{upsert_latency:.3f} seconds"
        )
        assert upserted == len(embedded_documents)

        # Step 7: Validate stored points
        expected_ids = [
            document.chunk_id
            for document in embedded_documents
        ]
        stored_points = store.client.retrieve(
            collection_name=store.collection_name,
            ids=expected_ids,
            with_payload=True,
            with_vectors=True
        )
        assert len(stored_points) == len(expected_ids)
        expected_documents = {
            document.chunk_id: document
            for document in embedded_documents
        }
        for point in stored_points:
            assert isinstance(point.vector, list)
            assert len(point.vector) == (
                settings.EMBEDDING_DIMENSIONS
            )
            assert point.payload is not None
            original = expected_documents[str(point.id)]
            assert (
                point.payload["page_content"]
                == original.page_content
            )
            assert (
                point.payload["source"]
                == original.metadata["source"]
            )
            assert (
                point.payload["embedding_model"]
                == settings.EMBEDDING_MODEL
            )
        print("\nStored vector and payload validation: PASSED")

        # Step 8: Repeat upsert to check idempotency
        print("\nTesting duplicate prevention...")
        store.upsert_documents(
            embedded_documents
        )
        second_count = store.count_points()
        print(
            f"Count after first upsert: "
            f"{first_count}"
        )
        print(
            f"Count after second upsert: "
            f"{second_count}"
        )
        assert first_count == second_count, (
            "Repeated upsert created duplicate points"
        )
        print("Duplicate prevention: PASSED")

        # Step 9: Display one stored point
        sample = stored_points[0]
        print("\nSAMPLE STORED POINT")
        print("-" * 65)
        print(f"Point ID: {sample.id}")
        print(
            f"Dimensions: "
            f"{len(sample.vector)}"
        )
        print(
            f"Source: "
            f"{sample.payload.get('source')}"
        )
        print(
            f"Title: "
            f"{sample.payload.get('title')}"
        )
        print(
            f"Chunk index: "
            f"{sample.payload.get('chunk_index')}"
        )
        print(
            f"Token count: "
            f"{sample.payload.get('token_count')}"
        )
        print(
            f"First 5 vector values: "
            f"{sample.vector[:5]}"
        )
        print(
            f"Content preview:\n"
            f"{sample.payload['page_content'][:300]}"
        )

    finally:
        store.close()

    # Step 10: Reopen database to verify persistence
    print("\nTesting persistent storage...")
    reopened_store = QdrantVectorStore()
    try:
        persisted_count = reopened_store.count_points()
        persisted_points = reopened_store.client.retrieve(
            collection_name=reopened_store.collection_name,
            ids=expected_ids,
            with_payload=True,
            with_vectors=False
        )
        assert persisted_count == second_count
        assert len(persisted_points) == len(expected_ids)
        print(
            f"Persisted collection count: "
            f"{persisted_count}"
        )
        print("Persistence validation: PASSED")

    finally:
        reopened_store.close()
    elapsed_time = perf_counter() - start_time
    print("\n" + "=" * 65)
    print("ALL VECTOR INGESTION VALIDATIONS PASSED")
    print(
        f"Total pipeline latency: "
        f"{elapsed_time:.3f} seconds"
    )
    print("=" * 65)

if __name__ == "__main__":
    main()
