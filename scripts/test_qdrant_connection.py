import logging
from time import perf_counter
from app.vector_store.qdrant_store import QdrantVectorStore
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
def main():
    print("\n" + "=" * 60)
    print("QDRANT CONNECTION TEST")
    print("=" * 60)
    start_time = perf_counter()
    vector_store = QdrantVectorStore()
    try:
        health_status = vector_store.health_check()
        collections = (
            vector_store.client.get_collections()
        )
        collection_names = [
            collection.name
            for collection in collections.collections
        ]
        elapsed_time = perf_counter() - start_time
        print(
            f"\nQdrant mode: "
            f"{vector_store.mode}"
        )
        print(
            f"Health status: "
            f"{health_status}"
        )
        print(
            f"Collection name: "
            f"{vector_store.collection_name}"
        )
        print(
            f"Embedding dimensions: "
            f"{vector_store.dimensions}"
        )
        print(
            f"Batch size: "
            f"{vector_store.batch_size}"
        )
        print(
            f"Existing collections: "
            f"{collection_names}"
        )
        print(
            f"Connection latency: "
            f"{elapsed_time:.3f} seconds"
        )
        assert health_status is True
        assert vector_store.dimensions == 384
        assert vector_store.batch_size > 0
        assert vector_store.collection_name
        print("\n" + "=" * 60)
        print("ALL CONNECTION VALIDATIONS PASSED")
        print("=" * 60)
    finally:
        vector_store.close()

if __name__ == "__main__":
    main()
