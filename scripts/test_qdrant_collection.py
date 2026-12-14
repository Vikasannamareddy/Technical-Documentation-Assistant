import logging
from app.vector_store.qdrant_store import (
    QdrantVectorStore
)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
def main():
    print("\n" + "=" * 60)
    print("QDRANT COLLECTION TEST")
    print("=" * 60)
    store = QdrantVectorStore()
    try:
        store.ensure_collection()
        collection = store.client.get_collection(
            collection_name=store.collection_name
        )
        vector_config = collection.config.params.vectors
        print(
            f"\nCollection: "
            f"{store.collection_name}"
        )
        print(
            f"Vector configuration: "
            f"{vector_config}"
        )
        print(
            f"Total points: "
            f"{store.count_points()}"
        )
        print("\nTesting repeated collection creation...")
        store.ensure_collection()
        assert store.client.collection_exists(
            collection_name=store.collection_name
        )
        print("\n" + "=" * 60)
        print("ALL COLLECTION VALIDATIONS PASSED")
        print("=" * 60)
    finally:
        store.close()

if __name__ == "__main__":
    main()
