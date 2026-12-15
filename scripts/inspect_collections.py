from app.vector_store.qdrant_store import QdrantVectorStore
def main():
    store=QdrantVectorStore()
    try:
        collections=store.client.get_collections().collections
        print("="*70)
        print("AVAILABLE QDRANT COLLECTIONS")
        print("="*70)
        print(f"Total collections: {len(collections)}")
        for index,collection in enumerate(collections,start=1):
            info=store.client.get_collection(collection_name=collection.name)
            count=store.client.count(collection_name=collection.name,exact=True).count
            vectors=info.config.params.vectors
            print("-"*70)
            print(f"Collection {index}: {collection.name}")
            print(f"Points: {count}")
            print(f"Dimensions: {getattr(vectors,'size','Named vectors')}")
            print(f"Distance: {getattr(vectors,'distance','Named vectors')}")
        print("="*70)
    finally:
        store.close()
if __name__=="__main__":
    main()
