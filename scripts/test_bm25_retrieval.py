import os
from time import perf_counter
from statistics import mean
from app.core.config import get_settings
from app.vector_store.qdrant_store import QdrantVectorStore
from app.retrieval.bm25_retriever import BM25Retriever
def main():
    previous_collection=os.environ.get("QDRANT_COLLECTION_NAME")
    os.environ["QDRANT_COLLECTION_NAME"]="technical_documentation_v2"
    get_settings.cache_clear()
    vector_store=None
    try:
        vector_store=QdrantVectorStore()
        retriever=BM25Retriever(vector_store)
        retriever.initialize()
        print("="*80)
        print("BM25 RETRIEVER STATISTICS")
        print("="*80)
        for key,value in retriever.get_statistics().items():
            print(f"{key}: {value}")
        assert retriever.index.total_documents==vector_store.count_points()
        queries=[
            "How do I define a function in Python?",
            "Python list comprehension",
            "What is the __init__ method?",
            "Python defaultdict",
            "How do I handle HTTPException in FastAPI?",
            "FastAPI CORSMiddleware allow_origins",
            "Pydantic BaseModel request body",
            "FastAPI Depends dependency injection",
            "FastAPI BackgroundTasks",
            "How do I use TestClient?",
            "biryani"
        ]
        latencies=[]
        for query in queries:
            print("\n"+"="*80)
            print(f"QUERY: {query}")
            print("="*80)
            start_time=perf_counter()
            results=retriever.retrieve(query,top_k=3)
            latency_ms=(perf_counter()-start_time)*1000
            latencies.append(latency_ms)
            print(f"Retrieved documents: {len(results)}")
            print(f"Retrieval latency: {latency_ms:.4f} ms")
            if not results:
                print("No matching documents")
            for rank,result in enumerate(results,start=1):
                print(f"\nRank: {rank}")
                print(f"Chunk ID: {result.chunk_id}")
                print(f"BM25 score: {result.score:.6f}")
                print(f"Framework: {result.metadata.get('framework')}")
                print(f"Topic: {result.metadata.get('topic')}")
                print(f"Source: {result.metadata.get('source')}")
                print(f"Content: {result.page_content[:350]}...")
            assert len(results)<=3
            assert len({result.chunk_id for result in results})==len(results)
            assert all(result.score>0 for result in results)
            assert all(
                result.metadata.get("retrieval_method")=="bm25"
                for result in results
            )
        print("\n"+"="*80)
        print("FRAMEWORK FILTER TEST")
        print("="*80)
        results=retriever.retrieve(
            "Python FastAPI functions",
            top_k=5,
            framework="python"
        )
        assert results
        assert all(
            result.metadata.get("framework")=="python"
            for result in results
        )
        print("Python framework filter passed")
        results=retriever.retrieve(
            "Python FastAPI functions",
            top_k=5,
            framework="fastapi"
        )
        assert results
        assert all(
            result.metadata.get("framework")=="fastapi"
            for result in results
        )
        print("FastAPI framework filter passed")
        print("\n"+"="*80)
        print("INDEX CONSISTENCY TEST")
        print("="*80)
        assert not retriever.is_stale()
        assert retriever.refresh() is False
        print("Corpus fingerprint validation passed")
        print("Unnecessary rebuild prevented")
        print("\n"+"="*80)
        print("BM25 RETRIEVAL SUMMARY")
        print("="*80)
        print(f"Indexed documents: {retriever.index.total_documents}")
        print(f"Vocabulary size: {len(retriever.index.inverted_index)}")
        print(f"Queries tested: {len(queries)}")
        print(f"Average latency: {mean(latencies):.4f} ms")
        print(f"Minimum latency: {min(latencies):.4f} ms")
        print(f"Maximum latency: {max(latencies):.4f} ms")
        print("All BM25 integration validations passed.")
    finally:
        if vector_store is not None:
            vector_store.close()
        if previous_collection is None:
            os.environ.pop("QDRANT_COLLECTION_NAME",None)
        else:
            os.environ["QDRANT_COLLECTION_NAME"]=previous_collection
        get_settings.cache_clear()
if __name__=="__main__":
    main()
