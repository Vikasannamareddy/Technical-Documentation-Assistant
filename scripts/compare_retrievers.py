import os
import argparse
from time import perf_counter
from statistics import mean
from app.core.config import get_settings
from app.vector_store.qdrant_store import QdrantVectorStore
from app.embeddings.embedder import LocalEmbedder
from app.retrieval.semantic_retriever import SemanticRetriever
from app.retrieval.bm25_retriever import BM25Retriever
def print_results(name,results,latency_ms):
    print("\n"+name)
    print("-"*80)
    print(f"Latency: {latency_ms:.4f} ms")
    print(f"Results: {len(results)}")
    for rank,result in enumerate(results,start=1):
        print(f"\nRank: {rank}")
        print(f"Chunk ID: {result.chunk_id}")
        print(f"Score: {result.score:.6f}")
        print(f"Topic: {result.metadata.get('topic')}")
        print(f"Source: {result.metadata.get('source')}")
        print(f"Content: {result.page_content[:200]}...")
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--query",type=str,default=None)
    parser.add_argument("--top-k",type=int,default=5)
    args=parser.parse_args()
    if args.top_k<=0:
        raise ValueError("top-k must be positive")
    previous_collection=os.environ.get("QDRANT_COLLECTION_NAME")
    os.environ["QDRANT_COLLECTION_NAME"]="technical_documentation_v2"
    get_settings.cache_clear()
    vector_store=None
    try:
        vector_store=QdrantVectorStore()
        embedder=LocalEmbedder()
        semantic_retriever=SemanticRetriever(
            embedder=embedder,
            vector_store=vector_store
        )
        bm25_retriever=BM25Retriever(vector_store)
        bm25_retriever.initialize()
        queries=[args.query] if args.query is not None else [
            "How do I handle HTTPException in FastAPI?",
            "How can I handle unexpected API errors?",
            "Python __init__ method",
            "How do I initialize an object?",
            "CORSMiddleware allow_origins",
            "How can I allow requests from another domain?",
            "How do I execute tasks after sending a response?",
            "How do I cook biryani?"
        ]
        semantic_retriever.retrieve(
            "Python functions",
            top_k=1
        )
        bm25_retriever.retrieve(
            "Python functions",
            top_k=1
        )
        semantic_latencies=[]
        bm25_latencies=[]
        overlap_values=[]
        for query in queries:
            print("\n"+"="*80)
            print(f"QUERY: {query}")
            print("="*80)
            start_time=perf_counter()
            semantic_results=semantic_retriever.retrieve(
                query,
                top_k=args.top_k
            )
            semantic_latency=(perf_counter()-start_time)*1000
            start_time=perf_counter()
            bm25_results=bm25_retriever.retrieve(
                query,
                top_k=args.top_k
            )
            bm25_latency=(perf_counter()-start_time)*1000
            semantic_latencies.append(semantic_latency)
            bm25_latencies.append(bm25_latency)
            print_results(
                "SEMANTIC RETRIEVAL",
                semantic_results,
                semantic_latency
            )
            print_results(
                "BM25 RETRIEVAL",
                bm25_results,
                bm25_latency
            )
            semantic_ids={
                result.chunk_id
                for result in semantic_results
            }
            bm25_ids={
                result.chunk_id
                for result in bm25_results
            }
            common_ids=semantic_ids&bm25_ids
            union_ids=semantic_ids|bm25_ids
            semantic_only=semantic_ids-bm25_ids
            bm25_only=bm25_ids-semantic_ids
            jaccard=len(common_ids)/len(union_ids) if union_ids else 0.0
            overlap_values.append(jaccard)
            print("\n"+"-"*80)
            print("RETRIEVAL OVERLAP")
            print("-"*80)
            print(f"Common documents: {len(common_ids)}")
            print(f"Semantic-only documents: {len(semantic_only)}")
            print(f"BM25-only documents: {len(bm25_only)}")
            print(f"Combined unique documents: {len(union_ids)}")
            print(f"Jaccard similarity: {jaccard:.4f}")
        print("\n"+"="*80)
        print("RETRIEVER COMPARISON SUMMARY")
        print("="*80)
        semantic_mean=mean(semantic_latencies)
        bm25_mean=mean(bm25_latencies)
        print(f"Queries: {len(queries)}")
        print(f"Top K: {args.top_k}")
        print(f"Semantic mean latency: {semantic_mean:.4f} ms")
        print(f"BM25 mean latency: {bm25_mean:.4f} ms")
        print(f"Mean Jaccard similarity: {mean(overlap_values):.4f}")
        if bm25_mean>0:
            print(f"Semantic/BM25 latency ratio: {semantic_mean/bm25_mean:.2f}")
        print("Comparison completed successfully.")
        print("Note: Raw BM25 and semantic scores are not directly comparable.")
        print("Note: Retrieval overlap does not measure relevance.")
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
