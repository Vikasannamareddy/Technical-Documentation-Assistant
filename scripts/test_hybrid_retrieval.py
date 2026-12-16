import os
from dataclasses import asdict
from math import isclose
from statistics import mean
from time import perf_counter
from app.core.config import get_settings
from app.embeddings.embedder import LocalEmbedder
from app.vector_store.qdrant_store import QdrantVectorStore
from app.retrieval.semantic_retriever import SemanticRetriever
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.evaluation.candidate_pool import get_collection_fingerprint
from scripts.test_hybrid_fallback import run_failure_simulations
QUERIES=[
    "How do I define a function in Python?",
    "HTTPException status_code",
    "Pydantic BaseModel request body",
    "CORSMiddleware allow_origins",
    "How can I execute a task after returning an HTTP response?",
    "Python __init__ inheritance",
    "How to create a virtual environment in Python?",
    "How to prepare chicken biryani?"
]
def print_results(result):
    print("\n"+"="*90)
    print(f"Query: {result.query}")
    print("="*90)
    diagnostics=result.diagnostics
    print(f"Semantic candidates: {diagnostics.semantic_count}")
    print(f"BM25 candidates: {diagnostics.bm25_count}")
    print(f"Overlapping candidates: {diagnostics.overlap_count}")
    print(f"Unique candidates: {diagnostics.unique_candidate_count}")
    print(f"Final results: {diagnostics.final_count}")
    print(f"Semantic latency: {diagnostics.semantic_latency_ms:.3f} ms")
    print(f"BM25 latency: {diagnostics.bm25_latency_ms:.3f} ms")
    print(f"Fusion latency: {diagnostics.fusion_latency_ms:.3f} ms")
    print(f"Total latency: {diagnostics.total_latency_ms:.3f} ms")
    for rank,document in enumerate(result.documents,start=1):
        metadata=document.metadata
        print(f"\nRank: {rank}")
        print(f"Chunk ID: {document.chunk_id}")
        print(f"Fusion score: {document.score:.9f}")
        print(f"Methods: {metadata['retrieval_methods']}")
        print(f"Original ranks: {metadata['retrieval_ranks']}")
        print(f"Original scores: {metadata['retrieval_scores']}")
        print(f"Framework: {metadata.get('framework')}")
        print(f"Topic: {metadata.get('topic')}")
        print(f"Source: {metadata.get('source')}")
        print(f"Content: {document.page_content[:250]}")
def validate_result(result):
    documents=result.documents
    diagnostics=result.diagnostics
    chunk_ids=[document.chunk_id for document in documents]
    assert len(chunk_ids)==len(set(chunk_ids))
    assert len(documents)<=diagnostics.final_top_k
    assert len(documents)==diagnostics.final_count
    assert diagnostics.unique_candidate_count==(
        diagnostics.semantic_count+
        diagnostics.bm25_count-
        diagnostics.overlap_count
    )
    assert diagnostics.final_count<=diagnostics.unique_candidate_count
    assert diagnostics.semantic_count<=diagnostics.semantic_top_k
    assert diagnostics.bm25_count<=diagnostics.bm25_top_k
    assert diagnostics.total_latency_ms>=0
    for rank,document in enumerate(documents,start=1):
        metadata=document.metadata
        assert metadata["retrieval_method"]=="rrf"
        assert metadata["fusion_rank"]==rank
        assert metadata["rrf_k"]==diagnostics.rrf_k
        assert document.page_content.strip()
        assert document.score>0
        assert isclose(
            document.score,
            sum(metadata["fusion_contributions"].values()),
            rel_tol=1e-12
        )
        expected_score=sum(
            metadata["fusion_weights"][method]/(
                metadata["rrf_k"]+original_rank
            )
            for method,original_rank in metadata["retrieval_ranks"].items()
        )
        assert isclose(
            document.score,
            expected_score,
            rel_tol=1e-12
        )
    expected_order=sorted(
        documents,
        key=lambda document:(-document.score,document.chunk_id)
    )
    assert documents==expected_order
def print_latency_summary(results):
    print("\n"+"="*90)
    print("WARM HYBRID RETRIEVAL LATENCY SUMMARY")
    print("="*90)
    diagnostics=[result.diagnostics for result in results]
    fields=[
        "semantic_latency_ms",
        "bm25_latency_ms",
        "fusion_latency_ms",
        "total_latency_ms"
    ]
    for field in fields:
        values=[
            getattr(diagnostic,field)
            for diagnostic in diagnostics
        ]
        print(
            f"{field}: "
            f"mean={mean(values):.3f} ms | "
            f"min={min(values):.3f} ms | "
            f"max={max(values):.3f} ms"
        )
    print(f"Average overlap: {mean(d.overlap_count for d in diagnostics):.2f}")
    print(f"Average unique candidates: {mean(d.unique_candidate_count for d in diagnostics):.2f}")
def main():
    original_collection=os.environ.get("QDRANT_COLLECTION_NAME")
    os.environ["QDRANT_COLLECTION_NAME"]="technical_documentation_v2"
    get_settings.cache_clear()
    vector_store=None
    try:
        print("="*90)
        print("HYBRID RETRIEVAL INTEGRATION TEST")
        print("="*90)
        vector_store=QdrantVectorStore()
        vector_store.validate_collection()
        total_points=vector_store.count_points()
        if total_points<=0:
            raise RuntimeError("Qdrant collection is empty")
        print(f"Collection: {vector_store.collection_name}")
        print(f"Total Qdrant points: {total_points}")
        fingerprint_before=get_collection_fingerprint(vector_store)
        print(f"Corpus fingerprint: {fingerprint_before}")
        print("\nInitializing embedding model...")
        model_start=perf_counter()
        embedder=LocalEmbedder()
        print(f"Model initialization: {perf_counter()-model_start:.3f} seconds")
        semantic_retriever=SemanticRetriever(
            embedder=embedder,
            vector_store=vector_store
        )
        print("\nInitializing BM25 retriever...")
        bm25_start=perf_counter()
        bm25_retriever=BM25Retriever(
            vector_store=vector_store
        )
        bm25_retriever.initialize()
        print(f"BM25 initialization: {perf_counter()-bm25_start:.3f} seconds")
        print(f"BM25 statistics: {bm25_retriever.get_statistics()}")
        hybrid_retriever=HybridRetriever(
            semantic_retriever=semantic_retriever,
            bm25_retriever=bm25_retriever,
            semantic_top_k=10,
            bm25_top_k=10,
            default_top_k=5,
            semantic_weight=0.5,
            bm25_weight=0.5,
            rrf_k=60
        )
        print("\nExecuting warm-up query...")
        warmup_result=hybrid_retriever.retrieve_with_diagnostics(
            query=QUERIES[0],
            top_k=5
        )
        validate_result(warmup_result)
        print("Warm-up completed")
        results=[]
        for query in QUERIES:
            result=hybrid_retriever.retrieve_with_diagnostics(
                query=query,
                top_k=5
            )
            validate_result(result)
            print_results(result)
            results.append(result)
        print_latency_summary(results)
        print("\n"+"="*90)
        print("SOURCE FILTER VALIDATION")
        print("="*90)
        source_result=hybrid_retriever.retrieve_with_diagnostics(
            query="How do I define a function in Python?",
            top_k=5,
            source="https://docs.python.org/3.11/tutorial/controlflow.html"
        )
        validate_result(source_result)
        assert source_result.documents
        assert all(
            document.metadata.get("source")==
            "https://docs.python.org/3.11/tutorial/controlflow.html"
            for document in source_result.documents
        )
        print("Source filter validation passed")
        print("\n"+"="*90)
        print("WEIGHT CONFIGURATION VALIDATION")
        print("="*90)
        for semantic_weight,bm25_weight in [
            (0.7,0.3),
            (0.3,0.7),
            (1.0,0.0),
            (0.0,1.0)
        ]:
            weighted_retriever=HybridRetriever(
                semantic_retriever=semantic_retriever,
                bm25_retriever=bm25_retriever,
                default_top_k=5,
                semantic_weight=semantic_weight,
                bm25_weight=bm25_weight
            )
            result=weighted_retriever.retrieve_with_diagnostics(
                query="HTTPException status_code",
                top_k=5
            )
            validate_result(result)
            assert result.documents
            if semantic_weight==0:
                assert result.diagnostics.semantic_count==0
                assert result.diagnostics.semantic_latency_ms==0
            if bm25_weight==0:
                assert result.diagnostics.bm25_count==0
                assert result.diagnostics.bm25_latency_ms==0
            print(f"\nSemantic weight: {semantic_weight}")
            print(f"BM25 weight: {bm25_weight}")
            print(f"Top result: {result.documents[0].chunk_id}")
            print(f"Top score: {result.documents[0].score:.9f}")
            print(f"Methods: {result.documents[0].metadata['retrieval_methods']}")
            print(f"Latency: {result.diagnostics.total_latency_ms:.3f} ms")
        print("\nWeight configuration validation passed")
        print("\n"+"="*90)
        print("DIAGNOSTICS SERIALIZATION VALIDATION")
        print("="*90)
        print(asdict(results[0].diagnostics))
        print("\nRunning hybrid failure simulations...")
        run_failure_simulations(
            semantic_retriever=semantic_retriever,
            bm25_retriever=bm25_retriever
        )
        print("\n"+"="*90)
        print("CORPUS CONSISTENCY VALIDATION")
        print("="*90)
        fingerprint_after=get_collection_fingerprint(vector_store)
        assert fingerprint_before==fingerprint_after
        assert vector_store.count_points()==total_points
        print("Collection fingerprint unchanged")
        print("Collection point count unchanged")
        print("\nAll hybrid retrieval integration validations passed.")
    finally:
        try:
            if vector_store is not None:
                vector_store.close()
        finally:
            if original_collection is None:
                os.environ.pop("QDRANT_COLLECTION_NAME",None)
            else:
                os.environ["QDRANT_COLLECTION_NAME"]=original_collection
            get_settings.cache_clear()

if __name__=="__main__":
    main()
