import os
from statistics import mean,median
from time import perf_counter
from unittest.mock import patch
from app.core.config import get_settings
from app.embeddings.embedder import LocalEmbedder
from app.vector_store.qdrant_store import QdrantVectorStore
from app.retrieval.semantic_retriever import SemanticRetriever
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.cross_encoder_reranker import CrossEncoderReranker
from app.retrieval.reranked_retriever import RerankedRetriever
from app.retrieval.reranking_exceptions import RerankerInferenceError
from app.evaluation.candidate_pool import get_collection_fingerprint
COLLECTION_NAME="technical_documentation_v2"
TEST_QUERIES=[
    "How do you define a function in Python?",
    "How do you handle exceptions in Python?",
    "How do you initialize an object in Python?",
    "How do you create a Python virtual environment?",
    "How do you return HTTP errors in FastAPI?",
    "How do you configure CORS in FastAPI?",
    "How do you run background tasks in FastAPI?",
    "How do I cook chicken biryani?"
]
def print_candidate_ranking(candidates):
    print("\nORIGINAL HYBRID CANDIDATES")
    print("-"*80)
    for rank,document in enumerate(
        candidates,
        start=1
    ):
        print(
            f"Rank={rank:02d} "
            f"RRF={document.score:.6f} "
            f"Topic={document.metadata.get('topic','unknown')}"
        )
        print(f"Chunk ID: {document.chunk_id}")
def print_reranked_documents(documents):
    print("\nFINAL RERANKED DOCUMENTS")
    print("-"*80)
    for rank,document in enumerate(
        documents,
        start=1
    ):
        metadata=document.metadata
        old_rank=metadata["pre_rerank_rank"]
        movement=old_rank-rank
        print(f"\nFinal rank: {rank}")
        print(f"Original rank: {old_rank}")
        print(f"Rank improvement: {movement:+d}")
        print(f"Original RRF score: {metadata['pre_rerank_score']:.6f}")
        print(f"Cross-encoder score: {document.score:.6f}")
        print(f"Chunk ID: {document.chunk_id}")
        print(f"Source: {metadata.get('source')}")
        print(f"Topic: {metadata.get('topic')}")
        print(f"Pair tokens: {metadata['reranking_pair_tokens']}")
        print(f"Truncated: {metadata['reranking_truncated']}")
        print(f"Content: {document.page_content[:350]}")
def print_diagnostics(diagnostics):
    print("\nPIPELINE DIAGNOSTICS")
    print("-"*80)
    print(f"Status: {diagnostics.reranking_status}")
    print(f"Candidate count: {diagnostics.candidate_count}")
    print(f"Final count: {diagnostics.final_count}")
    print(f"Hybrid latency: {diagnostics.hybrid_latency_ms:.3f} ms")
    print(f"Reranking latency: {diagnostics.reranking_latency_ms:.3f} ms")
    print(f"Total latency: {diagnostics.total_latency_ms:.3f} ms")
    print(f"Fallback used: {diagnostics.fallback_used}")
    reranking=diagnostics.reranking_diagnostics
    if reranking is not None:
        print(f"Token inspection: {reranking.token_inspection_latency_ms:.3f} ms")
        print(f"Model inference: {reranking.inference_latency_ms:.3f} ms")
        print(f"Sorting latency: {reranking.sorting_latency_ms:.3f} ms")
        print(f"Truncated pairs: {reranking.truncated_pair_count}")
        print(f"Maximum pair tokens: {reranking.max_pair_tokens}")
        print(f"Minimum score: {reranking.min_score}")
        print(f"Maximum score: {reranking.max_score}")
        print(f"Mean score: {reranking.mean_score}")
def validate_normal_result(result):
    diagnostics=result.diagnostics
    assert diagnostics.reranking_status=="success"
    assert diagnostics.reranking_applied
    assert not diagnostics.fallback_used
    assert not diagnostics.hybrid_diagnostics.fallback_used
    assert diagnostics.candidate_count==len(result.candidates)
    assert diagnostics.final_count==len(result.documents)
    assert len(result.candidates)<=10
    assert len(result.documents)==min(5,len(result.candidates))
    candidate_map={
        document.chunk_id:document
        for document in result.candidates
    }
    final_ids=[
        document.chunk_id
        for document in result.documents
    ]
    assert len(final_ids)==len(set(final_ids))
    assert set(final_ids).issubset(candidate_map)
    scores=[
        document.score
        for document in result.documents
    ]
    assert scores==sorted(scores,reverse=True)
    for rank,document in enumerate(
        result.documents,
        start=1
    ):
        original=candidate_map[document.chunk_id]
        assert document.page_content==original.page_content
        assert document.metadata["pre_rerank_score"]==original.score
        assert document.metadata["reranking_rank"]==rank
        assert document.metadata["reranking_applied"] is True
        assert document.metadata["retrieval_method"]=="cross_encoder"
        assert "reranking_score" not in original.metadata
    assert diagnostics.total_latency_ms>=diagnostics.hybrid_latency_ms
    assert diagnostics.total_latency_ms>=diagnostics.reranking_latency_ms
def run_query_tests(retriever):
    measurements=[]
    for index,query in enumerate(
        TEST_QUERIES,
        start=1
    ):
        print("\n"+"="*80)
        print(f"QUERY {index}/{len(TEST_QUERIES)}")
        print(f"Query: {query}")
        print("="*80)
        result=retriever.retrieve_with_diagnostics(
            query=query,
            top_k=5
        )
        validate_normal_result(result)
        print_candidate_ranking(result.candidates)
        print_reranked_documents(result.documents)
        print_diagnostics(result.diagnostics)
        original_top_five={
            document.chunk_id
            for document in result.candidates[:5]
        }
        final_top_five={
            document.chunk_id
            for document in result.documents
        }
        promoted=final_top_five-original_top_five
        removed=original_top_five-final_top_five
        print(f"\nPromoted from outside original top 5: {len(promoted)}")
        print(f"Removed from original top 5: {len(removed)}")
        measurements.append({
            "query":query,
            "hybrid_latency_ms":result.diagnostics.hybrid_latency_ms,
            "reranking_latency_ms":result.diagnostics.reranking_latency_ms,
            "total_latency_ms":result.diagnostics.total_latency_ms,
            "truncated_pairs":result.diagnostics.reranking_diagnostics.truncated_pair_count,
            "promoted_count":len(promoted),
            "top_score":result.documents[0].score
        })
        print("All query validations passed.")
    return measurements
def run_disabled_test(hybrid_retriever):
    print("\n"+"="*80)
    print("RERANKING DISABLED TEST")
    print("="*80)
    retriever=RerankedRetriever(
        hybrid_retriever=hybrid_retriever,
        reranker=None,
        candidate_top_k=10,
        default_top_k=5,
        enable_reranking=False
    )
    result=retriever.retrieve_with_diagnostics(
        query="How do Python functions work?"
    )
    assert result.diagnostics.reranking_status=="disabled"
    assert not result.diagnostics.reranking_applied
    assert not result.diagnostics.fallback_used
    assert result.diagnostics.reranking_latency_ms==0.0
    assert result.diagnostics.reranking_diagnostics is None
    assert [
        document.chunk_id
        for document in result.documents
    ]==[
        document.chunk_id
        for document in result.candidates
    ]
    print(f"Returned documents: {len(result.documents)}")
    print(f"Total latency: {result.diagnostics.total_latency_ms:.3f} ms")
    print("Disabled mode validation passed.")
def run_source_filter_test(retriever):
    print("\n"+"="*80)
    print("SOURCE FILTER VALIDATION")
    print("="*80)
    query="How do you return HTTP errors in FastAPI?"
    initial=retriever.retrieve_with_diagnostics(
        query=query
    )
    assert initial.documents
    source=initial.documents[0].metadata["source"]
    result=retriever.retrieve_with_diagnostics(
        query=query,
        source=source
    )
    assert result.documents
    assert all(
        document.metadata.get("source")==source
        for document in result.candidates
    )
    assert all(
        document.metadata.get("source")==source
        for document in result.documents
    )
    print(f"Filtered source: {source}")
    print(f"Candidates: {len(result.candidates)}")
    print(f"Final documents: {len(result.documents)}")
    print("Source filter validation passed.")
def run_fallback_test(hybrid_retriever,reranker):
    print("\n"+"="*80)
    print("RERANKING FAILURE AND FALLBACK TEST")
    print("="*80)
    fallback_retriever=RerankedRetriever(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        candidate_top_k=10,
        default_top_k=5,
        enable_reranking=True,
        enable_fallback=True
    )
    strict_retriever=RerankedRetriever(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        candidate_top_k=10,
        default_top_k=5,
        enable_reranking=True,
        enable_fallback=False
    )
    query="How do you handle exceptions in Python?"
    with patch.object(
        reranker,
        "rerank_with_diagnostics",
        side_effect=RerankerInferenceError(
            "Simulated inference failure"
        )
    ):
        result=fallback_retriever.retrieve_with_diagnostics(
            query=query
        )
        assert result.diagnostics.fallback_used
        assert not result.diagnostics.reranking_applied
        assert result.diagnostics.reranking_status=="fallback"
        assert result.diagnostics.error_type=="RerankerInferenceError"
        assert result.diagnostics.reranking_diagnostics is None
        assert [
            document.chunk_id
            for document in result.documents
        ]==[
            document.chunk_id
            for document in result.candidates[:5]
        ]
        assert all(
            document.metadata["reranking_fallback_used"]
            for document in result.documents
        )
        print("Fallback mode validation passed.")
        try:
            strict_retriever.retrieve_with_diagnostics(
                query=query
            )
        except RerankerInferenceError:
            print("Strict mode validation passed.")
        else:
            raise AssertionError(
                "Strict mode failed to propagate the error"
            )
    recovered=strict_retriever.retrieve_with_diagnostics(
        query=query
    )
    assert recovered.diagnostics.reranking_applied
    assert not recovered.diagnostics.fallback_used
    print("Recovery after simulated failure passed.")
def print_summary(measurements):
    print("\n"+"="*80)
    print("RERANKED RETRIEVAL PERFORMANCE SUMMARY")
    print("="*80)
    print(f"Queries tested: {len(measurements)}")
    for field in [
        "hybrid_latency_ms",
        "reranking_latency_ms",
        "total_latency_ms"
    ]:
        values=[
            measurement[field]
            for measurement in measurements
        ]
        print(f"\n{field}:")
        print(f"  Mean: {mean(values):.3f} ms")
        print(f"  Median: {median(values):.3f} ms")
        print(f"  Minimum: {min(values):.3f} ms")
        print(f"  Maximum: {max(values):.3f} ms")
    print(
        f"\nTotal truncated pairs: "
        f"{sum(item['truncated_pairs'] for item in measurements)}"
    )
    print(
        f"Average promoted documents: "
        f"{mean(item['promoted_count'] for item in measurements):.2f}"
    )
    print("\nHighest cross-encoder score by query:")
    for item in measurements:
        print(f"{item['top_score']:.6f} | {item['query']}")
def main():
    original_collection=os.environ.get(
        "QDRANT_COLLECTION_NAME"
    )
    vector_store=None
    os.environ["QDRANT_COLLECTION_NAME"]=COLLECTION_NAME
    get_settings.cache_clear()
    try:
        print("="*80)
        print("END-TO-END RERANKED RETRIEVAL TEST")
        print("="*80)
        vector_store=QdrantVectorStore()
        vector_store.validate_collection()
        initial_count=vector_store.count_points()
        initial_fingerprint=get_collection_fingerprint(
            vector_store
        )
        print(f"Collection: {COLLECTION_NAME}")
        print(f"Total chunks: {initial_count}")
        print(f"Corpus fingerprint: {initial_fingerprint}")
        start=perf_counter()
        embedder=LocalEmbedder()
        print(
            f"Embedding model initialized in "
            f"{perf_counter()-start:.3f} seconds"
        )
        semantic_retriever=SemanticRetriever(
            embedder=embedder,
            vector_store=vector_store
        )
        bm25_retriever=BM25Retriever(
            vector_store=vector_store
        )
        bm25_retriever.initialize()
        hybrid_retriever=HybridRetriever.from_settings(
            semantic_retriever=semantic_retriever,
            bm25_retriever=bm25_retriever,
            semantic_top_k=10,
            bm25_top_k=10,
            default_top_k=10,
            semantic_weight=0.5,
            bm25_weight=0.5,
            rrf_k=60,
            enable_fallback=False
        )
        reranker=CrossEncoderReranker()
        print(
            f"Cross-encoder initialization: "
            f"{reranker.initialization_latency_ms:.3f} ms"
        )
        retriever=RerankedRetriever.from_settings(
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
            candidate_top_k=10,
            default_top_k=5,
            enable_reranking=True,
            enable_fallback=False
        )
        print("\nWarming up complete retrieval pipeline...")
        retriever.retrieve(
            query="Python functions",
            top_k=5
        )
        measurements=run_query_tests(retriever)
        run_disabled_test(hybrid_retriever)
        run_source_filter_test(retriever)
        run_fallback_test(
            hybrid_retriever,
            reranker
        )
        print_summary(measurements)
        final_count=vector_store.count_points()
        final_fingerprint=get_collection_fingerprint(
            vector_store
        )
        assert initial_count==final_count
        assert initial_fingerprint==final_fingerprint
        print("\nCORPUS CONSISTENCY VALIDATION")
        print(f"Initial count: {initial_count}")
        print(f"Final count: {final_count}")
        print("Corpus fingerprint unchanged.")
        print("\nAll end-to-end reranked retrieval validations passed.")
    finally:
        if vector_store is not None:
            vector_store.close()
        if original_collection is None:
            os.environ.pop(
                "QDRANT_COLLECTION_NAME",
                None
            )
        else:
            os.environ["QDRANT_COLLECTION_NAME"]=original_collection
        get_settings.cache_clear()
if __name__=="__main__":
    main()
