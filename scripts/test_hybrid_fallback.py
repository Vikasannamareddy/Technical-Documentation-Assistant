import os
from time import perf_counter
from unittest.mock import patch
from app.core.config import get_settings
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.hybrid_exceptions import AllRetrieversFailedError
def display_result(title,result):
    diagnostics=result.diagnostics
    print("\n"+"="*80)
    print(title)
    print("="*80)
    print(f"Semantic status: {diagnostics.semantic_status}")
    print(f"BM25 status: {diagnostics.bm25_status}")
    print(f"Fallback used: {diagnostics.fallback_used}")
    print(f"Failed methods: {diagnostics.failed_methods}")
    print(f"Effective semantic weight: {diagnostics.effective_semantic_weight}")
    print(f"Effective BM25 weight: {diagnostics.effective_bm25_weight}")
    print(f"Final documents: {diagnostics.final_count}")
    print(f"Total latency: {diagnostics.total_latency_ms:.3f} ms")
    for rank,document in enumerate(result.documents,start=1):
        print(f"\nRank {rank}")
        print(f"Chunk ID: {document.chunk_id}")
        print(f"Score: {document.score:.9f}")
        print(f"Methods: {document.metadata.get('retrieval_methods')}")
        print(f"Topic: {document.metadata.get('topic')}")
        print(f"Preview: {document.page_content[:150]}")
def run_failure_simulations(semantic_retriever,bm25_retriever):
    query="How to raise HTTPException with status_code in FastAPI?"
    hybrid=HybridRetriever.from_settings(
        semantic_retriever=semantic_retriever,
        bm25_retriever=bm25_retriever,
        semantic_weight=0.5,
        bm25_weight=0.5,
        enable_fallback=True
    )
    normal_result=hybrid.retrieve_with_diagnostics(query)
    display_result("SCENARIO 1: NORMAL HYBRID RETRIEVAL",normal_result)
    assert normal_result.documents
    assert normal_result.diagnostics.fallback_used is False
    with patch.object(
        semantic_retriever,
        "retrieve",
        side_effect=RuntimeError("Simulated semantic failure")
    ):
        result=hybrid.retrieve_with_diagnostics(query)
        display_result("SCENARIO 2: SEMANTIC FAILURE",result)
        assert result.documents
        assert result.diagnostics.fallback_used is True
        assert result.diagnostics.failed_methods==("semantic",)
        assert result.diagnostics.effective_bm25_weight==1
        assert all(
            document.metadata["retrieval_methods"]==["bm25"]
            for document in result.documents
        )
    with patch.object(
        bm25_retriever,
        "retrieve",
        side_effect=RuntimeError("Simulated BM25 failure")
    ):
        result=hybrid.retrieve_with_diagnostics(query)
        display_result("SCENARIO 3: BM25 FAILURE",result)
        assert result.documents
        assert result.diagnostics.fallback_used is True
        assert result.diagnostics.failed_methods==("bm25",)
        assert result.diagnostics.effective_semantic_weight==1
        assert all(
            document.metadata["retrieval_methods"]==["semantic"]
            for document in result.documents
        )
    with patch.object(
        semantic_retriever,
        "retrieve",
        side_effect=RuntimeError("Simulated semantic failure")
    ),patch.object(
        bm25_retriever,
        "retrieve",
        side_effect=RuntimeError("Simulated BM25 failure")
    ):
        print("\nSCENARIO 4: BOTH RETRIEVERS FAIL")
        try:
            hybrid.retrieve(query)
        except AllRetrieversFailedError as error:
            assert error.failed_methods==("semantic","bm25")
            print(f"Expected exception: {error}")
        else:
            raise AssertionError("Expected AllRetrieversFailedError")
    strict_hybrid=HybridRetriever.from_settings(
        semantic_retriever=semantic_retriever,
        bm25_retriever=bm25_retriever,
        semantic_weight=0.5,
        bm25_weight=0.5,
        enable_fallback=False
    )
    with patch.object(
        semantic_retriever,
        "retrieve",
        side_effect=RuntimeError("Simulated strict-mode failure")
    ):
        print("\nSCENARIO 5: STRICT MODE")
        try:
            strict_hybrid.retrieve(query)
        except RuntimeError as error:
            assert str(error)=="Simulated strict-mode failure"
            print(f"Expected exception: {error}")
        else:
            raise AssertionError("Expected RuntimeError")
    recovered_result=hybrid.retrieve_with_diagnostics(query)
    display_result("SCENARIO 6: RECOVERY AFTER FAILURE",recovered_result)
    assert recovered_result.diagnostics.fallback_used is False
    assert recovered_result.diagnostics.semantic_status=="success"
    assert recovered_result.diagnostics.bm25_status=="success"
    assert recovered_result.documents
    assert [
        document.chunk_id
        for document in recovered_result.documents
    ]==[
        document.chunk_id
        for document in normal_result.documents
    ]
    print("\nAll fallback integration scenarios passed.")
