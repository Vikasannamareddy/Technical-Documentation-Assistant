from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from app.retrieval.retrieved_document import RetrievedDocument
from app.retrieval.reranked_retriever import RerankedRetriever
from app.retrieval.reranking_exceptions import (
    RerankerInferenceError,
    InvalidRerankingScoresError
)
@pytest.fixture
def candidates():
    return [
        RetrievedDocument(
            chunk_id=chunk_id,
            page_content=f"Document {chunk_id}",
            score=score,
            metadata={
                "source":"test_source",
                "retrieval_method":"rrf",
                "nested":{"value":1}
            }
        )
        for chunk_id,score in [
            ("A",0.03),
            ("B",0.02),
            ("C",0.01)
        ]
    ]
@pytest.fixture
def hybrid_retriever(candidates):
    retriever=Mock()
    retriever.retrieve_with_diagnostics.side_effect=lambda query,top_k,source:SimpleNamespace(
        documents=deepcopy(candidates[:top_k]),
        diagnostics=SimpleNamespace(
            fallback_used=False
        )
    )
    return retriever
@pytest.fixture
def reranker():
    model=Mock()
    def rerank(query,documents,top_k):
        ranked=[]
        for rank,document in enumerate(
            reversed(documents),
            start=1
        ):
            metadata=deepcopy(document.metadata)
            metadata.update({
                "pre_rerank_score":document.score,
                "reranking_rank":rank,
                "retrieval_method":"cross_encoder"
            })
            ranked.append(
                RetrievedDocument(
                    chunk_id=document.chunk_id,
                    page_content=document.page_content,
                    score=10.0-rank,
                    metadata=metadata
                )
            )
        return SimpleNamespace(
            documents=ranked[:top_k],
            diagnostics=SimpleNamespace(
                inference_latency_ms=10.0
            )
        )
    model.rerank_with_diagnostics.side_effect=rerank
    return model
@pytest.fixture
def retriever(hybrid_retriever,reranker):
    return RerankedRetriever(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        candidate_top_k=3,
        default_top_k=2
    )
def test_successful_reranking(retriever):
    result=retriever.retrieve_with_diagnostics(
        "Test query"
    )
    assert [
        document.chunk_id
        for document in result.documents
    ]==["C","B"]
    assert result.diagnostics.reranking_applied
    assert result.diagnostics.reranking_status=="success"
def test_original_candidates_preserved(retriever):
    result=retriever.retrieve_with_diagnostics(
        "Test query"
    )
    assert [
        document.chunk_id
        for document in result.candidates
    ]==["A","B","C"]
    assert [
        document.score
        for document in result.candidates
    ]==[0.03,0.02,0.01]
def test_candidate_depth(retriever,hybrid_retriever):
    retriever.retrieve("Test query")
    hybrid_retriever.retrieve_with_diagnostics.assert_called_once_with(
        query="Test query",
        top_k=3,
        source=None
    )
def test_default_final_depth(retriever):
    assert len(retriever.retrieve("Test query"))==2
def test_override_final_depth(retriever):
    assert len(
        retriever.retrieve(
            "Test query",
            top_k=1
        )
    )==1
def test_maximum_final_depth(retriever):
    assert len(
        retriever.retrieve(
            "Test query",
            top_k=3
        )
    )==3
def test_source_forwarding(retriever,hybrid_retriever):
    retriever.retrieve(
        "Test query",
        source="test_source"
    )
    hybrid_retriever.retrieve_with_diagnostics.assert_called_once_with(
        query="Test query",
        top_k=3,
        source="test_source"
    )
def test_query_normalization(retriever,hybrid_retriever):
    result=retriever.retrieve_with_diagnostics(
        "  Test query  "
    )
    assert result.query=="Test query"
    hybrid_retriever.retrieve_with_diagnostics.assert_called_once_with(
        query="Test query",
        top_k=3,
        source=None
    )
def test_disabled_mode(hybrid_retriever,reranker):
    retriever=RerankedRetriever(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        candidate_top_k=3,
        default_top_k=2,
        enable_reranking=False
    )
    result=retriever.retrieve_with_diagnostics(
        "Test query"
    )
    assert [
        document.chunk_id
        for document in result.documents
    ]==["A","B"]
    assert result.diagnostics.reranking_status=="disabled"
    assert not result.diagnostics.reranking_applied
    assert result.diagnostics.reranking_latency_ms==0.0
    reranker.rerank_with_diagnostics.assert_not_called()
    hybrid_retriever.retrieve_with_diagnostics.assert_called_once_with(
        query="Test query",
        top_k=2,
        source=None
    )
def test_disabled_without_model(hybrid_retriever):
    retriever=RerankedRetriever(
        hybrid_retriever=hybrid_retriever,
        reranker=None,
        enable_reranking=False
    )
    assert retriever.retrieve("Test query")
def test_enabled_without_model(hybrid_retriever):
    with pytest.raises(TypeError):
        RerankedRetriever(
            hybrid_retriever=hybrid_retriever,
            reranker=None
        )
def test_empty_candidates(
    retriever,
    hybrid_retriever,
    reranker
):
    hybrid_retriever.retrieve_with_diagnostics.side_effect=None
    hybrid_retriever.retrieve_with_diagnostics.return_value=SimpleNamespace(
        documents=[],
        diagnostics=SimpleNamespace(
            fallback_used=False
        )
    )
    result=retriever.retrieve_with_diagnostics(
        "Test query"
    )
    assert result.documents==[]
    assert result.candidates==[]
    assert result.diagnostics.reranking_status=="skipped_empty"
    assert result.diagnostics.candidate_count==0
    reranker.rerank_with_diagnostics.assert_not_called()
def test_strict_inference_failure(retriever,reranker):
    reranker.rerank_with_diagnostics.side_effect=RerankerInferenceError(
        "Simulated failure"
    )
    with pytest.raises(RerankerInferenceError):
        retriever.retrieve("Test query")
@pytest.mark.parametrize("error_class",[
    RerankerInferenceError,
    InvalidRerankingScoresError
])
def test_fallback(
    hybrid_retriever,
    reranker,
    error_class
):
    retriever=RerankedRetriever(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        candidate_top_k=3,
        default_top_k=2,
        enable_fallback=True
    )
    reranker.rerank_with_diagnostics.side_effect=error_class(
        "Simulated failure"
    )
    result=retriever.retrieve_with_diagnostics(
        "Test query"
    )
    assert [
        document.chunk_id
        for document in result.documents
    ]==["A","B"]
    assert result.diagnostics.fallback_used
    assert not result.diagnostics.reranking_applied
    assert result.diagnostics.reranking_status=="fallback"
    assert result.diagnostics.error_type==error_class.__name__
    assert all(
        document.metadata["reranking_fallback_used"]
        for document in result.documents
    )
def test_programming_error_not_hidden(
    hybrid_retriever,
    reranker
):
    retriever=RerankedRetriever(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        enable_fallback=True
    )
    reranker.rerank_with_diagnostics.side_effect=TypeError(
        "Programming error"
    )
    with pytest.raises(TypeError):
        retriever.retrieve("Test query")
def test_hybrid_failure_not_hidden(
    hybrid_retriever,
    reranker
):
    retriever=RerankedRetriever(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        enable_fallback=True
    )
    hybrid_retriever.retrieve_with_diagnostics.side_effect=RuntimeError(
        "Hybrid failure"
    )
    with pytest.raises(RuntimeError):
        retriever.retrieve("Test query")
    reranker.rerank_with_diagnostics.assert_not_called()
def test_recovery_after_failure(
    hybrid_retriever,
    reranker
):
    retriever=RerankedRetriever(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        candidate_top_k=3,
        default_top_k=2,
        enable_fallback=True
    )
    original_behavior=reranker.rerank_with_diagnostics.side_effect
    reranker.rerank_with_diagnostics.side_effect=RerankerInferenceError(
        "Temporary failure"
    )
    failed=retriever.retrieve_with_diagnostics(
        "Test query"
    )
    assert failed.diagnostics.fallback_used
    reranker.rerank_with_diagnostics.side_effect=original_behavior
    recovered=retriever.retrieve_with_diagnostics(
        "Test query"
    )
    assert recovered.diagnostics.reranking_applied
    assert not recovered.diagnostics.fallback_used
def test_metadata_independence(retriever):
    result=retriever.retrieve_with_diagnostics(
        "Test query"
    )
    result.documents[0].metadata["nested"]["value"]=99
    original=next(
        document
        for document in result.candidates
        if document.chunk_id==result.documents[0].chunk_id
    )
    assert original.metadata["nested"]["value"]==1
def test_combined_diagnostics(retriever):
    result=retriever.retrieve_with_diagnostics(
        "Test query"
    )
    diagnostics=result.diagnostics
    assert diagnostics.candidate_count==3
    assert diagnostics.final_count==2
    assert diagnostics.requested_top_k==2
    assert diagnostics.candidate_top_k==3
    assert diagnostics.hybrid_latency_ms>=0
    assert diagnostics.reranking_latency_ms>=0
    assert diagnostics.total_latency_ms>=diagnostics.hybrid_latency_ms
    assert diagnostics.total_latency_ms>=diagnostics.reranking_latency_ms
    assert diagnostics.reranking_diagnostics is not None
@pytest.mark.parametrize("query",[""," ","\n"])
def test_empty_query(retriever,query):
    with pytest.raises(ValueError):
        retriever.retrieve(query)
@pytest.mark.parametrize("query",[None,123,[]])
def test_invalid_query_type(retriever,query):
    with pytest.raises(TypeError):
        retriever.retrieve(query)
@pytest.mark.parametrize("top_k",[0,-1,True,1.5,4])
def test_invalid_top_k(retriever,top_k):
    with pytest.raises(ValueError):
        retriever.retrieve(
            "Test query",
            top_k=top_k
        )
@pytest.mark.parametrize("source",[""," ","\n"])
def test_empty_source(retriever,source):
    with pytest.raises(ValueError):
        retriever.retrieve(
            "Test query",
            source=source
        )
def test_invalid_source_type(retriever):
    with pytest.raises(TypeError):
        retriever.retrieve(
            "Test query",
            source=123
        )
@pytest.mark.parametrize("candidate_top_k",[0,-1,True,2.5])
def test_invalid_candidate_depth(
    hybrid_retriever,
    reranker,
    candidate_top_k
):
    with pytest.raises(ValueError):
        RerankedRetriever(
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
            candidate_top_k=candidate_top_k
        )
def test_invalid_depth_relationship(
    hybrid_retriever,
    reranker
):
    with pytest.raises(ValueError):
        RerankedRetriever(
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
            candidate_top_k=3,
            default_top_k=5
        )
def test_invalid_enable_flag(
    hybrid_retriever,
    reranker
):
    with pytest.raises(TypeError):
        RerankedRetriever(
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
            enable_reranking="True"
        )
def test_invalid_fallback_flag(
    hybrid_retriever,
    reranker
):
    with pytest.raises(TypeError):
        RerankedRetriever(
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
            enable_fallback=1
        )
def test_invalid_hybrid_retriever(reranker):
    with pytest.raises(TypeError):
        RerankedRetriever(
            hybrid_retriever=object(),
            reranker=reranker
        )
def test_unknown_reranked_document(
    retriever,
    reranker
):
    reranker.rerank_with_diagnostics.side_effect=None
    reranker.rerank_with_diagnostics.return_value=SimpleNamespace(
        documents=[
            RetrievedDocument(
                chunk_id="UNKNOWN",
                page_content="Unknown document",
                score=10.0
            ),
            RetrievedDocument(
                chunk_id="A",
                page_content="Document A",
                score=5.0
            )
        ],
        diagnostics=None
    )
    with pytest.raises(ValueError,match="outside the candidate set"):
        retriever.retrieve("Test query")
def test_duplicate_reranked_documents(
    retriever,
    reranker,
    candidates
):
    reranker.rerank_with_diagnostics.side_effect=None
    reranker.rerank_with_diagnostics.return_value=SimpleNamespace(
        documents=[
            candidates[0],
            candidates[0]
        ],
        diagnostics=None
    )
    with pytest.raises(ValueError,match="duplicate"):
        retriever.retrieve("Test query")
def test_modified_document_content(
    retriever,
    reranker,
    candidates
):
    modified=deepcopy(candidates[0])
    modified.page_content="Modified content"
    reranker.rerank_with_diagnostics.side_effect=None
    reranker.rerank_with_diagnostics.return_value=SimpleNamespace(
        documents=[
            modified,
            candidates[1]
        ],
        diagnostics=None
    )
    with pytest.raises(ValueError,match="modified"):
        retriever.retrieve("Test query")
def test_unexpected_reranked_count(
    retriever,
    reranker
):
    reranker.rerank_with_diagnostics.side_effect=None
    reranker.rerank_with_diagnostics.return_value=SimpleNamespace(
        documents=[],
        diagnostics=None
    )
    with pytest.raises(ValueError,match="Unexpected number"):
        retriever.retrieve("Test query")
def test_from_settings(
    hybrid_retriever,
    reranker
):
    retriever=RerankedRetriever.from_settings(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        candidate_top_k=3,
        default_top_k=2,
        enable_reranking=True,
        enable_fallback=False
    )
    assert retriever.candidate_top_k==3
    assert retriever.default_top_k==2
    assert retriever.enable_reranking
    assert not retriever.enable_fallback

def test_duplicate_hybrid_candidates(
    retriever,
    hybrid_retriever,
    candidates,
    reranker
):
    hybrid_retriever.retrieve_with_diagnostics.side_effect=None
    hybrid_retriever.retrieve_with_diagnostics.return_value=SimpleNamespace(
        documents=[
            candidates[0],
            candidates[0]
        ],
        diagnostics=SimpleNamespace(
            fallback_used=False
        )
    )
    with pytest.raises(ValueError,match="Duplicate candidate"):
        retriever.retrieve("Test query")
    reranker.rerank_with_diagnostics.assert_not_called()
def test_excessive_hybrid_candidates(
    retriever,
    hybrid_retriever,
    candidates
):
    extra=RetrievedDocument(
        chunk_id="D",
        page_content="Document D",
        score=0.005
    )
    hybrid_retriever.retrieve_with_diagnostics.side_effect=None
    hybrid_retriever.retrieve_with_diagnostics.return_value=SimpleNamespace(
        documents=candidates+[extra],
        diagnostics=SimpleNamespace(
            fallback_used=False
        )
    )
    with pytest.raises(ValueError,match="too many candidates"):
        retriever.retrieve("Test query")
def test_invalid_hybrid_candidate_type(
    retriever,
    hybrid_retriever
):
    hybrid_retriever.retrieve_with_diagnostics.side_effect=None
    hybrid_retriever.retrieve_with_diagnostics.return_value=SimpleNamespace(
        documents=["invalid document"],
        diagnostics=SimpleNamespace(
            fallback_used=False
        )
    )
    with pytest.raises(TypeError,match="RetrievedDocument"):
        retriever.retrieve("Test query")
def test_fallback_protects_original_candidates(
    hybrid_retriever,
    reranker
):
    def mutate_then_fail(query,documents,top_k):
        documents[0].page_content="Corrupted content"
        documents[0].score=999.0
        documents[0].metadata["nested"]["value"]=999
        raise RerankerInferenceError(
            "Failure after mutation"
        )
    reranker.rerank_with_diagnostics.side_effect=mutate_then_fail
    retriever=RerankedRetriever(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        candidate_top_k=3,
        default_top_k=2,
        enable_fallback=True
    )
    result=retriever.retrieve_with_diagnostics(
        "Test query"
    )
    assert result.diagnostics.fallback_used
    assert result.documents[0].page_content=="Document A"
    assert result.documents[0].score==0.03
    assert result.documents[0].metadata["nested"]["value"]==1
    assert result.candidates[0].page_content=="Document A"
def test_fallback_does_not_modify_candidate_metadata(
    hybrid_retriever,
    reranker
):
    reranker.rerank_with_diagnostics.side_effect=RerankerInferenceError(
        "Simulated failure"
    )
    retriever=RerankedRetriever(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        candidate_top_k=3,
        default_top_k=2,
        enable_fallback=True
    )
    result=retriever.retrieve_with_diagnostics(
        "Test query"
    )
    assert result.documents[0].metadata["reranking_fallback_used"]
    assert "reranking_fallback_used" not in result.candidates[0].metadata
def test_fewer_candidates_than_requested(
    retriever,
    hybrid_retriever,
    candidates
):
    hybrid_retriever.retrieve_with_diagnostics.side_effect=None
    hybrid_retriever.retrieve_with_diagnostics.return_value=SimpleNamespace(
        documents=candidates[:1],
        diagnostics=SimpleNamespace(
            fallback_used=False
        )
    )
    result=retriever.retrieve_with_diagnostics(
        "Test query",
        top_k=2
    )
    assert len(result.documents)==1
    assert result.diagnostics.candidate_count==1
    assert result.diagnostics.final_count==1
    assert result.diagnostics.reranking_applied

