import json
import logging
from dataclasses import asdict
from unittest.mock import Mock,patch
import pytest
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.hybrid_exceptions import HybridRetrievalError,AllRetrieversFailedError
from app.retrieval.retrieved_document import RetrievedDocument
def create_document(chunk_id,score=0.9):
    return RetrievedDocument(
        chunk_id=chunk_id,
        page_content=f"Document {chunk_id}",
        score=score,
        metadata={"source":"technical-docs"}
    )
@pytest.fixture
def semantic_retriever():
    retriever=Mock()
    retriever.retrieve.return_value=[
        create_document("A",0.92),
        create_document("B",0.87)
    ]
    return retriever
@pytest.fixture
def bm25_retriever():
    retriever=Mock()
    retriever.retrieve.return_value=[
        create_document("B",18.5),
        create_document("C",12.5)
    ]
    return retriever
@pytest.fixture
def hybrid_retriever(semantic_retriever,bm25_retriever):
    return HybridRetriever(
        semantic_retriever,
        bm25_retriever,
        default_top_k=5,
        enable_fallback=True
    )
def test_fallback_disabled_by_default(semantic_retriever,bm25_retriever):
    retriever=HybridRetriever(
        semantic_retriever,
        bm25_retriever,
        default_top_k=5
    )
    assert retriever.enable_fallback is False
@pytest.mark.parametrize("value",[None,0,1,"True",[]])
def test_invalid_fallback_configuration(semantic_retriever,bm25_retriever,value):
    with pytest.raises(ValueError,match="boolean"):
        HybridRetriever(
            semantic_retriever,
            bm25_retriever,
            default_top_k=5,
            enable_fallback=value
        )
@pytest.mark.parametrize("value",[
    (),
    [],
    (Exception,),
    (BaseException,),
    (KeyboardInterrupt,),
    ("RuntimeError",),
    (123,)
])
def test_invalid_fallback_exception_configuration(semantic_retriever,bm25_retriever,value):
    with pytest.raises(ValueError):
        HybridRetriever(
            semantic_retriever,
            bm25_retriever,
            default_top_k=5,
            fallback_exceptions=value
        )
def test_successful_hybrid_retrieval(hybrid_retriever):
    result=hybrid_retriever.retrieve_with_diagnostics("Python functions")
    assert result.diagnostics.fallback_enabled is True
    assert result.diagnostics.fallback_used is False
    assert result.diagnostics.failed_methods==()
    assert result.diagnostics.semantic_status=="success"
    assert result.diagnostics.bm25_status=="success"
    assert result.diagnostics.effective_semantic_weight==0.5
    assert result.diagnostics.effective_bm25_weight==0.5
def test_semantic_failure_fallback(hybrid_retriever,semantic_retriever):
    semantic_retriever.retrieve.side_effect=RuntimeError(
        "Semantic service unavailable"
    )
    result=hybrid_retriever.retrieve_with_diagnostics("Python functions")
    assert [document.chunk_id for document in result.documents]==["B","C"]
    assert result.diagnostics.fallback_used is True
    assert result.diagnostics.failed_methods==("semantic",)
    assert result.diagnostics.semantic_status=="failed"
    assert result.diagnostics.bm25_status=="success"
    assert result.diagnostics.semantic_count==0
    assert result.diagnostics.bm25_count==2
    assert result.diagnostics.effective_semantic_weight==0
    assert result.diagnostics.effective_bm25_weight==1
def test_bm25_failure_fallback(hybrid_retriever,bm25_retriever):
    bm25_retriever.retrieve.side_effect=RuntimeError(
        "BM25 unavailable"
    )
    result=hybrid_retriever.retrieve_with_diagnostics("Python functions")
    assert [document.chunk_id for document in result.documents]==["A","B"]
    assert result.diagnostics.fallback_used is True
    assert result.diagnostics.failed_methods==("bm25",)
    assert result.diagnostics.semantic_status=="success"
    assert result.diagnostics.bm25_status=="failed"
    assert result.diagnostics.effective_semantic_weight==1
    assert result.diagnostics.effective_bm25_weight==0
def test_fallback_score_normalization(hybrid_retriever,semantic_retriever):
    semantic_retriever.retrieve.side_effect=TimeoutError(
        "Semantic timeout"
    )
    result=hybrid_retriever.retrieve_with_diagnostics("Python functions")
    assert result.documents[0].score==pytest.approx(1/61)
    assert result.documents[1].score==pytest.approx(1/62)
    assert result.documents[0].metadata["fusion_weights"]=={
        "semantic":0.0,
        "bm25":1.0
    }
def test_configured_weights_preserved(hybrid_retriever,bm25_retriever):
    bm25_retriever.retrieve.side_effect=RuntimeError("Unavailable")
    result=hybrid_retriever.retrieve_with_diagnostics("Python functions")
    assert result.diagnostics.semantic_weight==0.5
    assert result.diagnostics.bm25_weight==0.5
    assert hybrid_retriever.semantic_weight==0.5
    assert hybrid_retriever.bm25_weight==0.5
def test_both_retrievers_fail(hybrid_retriever,semantic_retriever,bm25_retriever):
    semantic_retriever.retrieve.side_effect=RuntimeError("Semantic failure")
    bm25_retriever.retrieve.side_effect=RuntimeError("BM25 failure")
    with pytest.raises(AllRetrieversFailedError) as captured:
        hybrid_retriever.retrieve("Python functions")
    assert captured.value.failed_methods==("semantic","bm25")
    assert isinstance(captured.value,HybridRetrievalError)
    assert isinstance(captured.value.__cause__,RuntimeError)
def test_strict_semantic_failure(semantic_retriever,bm25_retriever):
    retriever=HybridRetriever(
        semantic_retriever,
        bm25_retriever,
        default_top_k=5,
        enable_fallback=False
    )
    semantic_retriever.retrieve.side_effect=RuntimeError("Semantic failure")
    with pytest.raises(RuntimeError,match="Semantic failure"):
        retriever.retrieve("Python functions")
    bm25_retriever.retrieve.assert_not_called()
def test_strict_bm25_failure(semantic_retriever,bm25_retriever):
    retriever=HybridRetriever(
        semantic_retriever,
        bm25_retriever,
        default_top_k=5,
        enable_fallback=False
    )
    bm25_retriever.retrieve.side_effect=RuntimeError("BM25 failure")
    with pytest.raises(RuntimeError,match="BM25 failure"):
        retriever.retrieve("Python functions")
    semantic_retriever.retrieve.assert_called_once()
def test_empty_results_not_failure(hybrid_retriever,semantic_retriever):
    semantic_retriever.retrieve.return_value=[]
    result=hybrid_retriever.retrieve_with_diagnostics("Python functions")
    assert result.diagnostics.semantic_status=="empty"
    assert result.diagnostics.fallback_used is False
    assert result.diagnostics.failed_methods==()
    assert result.diagnostics.effective_bm25_weight==0.5
def test_both_empty_not_failure(hybrid_retriever,semantic_retriever,bm25_retriever):
    semantic_retriever.retrieve.return_value=[]
    bm25_retriever.retrieve.return_value=[]
    result=hybrid_retriever.retrieve_with_diagnostics("Python functions")
    assert result.documents==[]
    assert result.diagnostics.semantic_status=="empty"
    assert result.diagnostics.bm25_status=="empty"
    assert result.diagnostics.fallback_used is False
def test_failed_and_empty_retrievers(hybrid_retriever,semantic_retriever,bm25_retriever):
    semantic_retriever.retrieve.side_effect=RuntimeError("Unavailable")
    bm25_retriever.retrieve.return_value=[]
    result=hybrid_retriever.retrieve_with_diagnostics("Python functions")
    assert result.documents==[]
    assert result.diagnostics.fallback_used is True
    assert result.diagnostics.semantic_status=="failed"
    assert result.diagnostics.bm25_status=="empty"
def test_disabled_bm25_status(semantic_retriever,bm25_retriever):
    retriever=HybridRetriever(
        semantic_retriever,
        bm25_retriever,
        default_top_k=5,
        semantic_weight=1,
        bm25_weight=0,
        enable_fallback=True
    )
    result=retriever.retrieve_with_diagnostics("Python functions")
    assert result.diagnostics.bm25_status=="disabled"
    assert result.diagnostics.fallback_used is False
    bm25_retriever.retrieve.assert_not_called()
def test_disabled_semantic_status(semantic_retriever,bm25_retriever):
    retriever=HybridRetriever(
        semantic_retriever,
        bm25_retriever,
        default_top_k=5,
        semantic_weight=0,
        bm25_weight=1,
        enable_fallback=True
    )
    result=retriever.retrieve_with_diagnostics("Python functions")
    assert result.diagnostics.semantic_status=="disabled"
    semantic_retriever.retrieve.assert_not_called()
@pytest.mark.parametrize("method",["semantic","bm25"])
def test_only_enabled_retriever_fails(semantic_retriever,bm25_retriever,method):
    retriever=HybridRetriever(
        semantic_retriever,
        bm25_retriever,
        default_top_k=5,
        semantic_weight=1 if method=="semantic" else 0,
        bm25_weight=1 if method=="bm25" else 0,
        enable_fallback=True
    )
    active=semantic_retriever if method=="semantic" else bm25_retriever
    active.retrieve.side_effect=RuntimeError("Unavailable")
    with pytest.raises(AllRetrieversFailedError) as captured:
        retriever.retrieve("Python functions")
    assert captured.value.failed_methods==(method,)
@pytest.mark.parametrize("error_type",[ValueError,TypeError,AttributeError])
def test_programming_errors_not_swallowed(hybrid_retriever,semantic_retriever,error_type):
    semantic_retriever.retrieve.side_effect=error_type("Invalid operation")
    with pytest.raises(error_type,match="Invalid operation"):
        hybrid_retriever.retrieve("Python functions")
@pytest.mark.parametrize("invalid_result",[None,{},(),"invalid"])
def test_invalid_retriever_return_type(hybrid_retriever,semantic_retriever,invalid_result):
    semantic_retriever.retrieve.return_value=invalid_result
    with pytest.raises(TypeError,match="must return a list"):
        hybrid_retriever.retrieve("Python functions")
def test_fusion_error_not_swallowed(hybrid_retriever,bm25_retriever):
    document=create_document("B")
    document.page_content="Conflicting content"
    bm25_retriever.retrieve.return_value=[document]
    with pytest.raises(ValueError,match="Content mismatch"):
        hybrid_retriever.retrieve("Python functions")
def test_recovery_after_failure(hybrid_retriever,semantic_retriever):
    semantic_retriever.retrieve.side_effect=RuntimeError("Temporary failure")
    first=hybrid_retriever.retrieve_with_diagnostics("Python functions")
    semantic_retriever.retrieve.side_effect=None
    second=hybrid_retriever.retrieve_with_diagnostics("Python functions")
    assert first.diagnostics.fallback_used is True
    assert second.diagnostics.fallback_used is False
    assert second.diagnostics.semantic_status=="success"
    assert second.diagnostics.effective_semantic_weight==0.5
def test_failure_logging(hybrid_retriever,semantic_retriever,caplog):
    semantic_retriever.retrieve.side_effect=RuntimeError("Unavailable")
    with caplog.at_level(logging.WARNING):
        hybrid_retriever.retrieve("Python functions")
    assert "retrieval_failed" in caplog.text
    assert "method=semantic" in caplog.text
    assert "hybrid_fallback_used" in caplog.text
def test_fallback_diagnostics_json(hybrid_retriever,semantic_retriever):
    semantic_retriever.retrieve.side_effect=RuntimeError("Unavailable")
    result=hybrid_retriever.retrieve_with_diagnostics("Python functions")
    serialized=json.loads(json.dumps(asdict(result.diagnostics)))
    assert serialized["fallback_used"] is True
    assert serialized["failed_methods"]==["semantic"]
    assert serialized["effective_bm25_weight"]==1.0
def test_custom_operational_exception(semantic_retriever,bm25_retriever):
    class ServiceUnavailableError(Exception):
        pass
    retriever=HybridRetriever(
        semantic_retriever,
        bm25_retriever,
        default_top_k=5,
        enable_fallback=True,
        fallback_exceptions=(ServiceUnavailableError,)
    )
    semantic_retriever.retrieve.side_effect=ServiceUnavailableError("Unavailable")
    result=retriever.retrieve_with_diagnostics("Python functions")
    assert result.diagnostics.fallback_used is True
    assert result.diagnostics.failed_methods==("semantic",)
@pytest.fixture
def mock_settings():
    settings=Mock()
    settings.HYBRID_SEMANTIC_TOP_K=20
    settings.HYBRID_BM25_TOP_K=15
    settings.HYBRID_TOP_K=7
    settings.HYBRID_SEMANTIC_WEIGHT=0.7
    settings.HYBRID_BM25_WEIGHT=0.3
    settings.HYBRID_RRF_K=30
    settings.HYBRID_ENABLE_FALLBACK=True
    return settings
def test_from_settings(semantic_retriever,bm25_retriever,mock_settings):
    with patch(
        "app.retrieval.hybrid_retriever.get_settings",
        return_value=mock_settings
    ):
        retriever=HybridRetriever.from_settings(
            semantic_retriever,
            bm25_retriever
        )
    assert retriever.semantic_top_k==20
    assert retriever.bm25_top_k==15
    assert retriever.default_top_k==7
    assert retriever.semantic_weight==pytest.approx(0.7)
    assert retriever.bm25_weight==pytest.approx(0.3)
    assert retriever.rank_fusion.k==30
    assert retriever.enable_fallback is True
def test_settings_overrides(semantic_retriever,bm25_retriever,mock_settings):
    with patch(
        "app.retrieval.hybrid_retriever.get_settings",
        return_value=mock_settings
    ):
        retriever=HybridRetriever.from_settings(
            semantic_retriever,
            bm25_retriever,
            default_top_k=3,
            enable_fallback=False
        )
    assert retriever.default_top_k==3
    assert retriever.enable_fallback is False
    assert retriever.semantic_top_k==20
def test_invalid_settings_rejected(semantic_retriever,bm25_retriever,mock_settings):
    mock_settings.HYBRID_SEMANTIC_TOP_K=0
    with patch(
        "app.retrieval.hybrid_retriever.get_settings",
        return_value=mock_settings
    ):
        with pytest.raises(ValueError):
            HybridRetriever.from_settings(
                semantic_retriever,
                bm25_retriever
            )
