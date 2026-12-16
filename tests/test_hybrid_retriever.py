from dataclasses import FrozenInstanceError,asdict
from unittest.mock import Mock,patch
import pytest
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.retrieved_document import RetrievedDocument
from app.retrieval.retrieval_result import RetrievalDiagnostics,HybridRetrievalResult
def create_document(chunk_id,score=0.9):
    return RetrievedDocument(
        chunk_id=chunk_id,
        page_content=f"Document {chunk_id}",
        score=score,
        metadata={
            "source":"technical-docs",
            "framework":"python",
            "topic":"functions"
        }
    )
@pytest.fixture
def semantic_retriever():
    retriever=Mock()
    retriever.retrieve.return_value=[
        create_document("A",0.92),
        create_document("B",0.87),
        create_document("C",0.79)
    ]
    return retriever
@pytest.fixture
def bm25_retriever():
    retriever=Mock()
    retriever.retrieve.return_value=[
        create_document("B",18.5),
        create_document("D",15.2),
        create_document("A",12.1)
    ]
    return retriever
@pytest.fixture
def hybrid_retriever(semantic_retriever,bm25_retriever):
    return HybridRetriever(
        semantic_retriever=semantic_retriever,
        bm25_retriever=bm25_retriever,
        default_top_k=5
    )
def test_default_configuration(hybrid_retriever):
    assert hybrid_retriever.semantic_top_k==10
    assert hybrid_retriever.bm25_top_k==10
    assert hybrid_retriever.default_top_k==5
    assert hybrid_retriever.semantic_weight==0.5
    assert hybrid_retriever.bm25_weight==0.5
    assert hybrid_retriever.rank_fusion.k==60
def test_default_top_k_from_settings(semantic_retriever,bm25_retriever):
    with patch("app.retrieval.hybrid_retriever.get_settings") as settings:
        settings.return_value.RETRIEVAL_TOP_K=7
        retriever=HybridRetriever(
            semantic_retriever,
            bm25_retriever
        )
        assert retriever.default_top_k==7
def test_custom_configuration(semantic_retriever,bm25_retriever):
    retriever=HybridRetriever(
        semantic_retriever,
        bm25_retriever,
        semantic_top_k=20,
        bm25_top_k=15,
        default_top_k=3,
        semantic_weight=0.7,
        bm25_weight=0.3,
        rrf_k=30
    )
    assert retriever.semantic_top_k==20
    assert retriever.bm25_top_k==15
    assert retriever.default_top_k==3
    assert retriever.semantic_weight==pytest.approx(0.7)
    assert retriever.bm25_weight==pytest.approx(0.3)
    assert retriever.rank_fusion.k==30
def test_weight_normalization(semantic_retriever,bm25_retriever):
    retriever=HybridRetriever(
        semantic_retriever,
        bm25_retriever,
        default_top_k=5,
        semantic_weight=7,
        bm25_weight=3
    )
    assert retriever.semantic_weight==pytest.approx(0.7)
    assert retriever.bm25_weight==pytest.approx(0.3)
@pytest.mark.parametrize("field",[
    "semantic_top_k",
    "bm25_top_k",
    "default_top_k"
])
@pytest.mark.parametrize("value",[0,-1,True,1.5,"5"])
def test_invalid_constructor_top_k(semantic_retriever,bm25_retriever,field,value):
    arguments={"default_top_k":5}
    arguments[field]=value
    with pytest.raises(ValueError):
        HybridRetriever(
            semantic_retriever,
            bm25_retriever,
            **arguments
        )
@pytest.mark.parametrize("field",["semantic_weight","bm25_weight"])
@pytest.mark.parametrize("value",[-1,float("nan"),float("inf"),True,"0.5",None])
def test_invalid_weights(semantic_retriever,bm25_retriever,field,value):
    arguments={"default_top_k":5}
    arguments[field]=value
    with pytest.raises(ValueError):
        HybridRetriever(
            semantic_retriever,
            bm25_retriever,
            **arguments
        )
def test_zero_total_weight(semantic_retriever,bm25_retriever):
    with pytest.raises(ValueError,match="Total retrieval weight"):
        HybridRetriever(
            semantic_retriever,
            bm25_retriever,
            default_top_k=5,
            semantic_weight=0,
            bm25_weight=0
        )
def test_weight_sum_overflow(semantic_retriever,bm25_retriever):
    with pytest.raises(ValueError,match="Total retrieval weight"):
        HybridRetriever(
            semantic_retriever,
            bm25_retriever,
            default_top_k=5,
            semantic_weight=1.7e308,
            bm25_weight=1.7e308
        )
@pytest.mark.parametrize("rrf_k",[0,-1,True,1.5,"60"])
def test_invalid_rrf_constant(semantic_retriever,bm25_retriever,rrf_k):
    with pytest.raises(ValueError):
        HybridRetriever(
            semantic_retriever,
            bm25_retriever,
            default_top_k=5,
            rrf_k=rrf_k
        )
def test_hybrid_ranking(hybrid_retriever):
    results=hybrid_retriever.retrieve("Python functions")
    assert [document.chunk_id for document in results]==[
        "B","A","D","C"
    ]
def test_hybrid_scores(hybrid_retriever):
    results=hybrid_retriever.retrieve("Python functions")
    expected_scores={
        "A":0.5/61+0.5/63,
        "B":0.5/62+0.5/61,
        "C":0.5/63,
        "D":0.5/62
    }
    for document in results:
        assert document.score==pytest.approx(
            expected_scores[document.chunk_id]
        )
def test_retrieve_return_type(hybrid_retriever):
    results=hybrid_retriever.retrieve("Python functions")
    assert isinstance(results,list)
    assert all(
        isinstance(document,RetrievedDocument)
        for document in results
    )
def test_retrieve_with_diagnostics_type(hybrid_retriever):
    result=hybrid_retriever.retrieve_with_diagnostics("Python functions")
    assert isinstance(result,HybridRetrievalResult)
    assert isinstance(result.diagnostics,RetrievalDiagnostics)
def test_top_k_selection(hybrid_retriever):
    results=hybrid_retriever.retrieve(
        "Python functions",
        top_k=2
    )
    assert [document.chunk_id for document in results]==["B","A"]
def test_default_candidate_depth(hybrid_retriever,semantic_retriever,bm25_retriever):
    hybrid_retriever.retrieve("Python functions")
    semantic_retriever.retrieve.assert_called_once_with(
        query="Python functions",
        top_k=10,
        source=None
    )
    bm25_retriever.retrieve.assert_called_once_with(
        query="Python functions",
        top_k=10,
        source=None
    )
def test_dynamic_candidate_depth(hybrid_retriever,semantic_retriever,bm25_retriever):
    result=hybrid_retriever.retrieve_with_diagnostics(
        "Python functions",
        top_k=20
    )
    semantic_retriever.retrieve.assert_called_once_with(
        query="Python functions",
        top_k=20,
        source=None
    )
    bm25_retriever.retrieve.assert_called_once_with(
        query="Python functions",
        top_k=20,
        source=None
    )
    assert result.diagnostics.semantic_top_k==20
    assert result.diagnostics.bm25_top_k==20
def test_query_whitespace_normalization(hybrid_retriever,semantic_retriever):
    result=hybrid_retriever.retrieve_with_diagnostics(
        "  Python functions  "
    )
    assert result.query=="Python functions"
    semantic_retriever.retrieve.assert_called_once_with(
        query="Python functions",
        top_k=10,
        source=None
    )
@pytest.mark.parametrize("query",[""," ","\n\t"])
def test_empty_query(hybrid_retriever,query):
    with pytest.raises(ValueError):
        hybrid_retriever.retrieve(query)
@pytest.mark.parametrize("query",[None,123,[],True])
def test_invalid_query_type(hybrid_retriever,query):
    with pytest.raises(TypeError):
        hybrid_retriever.retrieve(query)
@pytest.mark.parametrize("top_k",[0,-1,True,1.5,"5"])
def test_invalid_top_k(hybrid_retriever,top_k):
    with pytest.raises(ValueError):
        hybrid_retriever.retrieve(
            "Python functions",
            top_k=top_k
        )
@pytest.mark.parametrize("source",[""," ",123,True])
def test_invalid_source(hybrid_retriever,source):
    with pytest.raises(ValueError):
        hybrid_retriever.retrieve(
            "Python functions",
            source=source
        )
def test_source_forwarding(hybrid_retriever,semantic_retriever,bm25_retriever):
    hybrid_retriever.retrieve(
        "Python functions",
        source="technical-docs"
    )
    semantic_retriever.retrieve.assert_called_once_with(
        query="Python functions",
        top_k=10,
        source="technical-docs"
    )
    bm25_retriever.retrieve.assert_called_once_with(
        query="Python functions",
        top_k=10,
        source="technical-docs"
    )
def test_invalid_query_does_not_call_retrievers(hybrid_retriever,semantic_retriever,bm25_retriever):
    with pytest.raises(ValueError):
        hybrid_retriever.retrieve("")
    semantic_retriever.retrieve.assert_not_called()
    bm25_retriever.retrieve.assert_not_called()
def test_empty_semantic_results(hybrid_retriever,semantic_retriever):
    semantic_retriever.retrieve.return_value=[]
    result=hybrid_retriever.retrieve_with_diagnostics("Python functions")
    assert [document.chunk_id for document in result.documents]==[
        "B","D","A"
    ]
    assert result.diagnostics.semantic_count==0
    assert result.diagnostics.overlap_count==0
def test_empty_bm25_results(hybrid_retriever,bm25_retriever):
    bm25_retriever.retrieve.return_value=[]
    result=hybrid_retriever.retrieve_with_diagnostics("Python functions")
    assert [document.chunk_id for document in result.documents]==[
        "A","B","C"
    ]
    assert result.diagnostics.bm25_count==0
    assert result.diagnostics.overlap_count==0
def test_both_retrievers_empty(hybrid_retriever,semantic_retriever,bm25_retriever):
    semantic_retriever.retrieve.return_value=[]
    bm25_retriever.retrieve.return_value=[]
    result=hybrid_retriever.retrieve_with_diagnostics("Python functions")
    assert result.documents==[]
    assert result.diagnostics.unique_candidate_count==0
    assert result.diagnostics.final_count==0
def test_semantic_only(semantic_retriever,bm25_retriever):
    retriever=HybridRetriever(
        semantic_retriever,
        bm25_retriever,
        default_top_k=5,
        semantic_weight=1,
        bm25_weight=0
    )
    result=retriever.retrieve_with_diagnostics("Python functions")
    bm25_retriever.retrieve.assert_not_called()
    assert result.diagnostics.bm25_latency_ms==0
    assert result.diagnostics.bm25_count==0
    assert result.diagnostics.bm25_top_k==0
    assert [document.chunk_id for document in result.documents]==[
        "A","B","C"
    ]
def test_bm25_only(semantic_retriever,bm25_retriever):
    retriever=HybridRetriever(
        semantic_retriever,
        bm25_retriever,
        default_top_k=5,
        semantic_weight=0,
        bm25_weight=1
    )
    result=retriever.retrieve_with_diagnostics("Python functions")
    semantic_retriever.retrieve.assert_not_called()
    assert result.diagnostics.semantic_latency_ms==0
    assert result.diagnostics.semantic_count==0
    assert result.diagnostics.semantic_top_k==0
    assert [document.chunk_id for document in result.documents]==[
        "B","D","A"
    ]
def test_weighted_hybrid_ranking(semantic_retriever,bm25_retriever):
    retriever=HybridRetriever(
        semantic_retriever,
        bm25_retriever,
        default_top_k=5,
        semantic_weight=0.7,
        bm25_weight=0.3
    )
    results=retriever.retrieve("Python functions")
    assert [document.chunk_id for document in results]==[
        "A","B","C","D"
    ]
def test_candidate_diagnostics(hybrid_retriever):
    result=hybrid_retriever.retrieve_with_diagnostics(
        "Python functions",
        top_k=2
    )
    diagnostics=result.diagnostics
    assert diagnostics.semantic_count==3
    assert diagnostics.bm25_count==3
    assert diagnostics.overlap_count==2
    assert diagnostics.unique_candidate_count==4
    assert diagnostics.final_count==2
    assert diagnostics.final_top_k==2
def test_unique_chunk_ids(hybrid_retriever):
    documents=hybrid_retriever.retrieve("Python functions")
    chunk_ids=[document.chunk_id for document in documents]
    assert len(chunk_ids)==len(set(chunk_ids))
def test_latency_diagnostics(hybrid_retriever):
    result=hybrid_retriever.retrieve_with_diagnostics("Python functions")
    diagnostics=result.diagnostics
    assert diagnostics.semantic_latency_ms>=0
    assert diagnostics.bm25_latency_ms>=0
    assert diagnostics.fusion_latency_ms>=0
    assert diagnostics.total_latency_ms>=(
        diagnostics.semantic_latency_ms+
        diagnostics.bm25_latency_ms+
        diagnostics.fusion_latency_ms
    )
def test_diagnostics_serialization(hybrid_retriever):
    result=hybrid_retriever.retrieve_with_diagnostics("Python functions")
    diagnostics=asdict(result.diagnostics)
    assert diagnostics["semantic_count"]==3
    assert diagnostics["bm25_count"]==3
    assert diagnostics["final_count"]==4
    assert diagnostics["rrf_k"]==60
def test_diagnostics_immutable(hybrid_retriever):
    result=hybrid_retriever.retrieve_with_diagnostics("Python functions")
    with pytest.raises(FrozenInstanceError):
        result.diagnostics.total_latency_ms=0
def test_diagnostics_independent_between_requests(hybrid_retriever):
    first=hybrid_retriever.retrieve_with_diagnostics(
        "Python functions",
        top_k=1
    )
    second=hybrid_retriever.retrieve_with_diagnostics(
        "Python classes",
        top_k=3
    )
    assert first.diagnostics.final_count==1
    assert second.diagnostics.final_count==3
    assert first.diagnostics is not second.diagnostics
def test_metadata_preservation(hybrid_retriever):
    document=hybrid_retriever.retrieve("Python functions")[0]
    assert document.metadata["source"]=="technical-docs"
    assert document.metadata["framework"]=="python"
    assert document.metadata["retrieval_method"]=="rrf"
    assert document.metadata["retrieval_ranks"]=={
        "semantic":2,
        "bm25":1
    }
    assert document.metadata["retrieval_scores"]=={
        "semantic":0.87,
        "bm25":18.5
    }
def test_original_documents_not_modified(hybrid_retriever,semantic_retriever,bm25_retriever):
    hybrid_retriever.retrieve("Python functions")
    for retriever in [semantic_retriever,bm25_retriever]:
        for document in retriever.retrieve.return_value:
            assert "fusion_score" not in document.metadata
            assert "fusion_rank" not in document.metadata
def test_semantic_failure_propagates(hybrid_retriever,semantic_retriever,bm25_retriever):
    semantic_retriever.retrieve.side_effect=RuntimeError(
        "Semantic retrieval failed"
    )
    with pytest.raises(RuntimeError,match="Semantic retrieval failed"):
        hybrid_retriever.retrieve("Python functions")
    bm25_retriever.retrieve.assert_not_called()
def test_bm25_failure_propagates(hybrid_retriever,bm25_retriever):
    bm25_retriever.retrieve.side_effect=RuntimeError(
        "BM25 retrieval failed"
    )
    with pytest.raises(RuntimeError,match="BM25 retrieval failed"):
        hybrid_retriever.retrieve("Python functions")
def test_fusion_consistency_failure_propagates(hybrid_retriever,bm25_retriever):
    document=create_document("A")
    document.page_content="Different content"
    bm25_retriever.retrieve.return_value=[document]
    with pytest.raises(ValueError,match="Content mismatch"):
        hybrid_retriever.retrieve("Python functions")
def test_duplicate_input_chunk_rejected(hybrid_retriever,semantic_retriever):
    semantic_retriever.retrieve.return_value=[
        create_document("A"),
        create_document("A")
    ]
    with pytest.raises(ValueError,match="Duplicate chunk"):
        hybrid_retriever.retrieve("Python functions")
