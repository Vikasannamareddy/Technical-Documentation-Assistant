
import pytest
from unittest.mock import Mock
from app.evaluation.candidate_pool import Candidate,CandidatePool,get_collection_fingerprint
from app.evaluation.dataset import EvaluationQuery
@pytest.fixture
def embedder():
    model=Mock()
    model.dimensions=384
    model.model_name="test_model"
    return model
@pytest.fixture
def vector_store():
    store=Mock()
    store.dimensions=384
    store.embedding_model="test_model"
    store.collection_name="test_collection"
    return store
@pytest.fixture
def pool(embedder,vector_store):
    return CandidatePool(embedder,vector_store)
@pytest.fixture
def query():
    return EvaluationQuery(
        query_id="PY01",
        query="How do Python functions work?",
        framework="python",
        expected_topic="control_flow_and_functions",
        keyword_groups=(("function",),),
        answerable=True
    )
@pytest.fixture
def ood_query():
    return EvaluationQuery(
        query_id="OOD01",
        query="How do I cook biryani?",
        framework="other",
        expected_topic="",
        keyword_groups=(),
        answerable=False
    )
def make_candidate(chunk_id,score,method):
    return Candidate(
        chunk_id=chunk_id,
        page_content="Example Python documentation",
        source="https://docs.python.org/3.11/tutorial/controlflow.html",
        framework="python",
        topic="control_flow_and_functions",
        score=score,
        retrieval_methods=[method]
    )
def test_pool_initialization(pool):
    assert pool is not None
def test_dimension_mismatch(embedder,vector_store):
    vector_store.dimensions=768
    with pytest.raises(ValueError):
        CandidatePool(embedder,vector_store)
def test_model_mismatch(embedder,vector_store):
    vector_store.embedding_model="different_model"
    with pytest.raises(ValueError):
        CandidatePool(embedder,vector_store)
def test_unique_candidates(pool,query,monkeypatch):
    monkeypatch.setattr(pool,"_semantic_candidates",Mock(return_value=[
        make_candidate("a",0.8,"semantic"),
        make_candidate("b",0.7,"semantic")
    ]))
    monkeypatch.setattr(pool,"_topic_candidates",Mock(return_value=[
        make_candidate("c",0.6,"topic_filtered")
    ]))
    result=pool.generate(query,[0.1]*384,2,1)
    assert len(result.candidates)==3
def test_duplicate_candidates_merged(pool,query,monkeypatch):
    monkeypatch.setattr(pool,"_semantic_candidates",Mock(return_value=[
        make_candidate("a",0.8,"semantic")
    ]))
    monkeypatch.setattr(pool,"_topic_candidates",Mock(return_value=[
        make_candidate("a",0.8,"topic_filtered")
    ]))
    result=pool.generate(query,[0.1]*384,1,1)
    assert len(result.candidates)==1
    assert set(result.candidates[0].retrieval_methods)=={
        "semantic","topic_filtered"
    }
def test_candidate_sorting(pool,query,monkeypatch):
    monkeypatch.setattr(pool,"_semantic_candidates",Mock(return_value=[
        make_candidate("a",0.5,"semantic"),
        make_candidate("b",0.9,"semantic")
    ]))
    monkeypatch.setattr(pool,"_topic_candidates",Mock(return_value=[
        make_candidate("c",0.7,"topic_filtered")
    ]))
    result=pool.generate(query,[0.1]*384,2,1)
    assert [item.chunk_id for item in result.candidates]==["b","c","a"]
def test_ood_skips_topic_search(pool,ood_query,monkeypatch):
    semantic=Mock(return_value=[
        make_candidate("a",0.1,"semantic")
    ])
    topic=Mock(return_value=[])
    monkeypatch.setattr(pool,"_semantic_candidates",semantic)
    monkeypatch.setattr(pool,"_topic_candidates",topic)
    result=pool.generate(ood_query,[0.1]*384,1,1)
    assert len(result.candidates)==1
    topic.assert_not_called()
def test_empty_candidate_results(pool,query,monkeypatch):
    monkeypatch.setattr(pool,"_semantic_candidates",Mock(return_value=[]))
    monkeypatch.setattr(pool,"_topic_candidates",Mock(return_value=[]))
    result=pool.generate(query,[0.1]*384,5,3)
    assert result.candidates==[]
@pytest.mark.parametrize("semantic_k,topic_k",[(0,3),(5,0),(-1,3),(5,-1)])
def test_invalid_candidate_limits(pool,query,semantic_k,topic_k):
    with pytest.raises(ValueError):
        pool.generate(query,[0.1]*384,semantic_k,topic_k)
def test_fingerprint_deterministic(vector_store):
    point=Mock()
    point.payload={
        "chunk_id":"a",
        "page_content":"Python documentation",
        "source":"source",
        "framework":"python",
        "topic":"functions",
        "embedding_model":"test_model"
    }
    vector_store.client.scroll.return_value=([point],None)
    first=get_collection_fingerprint(vector_store)
    second=get_collection_fingerprint(vector_store)
    assert first==second
    assert len(first)==64
def test_fingerprint_changes_with_content(vector_store):
    point=Mock()
    point.payload={
        "chunk_id":"a",
        "page_content":"Original content",
        "source":"source",
        "framework":"python",
        "topic":"functions",
        "embedding_model":"test_model"
    }
    vector_store.client.scroll.return_value=([point],None)
    first=get_collection_fingerprint(vector_store)
    point.payload["page_content"]="Updated content"
    second=get_collection_fingerprint(vector_store)
    assert first!=second
