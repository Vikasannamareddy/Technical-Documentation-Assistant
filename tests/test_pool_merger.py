from copy import deepcopy
import pytest
from app.evaluation.pool_merger import merge_retrieval_candidates
from app.retrieval.retrieved_document import RetrievedDocument
@pytest.fixture
def candidates():
    return [
        {
            "chunk_id":"D1",
            "page_content":"Python functions",
            "source":"python-docs",
            "framework":"python",
            "topic":"functions",
            "score":0.85,
            "retrieval_methods":["semantic"]
        }
    ]
def create_result(chunk_id="D1",content="Python functions",score=5.5):
    return RetrievedDocument(
        chunk_id=chunk_id,
        page_content=content,
        score=score,
        metadata={
            "source":"python-docs",
            "framework":"python",
            "topic":"functions"
        }
    )
def test_merge_existing_candidate(candidates):
    merged,added=merge_retrieval_candidates(
        candidates,[create_result()],"bm25"
    )
    assert added==0
    assert len(merged)==1
    assert merged[0]["retrieval_methods"]==["semantic","bm25"]
def test_add_new_candidate(candidates):
    merged,added=merge_retrieval_candidates(
        candidates,[create_result("D2","Python classes")],"bm25"
    )
    assert added==1
    assert len(merged)==2
    assert merged[1]["chunk_id"]=="D2"
def test_preserve_original_score(candidates):
    merged,added=merge_retrieval_candidates(
        candidates,[create_result(score=15.0)],"bm25"
    )
    assert merged[0]["score"]==0.85
    assert merged[0]["retrieval_scores"]["bm25"]==15.0
def test_record_retrieval_rank(candidates):
    results=[
        create_result("D2","Python classes"),
        create_result()
    ]
    merged,added=merge_retrieval_candidates(candidates,results,"bm25")
    assert merged[0]["retrieval_ranks"]["bm25"]==2
    assert merged[1]["retrieval_ranks"]["bm25"]==1
def test_original_candidates_not_modified(candidates):
    original=deepcopy(candidates)
    merge_retrieval_candidates(candidates,[create_result()],"bm25")
    assert candidates==original
def test_duplicate_method_prevention(candidates):
    merged,added=merge_retrieval_candidates(
        candidates,[create_result()],"bm25"
    )
    merged_again,added_again=merge_retrieval_candidates(
        merged,[create_result()],"bm25"
    )
    assert added_again==0
    assert merged_again[0]["retrieval_methods"].count("bm25")==1
def test_no_retrieved_documents(candidates):
    merged,added=merge_retrieval_candidates(candidates,[],"bm25")
    assert merged==candidates
    assert added==0
def test_empty_existing_pool():
    merged,added=merge_retrieval_candidates([], [create_result()],"bm25")
    assert added==1
    assert len(merged)==1
def test_content_mismatch(candidates):
    with pytest.raises(ValueError,match="content mismatch"):
        merge_retrieval_candidates(
            candidates,[create_result(content="Different content")],"bm25"
        )
def test_duplicate_existing_candidates(candidates):
    with pytest.raises(ValueError,match="Duplicate existing"):
        merge_retrieval_candidates(candidates+candidates,[],"bm25")
def test_duplicate_retrieved_documents(candidates):
    with pytest.raises(ValueError,match="Duplicate retrieved"):
        merge_retrieval_candidates(
            candidates,[create_result(),create_result()],"bm25"
        )
@pytest.mark.parametrize("score",[float("nan"),float("inf"),float("-inf")])
def test_invalid_score(candidates,score):
    with pytest.raises(ValueError,match="Invalid retrieval score"):
        merge_retrieval_candidates(
            candidates,[create_result(score=score)],"bm25"
        )
@pytest.mark.parametrize("chunk_id",[""," ",None])
def test_invalid_chunk_id(candidates,chunk_id):
    with pytest.raises(ValueError,match="invalid chunk ID"):
        merge_retrieval_candidates(
            candidates,[create_result(chunk_id=chunk_id)],"bm25"
        )
@pytest.mark.parametrize("method",[""," ",None])
def test_invalid_method(candidates,method):
    with pytest.raises(ValueError,match="Retrieval method"):
        merge_retrieval_candidates(candidates,[],method)
def test_multiple_retrieval_methods(candidates):
    merged,added=merge_retrieval_candidates(
        candidates,[create_result(score=10.0)],"bm25"
    )
    merged,added=merge_retrieval_candidates(
        merged,[create_result(score=0.03)],"hybrid"
    )
    assert merged[0]["retrieval_methods"]==["semantic","bm25","hybrid"]
    assert merged[0]["retrieval_scores"]["bm25"]==10.0
    assert merged[0]["retrieval_scores"]["hybrid"]==0.03
