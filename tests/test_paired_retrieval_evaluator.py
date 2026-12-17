from unittest.mock import Mock
import pytest
from app.evaluation.paired_retrieval_evaluator import PairedRetrievalEvaluator
@pytest.fixture
def retrievers():
    return {
        name:Mock()
        for name in [
            "semantic",
            "bm25",
            "hybrid",
            "reranked"
        ]
    }
@pytest.fixture
def evaluator(retrievers):
    return PairedRetrievalEvaluator(
        retrievers=retrievers,
        k_values=[1,3,5,10],
        allow_partial=True
    )
def test_valid_configuration(evaluator):
    assert evaluator.k_values==[1,3,5,10]
def test_missing_method(retrievers):
    retrievers.pop("reranked")
    with pytest.raises(ValueError):
        PairedRetrievalEvaluator(
            retrievers=retrievers
        )
def test_unexpected_method(retrievers):
    retrievers["unknown"]=Mock()
    with pytest.raises(ValueError):
        PairedRetrievalEvaluator(
            retrievers=retrievers
        )
def test_identical_candidate_sets():
    PairedRetrievalEvaluator.validate_candidate_sets(
        ["A","B","C"],
        ["A","B","C"]
    )
def test_reordered_candidate_sets():
    PairedRetrievalEvaluator.validate_candidate_sets(
        ["A","B","C"],
        ["C","A","B"]
    )
def test_empty_candidate_sets():
    PairedRetrievalEvaluator.validate_candidate_sets(
        [],
        []
    )
def test_different_candidate_counts():
    with pytest.raises(ValueError,match="counts differ"):
        PairedRetrievalEvaluator.validate_candidate_sets(
            ["A","B","C"],
            ["A","B"]
        )
def test_different_candidate_sets():
    with pytest.raises(ValueError,match="Candidate sets differ"):
        PairedRetrievalEvaluator.validate_candidate_sets(
            ["A","B","C"],
            ["A","B","D"]
        )
def test_duplicate_hybrid_ids():
    with pytest.raises(ValueError,match="duplicate"):
        PairedRetrievalEvaluator.validate_candidate_sets(
            ["A","A"],
            ["A","B"]
        )
def test_duplicate_reranked_ids():
    with pytest.raises(ValueError,match="duplicate"):
        PairedRetrievalEvaluator.validate_candidate_sets(
            ["A","B"],
            ["A","A"]
        )
def test_rank_movements():
    movements=PairedRetrievalEvaluator.calculate_rank_movements(
        ["A","B","C"],
        ["C","A","B"]
    )
    assert movements==[
        {
            "chunk_id":"C",
            "original_rank":3,
            "reranked_rank":1,
            "rank_change":2
        },
        {
            "chunk_id":"A",
            "original_rank":1,
            "reranked_rank":2,
            "rank_change":-1
        },
        {
            "chunk_id":"B",
            "original_rank":2,
            "reranked_rank":3,
            "rank_change":-1
        }
    ]
def test_unchanged_rank_movements():
    movements=PairedRetrievalEvaluator.calculate_rank_movements(
        ["A","B"],
        ["A","B"]
    )
    assert all(
        item["rank_change"]==0
        for item in movements
    )
def test_empty_rank_movements():
    assert PairedRetrievalEvaluator.calculate_rank_movements(
        [],
        []
    )==[]
def test_top_k_promotions():
    result=PairedRetrievalEvaluator.calculate_top_k_changes(
        ["A","B","C","D","E"],
        ["D","E","A","B","C"],
        k=3
    )
    assert result["promoted_ids"]==["D","E"]
    assert result["removed_ids"]==["B","C"]
    assert result["promoted_count"]==2
    assert result["removed_count"]==2
    assert result["overlap_count"]==1
    assert result["jaccard_similarity"]==pytest.approx(0.2)
def test_top_k_same_documents_different_order():
    result=PairedRetrievalEvaluator.calculate_top_k_changes(
        ["A","B","C"],
        ["B","A","C"],
        k=2
    )
    assert result["promoted_count"]==0
    assert result["removed_count"]==0
    assert result["jaccard_similarity"]==1.0
    assert not result["exact_order_match"]
def test_top_k_identical_order():
    result=PairedRetrievalEvaluator.calculate_top_k_changes(
        ["A","B"],
        ["A","B"],
        k=2
    )
    assert result["exact_order_match"]
def test_top_k_larger_than_candidates():
    result=PairedRetrievalEvaluator.calculate_top_k_changes(
        ["A","B"],
        ["B","A"],
        k=10
    )
    assert result["overlap_count"]==2
    assert result["promoted_count"]==0
def test_empty_top_k():
    result=PairedRetrievalEvaluator.calculate_top_k_changes(
        [],
        [],
        k=5
    )
    assert result["jaccard_similarity"]==1.0
    assert result["exact_order_match"]
@pytest.mark.parametrize("k",[0,-1,True,1.5])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        PairedRetrievalEvaluator.calculate_top_k_changes(
            ["A"],
            ["A"],
            k=k
        )
def test_positive_metric_delta():
    result=PairedRetrievalEvaluator.calculate_metric_delta(
        0.5,
        0.75
    )
    assert result["absolute_change"]==pytest.approx(0.25)
    assert result["relative_change_percent"]==pytest.approx(50.0)
def test_negative_metric_delta():
    result=PairedRetrievalEvaluator.calculate_metric_delta(
        0.8,
        0.6
    )
    assert result["absolute_change"]==pytest.approx(-0.2)
    assert result["relative_change_percent"]==pytest.approx(-25.0)
def test_zero_baseline():
    result=PairedRetrievalEvaluator.calculate_metric_delta(
        0.0,
        0.5
    )
    assert result["relative_change_percent"] is None
@pytest.mark.parametrize("key",[
    "retrieved_ids",
    "retrieved_chunk_ids",
    "chunk_ids"
])
def test_get_ranked_ids(key):
    assert PairedRetrievalEvaluator.get_ranked_ids(
        {key:["A","B"]}
    )==["A","B"]
def test_missing_ranked_ids():
    with pytest.raises(KeyError):
        PairedRetrievalEvaluator.get_ranked_ids({})
def test_invalid_ranked_ids():
    with pytest.raises(TypeError):
        PairedRetrievalEvaluator.get_ranked_ids(
            {"retrieved_ids":"A"}
        )
def test_add_paired_analysis(evaluator):
    report={
        "results":[
            {
                "query_id":"PY01",
                "query":"Python functions",
                "answerable":True,
                "methods":{
                    "hybrid":{
                        "retrieved_ids":["A","B","C"]
                    },
                    "reranked":{
                        "retrieved_ids":["C","A","B"]
                    }
                }
            }
        ]
    }
    result=evaluator.add_paired_analysis(report)
    analysis=result["paired_analysis"]
    assert analysis["all_candidate_sets_equal"]
    assert analysis["validated_queries"]==1
    assert analysis["queries"][0]["candidate_count"]==3
    assert analysis["queries"][0]["top_k_changes"]["1"]["promoted_ids"]==["C"]
def test_paired_analysis_rejects_different_candidates(evaluator):
    report={
        "results":[
            {
                "query_id":"PY01",
                "query":"Python functions",
                "answerable":True,
                "methods":{
                    "hybrid":{
                        "retrieved_ids":["A","B"]
                    },
                    "reranked":{
                        "retrieved_ids":["A","C"]
                    }
                }
            }
        ]
    }
    with pytest.raises(ValueError):
        evaluator.add_paired_analysis(report)
