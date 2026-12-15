
import math
import pytest
from app.evaluation.advanced_metrics import (
    validate_k,
    validate_grades,
    get_ranked_grades,
    get_binary_relevance,
    hit_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
    dcg_at_k,
    idcg_at_k,
    ndcg_at_k,
    average_precision_at_k,
    judgment_coverage_at_k,
    calculate_ranking_metrics,
    aggregate_ranking_metrics
)
@pytest.fixture
def relevance_map():
    return {"a":3,"b":2,"c":1,"d":0,"e":3}
def test_ranked_grades(relevance_map):
    assert get_ranked_grades(["a","d","b"],relevance_map,3)==[3,0,2]
def test_unknown_chunk_grade(relevance_map):
    assert get_ranked_grades(["unknown"],relevance_map,1)==[0]
def test_binary_relevance(relevance_map):
    assert get_binary_relevance(["a","b","c","d"],relevance_map,4)==[True,True,False,False]
def test_binary_relevance_custom_threshold(relevance_map):
    assert get_binary_relevance(["a","b","c"],relevance_map,3,3)==[True,False,False]
def test_hit_success(relevance_map):
    assert hit_at_k(["d","a"],relevance_map,2)==1.0
def test_hit_failure(relevance_map):
    assert hit_at_k(["c","d"],relevance_map,2)==0.0
def test_precision(relevance_map):
    assert precision_at_k(["a","d","b"],relevance_map,3)==pytest.approx(2/3)
def test_precision_short_results(relevance_map):
    assert precision_at_k(["a"],relevance_map,5)==0.2
def test_recall(relevance_map):
    assert recall_at_k(["a","b"],relevance_map,2)==pytest.approx(2/3)
def test_recall_all_relevant(relevance_map):
    assert recall_at_k(["a","b","e"],relevance_map,3)==1.0
def test_recall_no_relevant():
    assert recall_at_k(["a"],{"a":0},1)==0.0
def test_reciprocal_rank_first(relevance_map):
    assert reciprocal_rank_at_k(["a","d"],relevance_map,2)==1.0
def test_reciprocal_rank_third(relevance_map):
    assert reciprocal_rank_at_k(["d","c","a"],relevance_map,3)==pytest.approx(1/3)
def test_reciprocal_rank_missing(relevance_map):
    assert reciprocal_rank_at_k(["d","c"],relevance_map,2)==0.0
def test_dcg():
    expected=7+3/math.log2(3)
    assert dcg_at_k([3,2],2)==pytest.approx(expected)
def test_dcg_zero():
    assert dcg_at_k([0,0,0],3)==0.0
def test_idcg(relevance_map):
    expected=dcg_at_k([3,3,2,1,0],5)
    assert idcg_at_k(relevance_map,5)==pytest.approx(expected)
def test_ndcg_ideal(relevance_map):
    assert ndcg_at_k(["a","e","b","c","d"],relevance_map,5)==1.0
def test_ndcg_poor_ranking(relevance_map):
    assert ndcg_at_k(["d","c","b","a","e"],relevance_map,5)<1.0
def test_ndcg_no_gain():
    assert ndcg_at_k(["a"],{"a":0},1)==0.0
def test_ndcg_uses_complete_pool(relevance_map):
    assert ndcg_at_k(["b"],relevance_map,1)==pytest.approx(3/7)
def test_average_precision(relevance_map):
    expected=(1+2/3)/3
    assert average_precision_at_k(["a","d","b"],relevance_map,3)==pytest.approx(expected)
def test_average_precision_ideal(relevance_map):
    assert average_precision_at_k(["a","b","e"],relevance_map,3)==1.0
def test_average_precision_no_relevant():
    assert average_precision_at_k(["a"],{"a":0},1)==0.0
def test_average_precision_cutoff(relevance_map):
    assert average_precision_at_k(["a","b"],relevance_map,2)==1.0
def test_judgment_coverage(relevance_map):
    assert judgment_coverage_at_k(["a","unknown","d"],relevance_map,3)==pytest.approx(2/3)
def test_judged_irrelevant_counts_as_covered(relevance_map):
    assert judgment_coverage_at_k(["d"],relevance_map,1)==1.0
def test_judgment_coverage_short_results(relevance_map):
    assert judgment_coverage_at_k(["a"],relevance_map,5)==0.2
def test_judgment_coverage_unknown(relevance_map):
    assert judgment_coverage_at_k(["unknown"],relevance_map,1)==0.0
def test_calculate_ranking_metrics(relevance_map):
    result=calculate_ranking_metrics(["a","e","b"],relevance_map,3)
    assert result.hit==1.0
    assert result.precision==1.0
    assert result.recall==1.0
    assert result.ndcg==1.0
    assert result.average_precision==1.0
    assert result.judgment_coverage==1.0
    assert result.retrieved_count==3
    assert result.judged_count==3
    assert result.known_relevant_count==3
def test_empty_retrieval(relevance_map):
    result=calculate_ranking_metrics([],relevance_map,5)
    assert result.hit==0.0
    assert result.precision==0.0
    assert result.recall==0.0
    assert result.reciprocal_rank==0.0
    assert result.ndcg==0.0
    assert result.average_precision==0.0
    assert result.judgment_coverage==0.0
def test_empty_relevance_map():
    result=calculate_ranking_metrics(["a"],{},1)
    assert result.known_relevant_count==0
    assert result.judged_count==0
    assert result.ndcg==0.0
def test_aggregate_metrics(relevance_map):
    first=calculate_ranking_metrics(["a"],relevance_map,1)
    second=calculate_ranking_metrics(["d"],relevance_map,1)
    result=aggregate_ranking_metrics([first,second])
    assert result["total_queries"]==2
    assert result["hit_rate"]==0.5
    assert result["mean_precision"]==0.5
    assert result["mrr"]==0.5
    assert result["map"]==0.5
    assert result["mean_ndcg"]==0.5
def test_aggregate_empty():
    with pytest.raises(ValueError):
        aggregate_ranking_metrics([])
def test_aggregate_different_k(relevance_map):
    first=calculate_ranking_metrics(["a"],relevance_map,1)
    second=calculate_ranking_metrics(["a"],relevance_map,2)
    with pytest.raises(ValueError):
        aggregate_ranking_metrics([first,second])
@pytest.mark.parametrize("k",[0,-1,1.5,True])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        validate_k(k)
@pytest.mark.parametrize("grade",[-1,4,1.5,"3",True])
def test_invalid_grades(grade):
    with pytest.raises(ValueError):
        validate_grades([grade])
@pytest.mark.parametrize("min_grade",[0,4,-1,True])
def test_invalid_min_grade(relevance_map,min_grade):
    with pytest.raises(ValueError):
        get_binary_relevance(["a"],relevance_map,1,min_grade)
def test_duplicate_chunk_ids(relevance_map):
    with pytest.raises(ValueError):
        calculate_ranking_metrics(["a","a"],relevance_map,2)
def test_invalid_relevance_map():
    with pytest.raises(ValueError):
        calculate_ranking_metrics(["a"],{"a":5},1)
def test_k_cutoff(relevance_map):
    assert hit_at_k(["d","a"],relevance_map,1)==0.0
