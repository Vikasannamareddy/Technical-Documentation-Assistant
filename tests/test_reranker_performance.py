import pytest
from scripts.benchmark_reranker_performance import (
    percentile,
    calculate_statistics,
    compare_rankings
)
def test_percentile_minimum():
    assert percentile([10,20,30],0)==10
def test_percentile_maximum():
    assert percentile([10,20,30],100)==30
def test_percentile_median():
    assert percentile([10,20,30],50)==20
def test_percentile_interpolation():
    assert percentile([10,20],95)==pytest.approx(19.5)
def test_percentile_single_value():
    assert percentile([10],95)==10
def test_percentile_unsorted_values():
    assert percentile([30,10,20],50)==20
def test_empty_percentile_values():
    with pytest.raises(ValueError):
        percentile([],95)
@pytest.mark.parametrize("p",[-1,101])
def test_invalid_percentile(p):
    with pytest.raises(ValueError):
        percentile([10,20],p)
def test_latency_statistics():
    result=calculate_statistics(
        [10,20,30,40]
    )
    assert result["mean"]==25
    assert result["median"]==25
    assert result["min"]==10
    assert result["max"]==40
    assert result["p95"]==pytest.approx(38.5)
    assert result["sample_count"]==4
def create_experiment(batch_size,ranked_ids):
    return {
        "batch_size":batch_size,
        "measurements":[
            {
                "query":"Test query",
                "repeat":1,
                "ranked_ids":ranked_ids
            }
        ]
    }
def test_identical_rankings():
    reference=create_experiment(
        1,
        ["A","B","C"]
    )
    experiment=create_experiment(
        4,
        ["A","B","C"]
    )
    result=compare_rankings(
        reference,
        experiment
    )
    assert result["exact_ranking_match_rate"]==1.0
    assert result["top_one_match_rate"]==1.0
    assert result["mean_top_k_jaccard_similarity"]==1.0
def test_same_documents_different_order():
    reference=create_experiment(
        1,
        ["A","B","C"]
    )
    experiment=create_experiment(
        4,
        ["B","A","C"]
    )
    result=compare_rankings(
        reference,
        experiment
    )
    assert result["exact_ranking_match_rate"]==0.0
    assert result["top_one_match_rate"]==0.0
    assert result["mean_top_k_jaccard_similarity"]==1.0
def test_partial_ranking_overlap():
    reference=create_experiment(
        1,
        ["A","B","C"]
    )
    experiment=create_experiment(
        4,
        ["A","B","D"]
    )
    result=compare_rankings(
        reference,
        experiment
    )
    assert result["exact_ranking_match_rate"]==0.0
    assert result["top_one_match_rate"]==1.0
    assert result["mean_top_k_jaccard_similarity"]==0.5
def test_no_ranking_overlap():
    reference=create_experiment(
        1,
        ["A","B"]
    )
    experiment=create_experiment(
        4,
        ["C","D"]
    )
    result=compare_rankings(
        reference,
        experiment
    )
    assert result["mean_top_k_jaccard_similarity"]==0.0
