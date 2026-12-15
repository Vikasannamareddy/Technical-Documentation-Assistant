import pytest
from app.evaluation.metrics import hit_at_k,precision_at_k,reciprocal_rank,mean_reciprocal_rank,hit_rate_at_k,mean_precision_at_k,percentile
def test_hit_at_one():
    assert hit_at_k([True,False,False],1)==1.0
def test_hit_at_three():
    assert hit_at_k([False,False,True],3)==1.0
def test_hit_outside_k():
    assert hit_at_k([False,False,True],2)==0.0
def test_no_relevant_hit():
    assert hit_at_k([False,False,False],3)==0.0
def test_empty_hit():
    assert hit_at_k([],5)==0.0
def test_precision_all_relevant():
    assert precision_at_k([True,True,True],3)==1.0
def test_precision_partial_relevance():
    assert precision_at_k([True,False,True,False,False],5)==0.4
def test_precision_no_relevance():
    assert precision_at_k([False,False],2)==0.0
def test_precision_fewer_results_than_k():
    assert precision_at_k([True,True],5)==0.4
def test_precision_empty_results():
    assert precision_at_k([],5)==0.0
def test_reciprocal_rank_first():
    assert reciprocal_rank([True,False,False])==1.0
def test_reciprocal_rank_second():
    assert reciprocal_rank([False,True,False])==0.5
def test_reciprocal_rank_third():
    assert reciprocal_rank([False,False,True])==pytest.approx(1/3)
def test_reciprocal_rank_no_hit():
    assert reciprocal_rank([False,False,False])==0.0
def test_reciprocal_rank_cutoff():
    assert reciprocal_rank([False,False,True],k=2)==0.0
def test_mean_reciprocal_rank():
    relevance=[[True,False],[False,True],[False,False]]
    assert mean_reciprocal_rank(relevance)==0.5
def test_empty_mrr():
    assert mean_reciprocal_rank([])==0.0
def test_hit_rate():
    relevance=[[True,False],[False,True],[False,False]]
    assert hit_rate_at_k(relevance,2)==pytest.approx(2/3)
def test_empty_hit_rate():
    assert hit_rate_at_k([],5)==0.0
def test_mean_precision():
    relevance=[[True,True],[True,False]]
    assert mean_precision_at_k(relevance,2)==0.75
def test_empty_mean_precision():
    assert mean_precision_at_k([],5)==0.0
def test_percentile_minimum():
    assert percentile([10,20,30],0)==10
def test_percentile_maximum():
    assert percentile([10,20,30],100)==30
def test_percentile_median():
    assert percentile([30,10,20],50)==20
def test_percentile_interpolation():
    assert percentile([10,20],95)==pytest.approx(19.5)
def test_percentile_single_value():
    assert percentile([10],95)==10
def test_empty_percentile():
    assert percentile([],95)==0.0
@pytest.mark.parametrize("value",[-1,101])
def test_invalid_percentile(value):
    with pytest.raises(ValueError):
        percentile([10,20],value)
@pytest.mark.parametrize("metric",[hit_at_k,precision_at_k,reciprocal_rank,mean_reciprocal_rank,hit_rate_at_k,mean_precision_at_k])
def test_invalid_k(metric):
    with pytest.raises(ValueError):
        metric([],0)
