import pytest
from scripts.benchmark_api_load import (
    RequestSample,
    percentile,
    calculate_metrics,
    run_scenario
)
def create_sample(
    latency=100.0,
    success=True,
    cache_status="HIT"
):
    return RequestSample(
        latency_ms=latency,
        status_code=200 if success else 500,
        answer_status="answered" if success else None,
        cache_status=cache_status,
        success=success,
        error=None if success else "HTTP_500"
    )
@pytest.mark.parametrize(
    "p,expected",
    [
        (0,10),
        (25,20),
        (50,30),
        (75,40),
        (100,50)
    ]
)
def test_percentile(p,expected):
    assert percentile(
        [10,20,30,40,50],p
    )==expected
def test_percentile_unsorted():
    assert percentile(
        [50,10,30,20,40],50
    )==30
def test_percentile_interpolation():
    assert percentile(
        [10,20],95
    )==pytest.approx(19.5)
def test_percentile_empty():
    assert percentile([],95)==0.0
def test_percentile_single_value():
    assert percentile([10],99)==10
@pytest.mark.parametrize("p",[-1,101])
def test_invalid_percentile(p):
    with pytest.raises(ValueError):
        percentile([10,20],p)
def test_metrics_total_requests():
    samples=[
        create_sample(),
        create_sample(),
        create_sample()
    ]
    result=calculate_metrics(samples,1.0)
    assert result["total_requests"]==3
    assert result["successful_requests"]==3
    assert result["failed_requests"]==0
def test_success_rate():
    samples=[
        create_sample(),
        create_sample(),
        create_sample(success=False)
    ]
    result=calculate_metrics(samples,1.0)
    assert result["success_rate"]==pytest.approx(2/3)
def test_throughput():
    samples=[
        create_sample()
        for _ in range(20)
    ]
    result=calculate_metrics(samples,2.0)
    assert result["throughput_rps"]==10.0
    assert result["successful_throughput_rps"]==10.0
def test_successful_throughput():
    samples=[
        create_sample(),
        create_sample(success=False)
    ]
    result=calculate_metrics(samples,1.0)
    assert result["throughput_rps"]==2.0
    assert result["successful_throughput_rps"]==1.0
def test_latency_statistics():
    samples=[
        create_sample(latency=10),
        create_sample(latency=20),
        create_sample(latency=30)
    ]
    result=calculate_metrics(samples,1.0)
    assert result["mean_latency_ms"]==20
    assert result["p50_latency_ms"]==20
    assert result["min_latency_ms"]==10
    assert result["max_latency_ms"]==30
def test_failed_requests_excluded_from_latency():
    samples=[
        create_sample(latency=10),
        create_sample(latency=1000,success=False)
    ]
    result=calculate_metrics(samples,1.0)
    assert result["mean_latency_ms"]==10
    assert result["latency_sample_count"]==1
def test_cache_hit_rate():
    samples=[
        create_sample(cache_status="HIT"),
        create_sample(cache_status="HIT"),
        create_sample(cache_status="MISS")
    ]
    result=calculate_metrics(samples,1.0)
    assert result["cache_hits"]==2
    assert result["cache_misses"]==1
    assert result["cache_hit_rate"]==pytest.approx(2/3)
def test_cache_bypass():
    samples=[
        create_sample(cache_status="BYPASS")
    ]
    result=calculate_metrics(samples,1.0)
    assert result["cache_bypasses"]==1
    assert result["cache_hits"]==0
def test_empty_samples():
    result=calculate_metrics([],1.0)
    assert result["total_requests"]==0
    assert result["success_rate"]==0.0
    assert result["mean_latency_ms"]==0.0
    assert result["throughput_rps"]==0.0
def test_all_requests_failed():
    samples=[
        create_sample(success=False),
        create_sample(success=False)
    ]
    result=calculate_metrics(samples,1.0)
    assert result["success_rate"]==0.0
    assert result["failed_requests"]==2
    assert result["latency_sample_count"]==0
@pytest.mark.parametrize("duration",[0,-1])
def test_invalid_duration(duration):
    with pytest.raises(ValueError):
        calculate_metrics([],duration)
def test_concurrent_scenario(monkeypatch):
    def mock_send_request(**kwargs):
        return create_sample()
    monkeypatch.setattr(
        "scripts.benchmark_api_load.send_request",
        mock_send_request
    )
    result=run_scenario(
        name="cached_answer",
        url="http://127.0.0.1:8000/api/v1/query",
        query="Python functions",
        top_k=20,
        concurrency=4,
        total_requests=20,
        timeout=10,
        access_key=None,
        expected_status="answered",
        expected_cache="HIT"
    )
    assert result["concurrency"]==4
    assert result["metrics"]["total_requests"]==20
    assert result["metrics"]["successful_requests"]==20
    assert result["metrics"]["cache_hits"]==20
    assert len(result["samples"])==20
    assert result["errors"]=={}
def test_scenario_error_distribution(monkeypatch):
    def mock_send_request(**kwargs):
        return create_sample(success=False)
    monkeypatch.setattr(
        "scripts.benchmark_api_load.send_request",
        mock_send_request
    )
    result=run_scenario(
        name="failure",
        url="http://127.0.0.1:8000/api/v1/query",
        query="Python",
        top_k=20,
        concurrency=2,
        total_requests=5,
        timeout=10,
        access_key=None,
        expected_status="answered"
    )
    assert result["metrics"]["failed_requests"]==5
    assert result["errors"]=={"HTTP_500":5}