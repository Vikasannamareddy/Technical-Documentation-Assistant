from contextlib import asynccontextmanager
from datetime import datetime,timezone,timedelta
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from app.api.application import create_app
from app.api.config import APISettings
from app.api.schemas import QueryResponse
from app.api.response_metadata import ResponseMetadata
from app.generation.exceptions import GenerationError
@pytest.fixture
def request_id():
    return str(uuid4())
@pytest.fixture
def metadata(request_id):
    return ResponseMetadata.create(
        request_id=request_id,
        api_version="1.0.0"
    )
@pytest.fixture
def rag_response():
    citation=SimpleNamespace(
        citation_id="S1",
        chunk_id="chunk-1",
        source="https://docs.python.org/3.11/tutorial/controlflow.html",
        title="Python Control Flow",
        framework="python",
        topic="functions"
    )
    usage=SimpleNamespace(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150
    )
    generation=SimpleNamespace(
        model="openai/gpt-oss-20b",
        api_called=True,
        finish_reason="stop",
        usage=usage,
        llm_latency_ms=500.0,
        citation_validation_latency_ms=1.0,
        generation_attempts=1,
        repair_attempts=0,
        repair_succeeded=False
    )
    context=SimpleNamespace(
        requested_top_k=10,
        retrieved_document_count=10,
        selected_document_count=3,
        filtered_document_count=7,
        unique_source_count=2,
        context_token_count=500,
        estimated_input_tokens=600,
        retrieval_latency_ms=40.0,
        prompt_building_latency_ms=5.0
    )
    return SimpleNamespace(
        query="How do Python functions work?",
        answer="Python functions use the def keyword. [S1]",
        status="answered",
        citations=[citation],
        answer_result=SimpleNamespace(
            diagnostics=generation
        ),
        context_diagnostics=context,
        total_latency_ms=550.0
    )
@pytest.fixture
def service(rag_response):
    service=Mock()
    service.ask.return_value=rag_response
    return service
@pytest.fixture
def application(service):
    @asynccontextmanager
    async def service_factory():
        yield service
    settings=APISettings(
        _env_file=None,
        max_query_chars=4000,
        max_top_k=50,
        default_top_k=10,
        max_source_chars=2048
    )
    return create_app(
        service_factory=service_factory,
        api_settings=settings
    )
@pytest.fixture
def client(application):
    with TestClient(application) as client:
        yield client
def test_metadata_creation(metadata,request_id):
    assert str(metadata.request_id)==request_id
    assert metadata.api_version=="1.0.0"
    assert metadata.generated_at is not None
def test_metadata_uuid_version(metadata):
    assert metadata.request_id.version==4
def test_metadata_timestamp_is_timezone_aware(metadata):
    assert metadata.generated_at.tzinfo is not None
    assert metadata.generated_at.utcoffset()==timedelta(0)
def test_metadata_timestamp_creation(request_id):
    before=datetime.now(timezone.utc)
    metadata=ResponseMetadata.create(
        request_id=request_id,
        api_version="1.0.0"
    )
    after=datetime.now(timezone.utc)
    assert before<=metadata.generated_at<=after
@pytest.mark.parametrize(
    "invalid_id",
    [
        "",
        "invalid-request-id",
        "123",
        "550e8400-e29b-11d4-a716-446655440000"
    ]
)
def test_invalid_request_id(invalid_id):
    with pytest.raises(ValidationError):
        ResponseMetadata.create(
            request_id=invalid_id,
            api_version="1.0.0"
        )
def test_empty_api_version(request_id):
    with pytest.raises(ValidationError):
        ResponseMetadata.create(
            request_id=request_id,
            api_version=""
        )
def test_naive_timestamp_is_rejected(request_id):
    with pytest.raises(ValidationError):
        ResponseMetadata(
            request_id=request_id,
            api_version="1.0.0",
            generated_at=datetime.now()
        )
def test_metadata_is_immutable(metadata):
    with pytest.raises(ValidationError):
        metadata.api_version="2.0.0"
def test_metadata_rejects_unknown_fields(request_id):
    with pytest.raises(ValidationError):
        ResponseMetadata(
            request_id=request_id,
            api_version="1.0.0",
            generated_at=datetime.now(timezone.utc),
            unexpected_field=True
        )
def test_metadata_serialization(metadata,request_id):
    result=metadata.model_dump(mode="json")
    assert result["request_id"]==request_id
    assert result["api_version"]=="1.0.0"
    assert isinstance(result["generated_at"],str)
    parsed=datetime.fromisoformat(
        result["generated_at"]
    )
    assert parsed.utcoffset()==timedelta(0)
def test_query_response_without_metadata(rag_response):
    response=QueryResponse.from_rag_response(
        rag_response
    )
    assert response.metadata is None
    assert response.status=="answered"
    assert response.answer==rag_response.answer
def test_query_response_with_metadata(
    rag_response,
    metadata
):
    response=QueryResponse.from_rag_response(
        result=rag_response,
        metadata=metadata
    )
    assert response.metadata==metadata
def test_metadata_preserves_response_fields(
    rag_response,
    metadata
):
    original=QueryResponse.from_rag_response(
        rag_response
    )
    updated=QueryResponse.from_rag_response(
        result=rag_response,
        metadata=metadata
    )
    assert original.model_dump(
        exclude={"metadata"}
    )==updated.model_dump(
        exclude={"metadata"}
    )
def test_api_response_contains_metadata(client):
    response=client.post(
        "/api/v1/query",
        json={
            "query":"How do Python functions work?"
        }
    )
    assert response.status_code==200
    metadata=response.json()["metadata"]
    assert "request_id" in metadata
    assert "api_version" in metadata
    assert "generated_at" in metadata
def test_metadata_request_id_matches_header(client):
    response=client.post(
        "/api/v1/query",
        json={"query":"Explain Python functions"}
    )
    assert response.status_code==200
    assert (
        response.json()["metadata"]["request_id"]
        ==response.headers["X-Request-ID"]
    )
def test_metadata_uses_application_version(
    client,
    application
):
    response=client.post(
        "/api/v1/query",
        json={"query":"Explain Python functions"}
    )
    assert response.status_code==200
    assert (
        response.json()["metadata"]["api_version"]
        ==application.version
    )
def test_api_metadata_has_utc_timestamp(client):
    response=client.post(
        "/api/v1/query",
        json={"query":"Explain Python functions"}
    )
    assert response.status_code==200
    value=response.json()["metadata"]["generated_at"]
    timestamp=datetime.fromisoformat(value)
    assert timestamp.utcoffset()==timedelta(0)
def test_separate_requests_have_unique_metadata(client):
    first=client.post(
        "/api/v1/query",
        json={"query":"Explain Python"}
    )
    second=client.post(
        "/api/v1/query",
        json={"query":"Explain Python"}
    )
    assert first.status_code==200
    assert second.status_code==200
    assert (
        first.json()["metadata"]["request_id"]
        !=second.json()["metadata"]["request_id"]
    )
def test_spoofed_request_id_is_ignored(client):
    incoming_id=str(uuid4())
    response=client.post(
        "/api/v1/query",
        json={"query":"Explain Python"},
        headers={"X-Request-ID":incoming_id}
    )
    assert response.status_code==200
    returned_id=response.json()["metadata"]["request_id"]
    assert returned_id!=incoming_id
    assert returned_id==response.headers["X-Request-ID"]
def test_insufficient_evidence_contains_metadata(
    client,
    rag_response
):
    rag_response.status="insufficient_evidence"
    rag_response.answer=(
        "I cannot answer this question from the "
        "available documentation."
    )
    rag_response.citations=[]
    response=client.post(
        "/api/v1/query",
        json={"query":"How do I cook biryani?"}
    )
    assert response.status_code==200
    data=response.json()
    assert data["status"]=="insufficient_evidence"
    assert data["citations"]==[]
    assert data["metadata"] is not None
    assert (
        data["metadata"]["request_id"]
        ==response.headers["X-Request-ID"]
    )
def test_metadata_and_process_time_header(client):
    response=client.post(
        "/api/v1/query",
        json={"query":"Explain functions"}
    )
    assert response.status_code==200
    assert response.json()["metadata"] is not None
    assert float(response.headers["X-Process-Time-MS"])>=0
def test_metadata_does_not_trigger_additional_service_calls(
    client,
    service
):
    response=client.post(
        "/api/v1/query",
        json={"query":"Explain Python"}
    )
    assert response.status_code==200
    service.ask.assert_called_once()
def test_invalid_request_does_not_call_service(
    client,
    service
):
    response=client.post(
        "/api/v1/query",
        json={"query":""}
    )
    assert response.status_code==422
    assert response.headers.get("X-Request-ID")
    service.ask.assert_not_called()
@pytest.fixture
def cached_client(service):
    @asynccontextmanager
    async def service_factory():
        yield service
    settings=APISettings(
        _env_file=None,
        max_query_chars=4000,
        max_top_k=50,
        default_top_k=10,
        max_source_chars=2048,
        cache_enabled=True,
        cache_max_entries=10,
        cache_ttl_seconds=60,
        cache_namespace="test-corpus"
    )
    application=create_app(
        service_factory=service_factory,
        api_settings=settings
    )
    with TestClient(application) as client:
        yield client
def test_api_cache_miss(cached_client,service):
    response=cached_client.post(
        "/api/v1/query",
        json={"query":"Explain Python"}
    )
    assert response.status_code==200
    assert response.headers["X-Cache"]=="MISS"
    service.ask.assert_called_once()
def test_api_cache_hit(cached_client,service):
    payload={"query":"Explain Python"}
    first=cached_client.post(
        "/api/v1/query",
        json=payload
    )
    second=cached_client.post(
        "/api/v1/query",
        json=payload
    )
    assert first.status_code==200
    assert second.status_code==200
    assert first.headers["X-Cache"]=="MISS"
    assert second.headers["X-Cache"]=="HIT"
    assert first.json()["answer"]==second.json()["answer"]
    assert first.json()["citations"]==second.json()["citations"]
    service.ask.assert_called_once()
def test_cached_response_has_fresh_metadata(cached_client):
    payload={"query":"Explain Python"}
    first=cached_client.post(
        "/api/v1/query",
        json=payload
    )
    second=cached_client.post(
        "/api/v1/query",
        json=payload
    )
    assert second.headers["X-Cache"]=="HIT"
    assert first.json()["metadata"]["request_id"]!=second.json()["metadata"]["request_id"]
    assert second.json()["metadata"]["request_id"]==second.headers["X-Request-ID"]
def test_different_top_k_cache_miss(
    cached_client,
    service
):
    first=cached_client.post(
        "/api/v1/query",
        json={"query":"Explain Python","top_k":5}
    )
    second=cached_client.post(
        "/api/v1/query",
        json={"query":"Explain Python","top_k":10}
    )
    assert first.headers["X-Cache"]=="MISS"
    assert second.headers["X-Cache"]=="MISS"
    assert service.ask.call_count==2
def test_default_top_k_cache_equivalence(
    cached_client,
    service
):
    first=cached_client.post(
        "/api/v1/query",
        json={"query":"Explain Python"}
    )
    second=cached_client.post(
        "/api/v1/query",
        json={"query":"Explain Python","top_k":10}
    )
    assert first.headers["X-Cache"]=="MISS"
    assert second.headers["X-Cache"]=="HIT"
    service.ask.assert_called_once()
def test_source_filter_cache_isolation(
    cached_client,
    service
):
    first=cached_client.post(
        "/api/v1/query",
        json={"query":"Explain Python","source":"python.html"}
    )
    second=cached_client.post(
        "/api/v1/query",
        json={"query":"Explain Python","source":"other.html"}
    )
    assert first.headers["X-Cache"]=="MISS"
    assert second.headers["X-Cache"]=="MISS"
    assert service.ask.call_count==2
def test_insufficient_evidence_is_not_cached(
    cached_client,
    service,
    rag_response
):
    rag_response.status="insufficient_evidence"
    rag_response.citations=[]
    rag_response.answer="Insufficient evidence"
    payload={"query":"How to cook biryani?"}
    first=cached_client.post(
        "/api/v1/query",
        json=payload
    )
    second=cached_client.post(
        "/api/v1/query",
        json=payload
    )
    assert first.status_code==200
    assert second.status_code==200
    assert first.headers["X-Cache"]=="MISS"
    assert second.headers["X-Cache"]=="MISS"
    assert service.ask.call_count==2
def test_failed_generation_is_not_cached(
    cached_client,
    service
):
    service.ask.side_effect=GenerationError(
        "Temporary provider failure"
    )
    payload={"query":"Explain Python"}
    first=cached_client.post(
        "/api/v1/query",
        json=payload
    )
    second=cached_client.post(
        "/api/v1/query",
        json=payload
    )
    assert first.status_code==502
    assert second.status_code==502
    assert service.ask.call_count==2
def test_cached_api_rejects_invalid_requests(
    cached_client,
    service
):
    response=cached_client.post(
        "/api/v1/query",
        json={"query":"","top_k":5}
    )
    assert response.status_code==422
    service.ask.assert_not_called()
def test_api_cache_statistics(cached_client):
    payload={"query":"Explain Python"}
    cached_client.post(
        "/api/v1/query",
        json=payload
    )
    cached_client.post(
        "/api/v1/query",
        json=payload
    )
    stats=cached_client.app.state.query_cache.get_stats()
    assert stats.hits==1
    assert stats.misses==1
    assert stats.size==1
    assert stats.hit_rate==pytest.approx(0.5)
def test_api_cache_disabled(client,service):
    payload={"query":"Explain Python"}
    first=client.post(
        "/api/v1/query",
        json=payload
    )
    second=client.post(
        "/api/v1/query",
        json=payload
    )
    assert first.headers["X-Cache"]=="BYPASS"
    assert second.headers["X-Cache"]=="BYPASS"
    assert service.ask.call_count==2
def test_metrics_endpoint(client):
    response=client.get("/metrics")
    assert response.status_code==200
    assert "rag_pipeline_executions_total" in response.text
    assert "rag_llm_reported_attempts_total" in response.text
def test_metrics_http_requests(client):
    client.get("/health")
    metrics=client.app.state.metrics
    assert metrics.registry.get_sample_value(
        "rag_http_requests_total",
        {
            "method":"GET",
            "route":"/health",
            "status":"200"
        }
    )==1
def test_metrics_excludes_scrapes(client):
    client.get("/metrics")
    client.get("/metrics")
    metrics=client.app.state.metrics
    assert metrics.registry.get_sample_value(
        "rag_http_requests_total",
        {
            "method":"GET",
            "route":"other",
            "status":"200"
        }
    ) is None
def test_metrics_validation_errors(client):
    response=client.post(
        "/api/v1/query",
        json={"query":""}
    )
    assert response.status_code==422
    metrics=client.app.state.metrics
    assert metrics.registry.get_sample_value(
        "rag_http_requests_total",
        {
            "method":"POST",
            "route":"/api/v1/query",
            "status":"422"
        }
    )==1
def test_metrics_cache_avoids_double_counting(
    cached_client,
    service
):
    payload={"query":"Explain Python"}
    first=cached_client.post(
        "/api/v1/query",
        json=payload
    )
    second=cached_client.post(
        "/api/v1/query",
        json=payload
    )
    assert first.status_code==200
    assert second.status_code==200
    assert first.headers["X-Cache"]=="MISS"
    assert second.headers["X-Cache"]=="HIT"
    registry=cached_client.app.state.metrics.registry
    assert registry.get_sample_value(
        "rag_pipeline_executions_total"
    )==1
    assert registry.get_sample_value(
        "rag_cache_lookups_total",
        {"status":"HIT"}
    )==1
    assert registry.get_sample_value(
        "rag_cache_lookups_total",
        {"status":"MISS"}
    )==1
    assert registry.get_sample_value(
        "rag_llm_reported_tokens_total",
        {"kind":"total"}
    )==150
    assert registry.get_sample_value(
        "rag_llm_completed_requests_total"
    )==1
    assert registry.get_sample_value(
        "rag_query_responses_total",
        {"status":"answered"}
    )==2
    service.ask.assert_called_once()
def test_metrics_internal_server_error(
    application,
    service
):
    service.ask.side_effect=RuntimeError(
        "Unexpected failure"
    )
    with TestClient(
        application,
        raise_server_exceptions=False
    ) as client:
        response=client.post(
            "/api/v1/query",
            json={"query":"Explain Python"}
        )
        assert response.status_code==500
        registry=client.app.state.metrics.registry
        assert registry.get_sample_value(
            "rag_http_requests_total",
            {
                "method":"POST",
                "route":"/api/v1/query",
                "status":"500"
            }
        )==1