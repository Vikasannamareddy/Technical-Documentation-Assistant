from contextlib import asynccontextmanager
from unittest.mock import Mock
from uuid import UUID
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from app.api.application import create_app
from app.api.config import APISettings
from app.api.exceptions import (
    APIError,
    InvalidRequestError,
    AnswerGenerationAPIError,
    ServiceUnavailableAPIError,
    RateLimitAPIError,
    UpstreamTimeoutAPIError
)
from app.api.error_handlers import resolve_http_error
from app.generation.exceptions import GenerationError
@pytest.mark.parametrize(
    "exception_class,status_code,error_code",
    [
        (APIError,500,"INTERNAL_SERVER_ERROR"),
        (InvalidRequestError,422,"VALIDATION_ERROR"),
        (AnswerGenerationAPIError,502,"ANSWER_GENERATION_FAILED"),
        (ServiceUnavailableAPIError,503,"SERVICE_UNAVAILABLE"),
        (RateLimitAPIError,429,"RATE_LIMIT_EXCEEDED"),
        (UpstreamTimeoutAPIError,504,"UPSTREAM_TIMEOUT")
    ]
)
def test_custom_exceptions(
    exception_class,
    status_code,
    error_code
):
    exception=exception_class()
    assert exception.status_code==status_code
    assert exception.error_code==error_code
    assert exception.detail
@pytest.fixture
def service():
    return Mock()
@pytest.fixture
def application(service):
    @asynccontextmanager
    async def service_factory():
        yield service
    settings=APISettings(
        _env_file=None,
        max_query_chars=4000,
        max_top_k=10,
        default_top_k=10,
        max_source_chars=2048
    )
    application=create_app(
        service_factory=service_factory,
        api_settings=settings
    )
    @application.get("/test/rate-limit")
    def rate_limit_error():
        raise RateLimitAPIError()
    @application.get("/test/timeout")
    def timeout_error():
        raise UpstreamTimeoutAPIError()
    @application.get("/test/retry")
    def retry_error():
        raise HTTPException(
            status_code=429,
            detail="Private provider information",
            headers={"Retry-After":"30"}
        )
    return application
@pytest.fixture
def client(application):
    with TestClient(
        application,
        raise_server_exceptions=False
    ) as client:
        yield client
@pytest.mark.parametrize(
    "status_code,error_code",
    [
        (404,"NOT_FOUND"),
        (405,"METHOD_NOT_ALLOWED"),
        (422,"VALIDATION_ERROR"),
        (429,"RATE_LIMIT_EXCEEDED"),
        (500,"INTERNAL_SERVER_ERROR"),
        (502,"ANSWER_GENERATION_FAILED"),
        (503,"SERVICE_UNAVAILABLE"),
        (504,"UPSTREAM_TIMEOUT")
    ]
)
def test_http_error_mapping(status_code,error_code):
    code,message=resolve_http_error(status_code)
    assert code==error_code
    assert message
def test_unmapped_http_status():
    code,message=resolve_http_error(418)
    assert code=="HTTP_ERROR"
    assert message
def test_unknown_http_status():
    code,message=resolve_http_error(499)
    assert code=="HTTP_ERROR"
    assert message=="Request failed"
def test_not_found_error(client):
    response=client.get("/nonexistent")
    assert response.status_code==404
    assert response.json()["error_code"]=="NOT_FOUND"
def test_method_not_allowed(client):
    response=client.post("/health")
    assert response.status_code==405
    assert response.json()["error_code"]=="METHOD_NOT_ALLOWED"
    assert "GET" in response.headers["Allow"]
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query":""},
        {"query":None},
        {"query":123},
        {"query":"Python","top_k":0},
        {"query":"Python","top_k":"5"},
        {"query":"Python","source":123},
        {"query":"Python","unexpected_field":True},
        {"query":"Python\x00functions"}
    ]
)
def test_validation_error(client,service,payload):
    response=client.post(
        "/api/v1/query",
        json=payload
    )
    assert response.status_code==422
    data=response.json()
    assert data["error_code"]=="VALIDATION_ERROR"
    assert isinstance(data["detail"],list)
    assert data["metadata"]["request_id"]
    service.ask.assert_not_called()
def test_operational_limit_error(client,service):
    response=client.post(
        "/api/v1/query",
        json={
            "query":"Explain Python",
            "top_k":11
        }
    )
    assert response.status_code==422
    assert response.json()["error_code"]=="VALIDATION_ERROR"
    service.ask.assert_not_called()
def test_malformed_json(client,service):
    response=client.post(
        "/api/v1/query",
        content='{"query":',
        headers={"Content-Type":"application/json"}
    )
    assert response.status_code==422
    assert response.json()["error_code"]=="VALIDATION_ERROR"
    service.ask.assert_not_called()
def test_validation_error_hides_original_input(client):
    secret="private-api-token-example"
    response=client.post(
        "/api/v1/query",
        json={
            "query":"Python",
            "top_k":secret
        }
    )
    assert response.status_code==422
    assert secret not in response.text
    for error in response.json()["detail"]:
        assert "input" not in error
        assert "ctx" not in error
def test_invalid_unicode_error_is_serializable(client):
    response=client.post(
        "/api/v1/query",
        content=b'{"query":"\\ud800"}',
        headers={"Content-Type":"application/json"}
    )
    assert response.status_code==422
    assert response.json()["error_code"]=="VALIDATION_ERROR"
def test_generation_error(client,service):
    service.ask.side_effect=GenerationError(
        "Private provider failure details"
    )
    response=client.post(
        "/api/v1/query",
        json={"query":"Explain Python"}
    )
    assert response.status_code==502
    assert response.json()["error_code"]=="ANSWER_GENERATION_FAILED"
    assert "Private provider failure details" not in response.text
def test_unexpected_error(client,service):
    service.ask.side_effect=RuntimeError(
        "Sensitive internal error details"
    )
    response=client.post(
        "/api/v1/query",
        json={"query":"Explain Python"}
    )
    assert response.status_code==500
    assert response.json()["error_code"]=="INTERNAL_SERVER_ERROR"
    assert response.json()["detail"]=="Internal Server Error"
    assert "Sensitive internal error details" not in response.text
def test_service_unavailable():
    application=create_app()
    with TestClient(application) as client:
        response=client.get("/ready")
    assert response.status_code==503
    assert response.json()["error_code"]=="SERVICE_UNAVAILABLE"
def test_rate_limit_exception(client):
    response=client.get("/test/rate-limit")
    assert response.status_code==429
    assert response.json()["error_code"]=="RATE_LIMIT_EXCEEDED"
def test_timeout_exception(client):
    response=client.get("/test/timeout")
    assert response.status_code==504
    assert response.json()["error_code"]=="UPSTREAM_TIMEOUT"
def test_retry_after_header_preserved(client):
    response=client.get("/test/retry")
    assert response.status_code==429
    assert response.headers["Retry-After"]=="30"
    assert "Private provider information" not in response.text
def test_error_response_request_id(client):
    response=client.get("/nonexistent")
    metadata=response.json()["metadata"]
    assert metadata["request_id"]==response.headers["X-Request-ID"]
    assert UUID(metadata["request_id"]).version==4
def test_error_response_metadata(client):
    response=client.get("/nonexistent")
    metadata=response.json()["metadata"]
    assert metadata["api_version"]
    assert metadata["generated_at"]
def test_error_response_process_time(client):
    response=client.get("/nonexistent")
    assert float(response.headers["X-Process-Time-MS"])>=0
def test_internal_error_preserves_headers(client,service):
    service.ask.side_effect=RuntimeError("Failure")
    response=client.post(
        "/api/v1/query",
        json={"query":"Explain Python"}
    )
    assert response.status_code==500
    assert (
        response.json()["metadata"]["request_id"]
        ==response.headers["X-Request-ID"]
    )
    assert float(response.headers["X-Process-Time-MS"])>=0
def test_health_endpoint_unaffected(client):
    response=client.get("/health")
    assert response.status_code==200
    assert response.json()["status"]=="healthy"