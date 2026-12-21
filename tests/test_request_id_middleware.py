from contextlib import asynccontextmanager
from unittest.mock import Mock
from uuid import UUID
import pytest
from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from app.api.application import create_app
from app.api.middleware.request_id import REQUEST_ID_HEADER
from app.generation.exceptions import GenerationError
def assert_valid_request_id(response):
    assert REQUEST_ID_HEADER in response.headers
    request_id=response.headers[REQUEST_ID_HEADER]
    parsed=UUID(request_id)
    assert parsed.version==4
    assert str(parsed)==request_id
    return request_id
@pytest.fixture
def api_client():
    application=create_app()
    with TestClient(application) as client:
        yield client
@pytest.fixture
def configured_client():
    service=Mock(spec=["ask"])
    @asynccontextmanager
    async def service_factory():
        yield service
    application=create_app(
        service_factory=service_factory
    )
    with TestClient(application) as client:
        yield client,service
@pytest.mark.parametrize(
    "endpoint,expected_status",
    [
        ("/",200),
        ("/health",200),
        ("/docs",200),
        ("/redoc",200),
        ("/openapi.json",200),
        ("/nonexistent",404),
        ("/ready",503)
    ]
)
def test_request_id_on_system_responses(
    api_client,
    endpoint,
    expected_status
):
    response=api_client.get(endpoint)
    assert response.status_code==expected_status
    assert_valid_request_id(response)
def test_unique_request_ids(api_client):
    request_ids=set()
    for _ in range(10):
        response=api_client.get("/health")
        request_id=assert_valid_request_id(
            response
        )
        request_ids.add(request_id)
    assert len(request_ids)==10
def test_client_request_id_is_not_trusted(
    api_client
):
    supplied_id="client-controlled-id"
    response=api_client.get(
        "/health",
        headers={
            REQUEST_ID_HEADER:supplied_id
        }
    )
    request_id=assert_valid_request_id(
        response
    )
    assert request_id!=supplied_id
def test_request_state_matches_response_header():
    application=create_app()
    @application.get("/test/request-id")
    async def request_id_endpoint(
        request:Request
    ):
        return {
            "request_id":request.state.request_id
        }
    with TestClient(application) as client:
        response=client.get(
            "/test/request-id"
        )
        request_id=assert_valid_request_id(
            response
        )
        assert response.json()["request_id"]==request_id
def test_existing_response_header_is_replaced():
    application=create_app()
    @application.get("/test/custom-header")
    async def custom_header():
        return JSONResponse(
            content={
                "status":"healthy"
            },
            headers={
                REQUEST_ID_HEADER:"invalid-id"
            }
        )
    with TestClient(application) as client:
        response=client.get(
            "/test/custom-header"
        )
        request_id=assert_valid_request_id(
            response
        )
        assert request_id!="invalid-id"
        assert len(
            response.headers.get_list(
                REQUEST_ID_HEADER
            )
        )==1
def test_request_id_on_validation_error(
    configured_client
):
    client,service=configured_client
    response=client.post(
        "/api/v1/query",
        json={
            "query":"",
            "top_k":0
        }
    )
    assert response.status_code==422
    assert_valid_request_id(response)
    service.ask.assert_not_called()
def test_request_id_on_method_error(api_client):
    response=api_client.get(
        "/api/v1/query"
    )
    assert response.status_code==405
    assert_valid_request_id(response)
def test_request_id_on_generation_error(
    configured_client
):
    client,service=configured_client
    service.ask.side_effect=GenerationError(
        "Private provider error"
    )
    response=client.post(
        "/api/v1/query",
        json={
            "query":"Python functions"
        }
    )
    assert response.status_code==502
    assert_valid_request_id(response)
    assert "Private provider error" not in response.text
def test_request_id_on_internal_server_error():
    application=create_app()
    observed={}
    @application.get("/test/error")
    async def failing_endpoint(
        request:Request
    ):
        observed["request_id"]=request.state.request_id
        raise RuntimeError(
            "Private internal details"
        )
    with TestClient(
        application,
        raise_server_exceptions=False
    ) as client:
        response=client.get(
            "/test/error"
        )
        assert response.status_code==500
        request_id=assert_valid_request_id(
            response
        )
        assert request_id==observed["request_id"]
        assert "Private internal details" not in response.text