from contextlib import asynccontextmanager
from math import isfinite
from unittest.mock import Mock,patch
import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from app.api.application import create_app
from app.api.middleware.process_time import PROCESS_TIME_HEADER
from app.api.middleware.request_id import REQUEST_ID_HEADER
from app.generation.exceptions import GenerationError
def assert_valid_process_time(response):
    assert PROCESS_TIME_HEADER in response.headers
    process_time=float(
        response.headers[PROCESS_TIME_HEADER]
    )
    assert isfinite(process_time)
    assert process_time>=0
    return process_time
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
        ("/ready",503),
        ("/nonexistent",404)
    ]
)
def test_process_time_on_system_responses(
    api_client,
    endpoint,
    expected_status
):
    response=api_client.get(endpoint)
    assert response.status_code==expected_status
    assert_valid_process_time(response)
    assert REQUEST_ID_HEADER in response.headers
def test_process_time_on_method_error(
    api_client
):
    response=api_client.get(
        "/api/v1/query"
    )
    assert response.status_code==405
    assert_valid_process_time(response)
def test_process_time_on_validation_error(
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
    assert_valid_process_time(response)
    service.ask.assert_not_called()
def test_process_time_on_generation_error(
    configured_client
):
    client,service=configured_client
    service.ask.side_effect=GenerationError(
        "Simulated generation error"
    )
    response=client.post(
        "/api/v1/query",
        json={
            "query":"Python"
        }
    )
    assert response.status_code==502
    assert_valid_process_time(response)
    service.ask.assert_called_once()
def test_process_time_on_internal_server_error():
    application=create_app()
    @application.get("/test/error")
    async def failing_endpoint():
        raise RuntimeError(
            "Private internal error"
        )
    with TestClient(
        application,
        raise_server_exceptions=False
    ) as client:
        with patch(
            "app.api.middleware.process_time.perf_counter",
            side_effect=[10.0,10.250]
        ):
            response=client.get(
                "/test/error"
            )
    assert response.status_code==500
    assert REQUEST_ID_HEADER in response.headers
    assert response.headers[PROCESS_TIME_HEADER]=="250.000"
    assert "Private internal error" not in response.text
def test_deterministic_process_time(
    api_client
):
    with patch(
        "app.api.middleware.process_time.perf_counter",
        side_effect=[10.0,10.125]
    ):
        response=api_client.get(
            "/health"
        )
    assert response.status_code==200
    assert response.headers[PROCESS_TIME_HEADER]=="125.000"
def test_existing_process_time_header_replaced():
    application=create_app()
    @application.get("/test/custom-header")
    async def custom_header():
        return JSONResponse(
            content={
                "status":"healthy"
            },
            headers={
                PROCESS_TIME_HEADER:"999999"
            }
        )
    with TestClient(application) as client:
        with patch(
            "app.api.middleware.process_time.perf_counter",
            side_effect=[5.0,5.125]
        ):
            response=client.get(
                "/test/custom-header"
            )
    assert response.headers[PROCESS_TIME_HEADER]=="125.000"
    assert len(
        response.headers.get_list(
            PROCESS_TIME_HEADER
        )
    )==1
def test_client_process_time_is_not_trusted(
    api_client
):
    with patch(
        "app.api.middleware.process_time.perf_counter",
        side_effect=[1.0,1.250]
    ):
        response=api_client.get(
            "/health",
            headers={
                PROCESS_TIME_HEADER:"999999"
            }
        )
    assert response.headers[PROCESS_TIME_HEADER]=="250.000"
def test_independent_request_timing(
    api_client
):
    with patch(
        "app.api.middleware.process_time.perf_counter",
        side_effect=[
            10.0,
            10.125,
            20.0,
            20.500
        ]
    ):
        first=api_client.get("/health")
        second=api_client.get("/health")
    assert first.headers[PROCESS_TIME_HEADER]=="125.000"
    assert second.headers[PROCESS_TIME_HEADER]=="500.000"
    assert (
        first.headers[REQUEST_ID_HEADER]
        !=second.headers[REQUEST_ID_HEADER]
    )