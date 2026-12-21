from contextlib import asynccontextmanager
from unittest.mock import Mock
import pytest
from fastapi.testclient import TestClient
from app.api.application import create_app
@pytest.fixture
def lifecycle():
    events=[]
    service=Mock(spec=["ask"])
    @asynccontextmanager
    async def service_factory():
        events.append("startup")
        try:
            yield service
        finally:
            events.append("shutdown")
    application=create_app(service_factory)
    return application,service,events
def test_no_initialization_during_creation(lifecycle):
    application,service,events=lifecycle
    assert events==[]
    assert application.state.rag_service is None
def test_root_endpoint():
    application=create_app()
    with TestClient(application) as client:
        response=client.get("/")
        assert response.status_code==200
        assert response.json()=={
            "name":"Technical Documentation Assistant",
            "version":"1.0.0",
            "documentation":"/docs"
        }
def test_health_endpoint():
    application=create_app()
    with TestClient(application) as client:
        response=client.get("/health")
        assert response.status_code==200
        assert response.json()=={
            "status":"healthy"
        }
def test_readiness_without_service():
    application=create_app()
    with TestClient(application) as client:
        response=client.get("/ready")
        assert response.status_code==503
        data=response.json()
        assert data["detail"]=="RAG service is not ready"
        assert data["error_code"]=="SERVICE_UNAVAILABLE"
        assert data["metadata"]["request_id"]==response.headers["X-Request-ID"]
def test_service_lifecycle(lifecycle):
    application,service,events=lifecycle
    assert application.state.rag_service is None
    with TestClient(application) as client:
        assert events==["startup"]
        assert application.state.rag_service is service
        response=client.get("/ready")
        assert response.status_code==200
        assert response.json()=={
            "status":"ready"
        }
    assert events==["startup","shutdown"]
    assert application.state.rag_service is None
def test_service_reused_across_requests(lifecycle):
    application,service,events=lifecycle
    with TestClient(application) as client:
        for _ in range(5):
            response=client.get("/ready")
            assert response.status_code==200
            assert application.state.rag_service is service
        assert events.count("startup")==1
        client.get("/health")
        service.ask.assert_not_called()
    assert events.count("shutdown")==1
def test_startup_failure():
    @asynccontextmanager
    async def service_factory():
        raise RuntimeError("Initialization failed")
        yield
    application=create_app(service_factory)
    with pytest.raises(
        RuntimeError,
        match="Initialization failed"
    ):
        with TestClient(application):
            pass
    assert application.state.rag_service is None
@pytest.mark.parametrize(
    "invalid_service",
    [None,object()]
)
def test_invalid_service(invalid_service):
    events=[]
    @asynccontextmanager
    async def service_factory():
        try:
            yield invalid_service
        finally:
            events.append("cleanup")
    application=create_app(service_factory)
    with pytest.raises(
        RuntimeError,
        match="valid RAG service"
    ):
        with TestClient(application):
            pass
    assert events==["cleanup"]
    assert application.state.rag_service is None
@pytest.mark.parametrize(
    "endpoint",
    [
        "/docs",
        "/redoc",
        "/openapi.json"
    ]
)
def test_documentation_endpoints(endpoint):
    application=create_app()
    with TestClient(application) as client:
        response=client.get(endpoint)
        assert response.status_code==200
        if endpoint=="/openapi.json":
            schema=response.json()
            assert "/" in schema["paths"]
            assert "/health" in schema["paths"]
            assert "/ready" in schema["paths"]
def test_independent_application_instances():
    first_service=Mock(spec=["ask"])
    second_service=Mock(spec=["ask"])
    @asynccontextmanager
    async def first_factory():
        yield first_service
    @asynccontextmanager
    async def second_factory():
        yield second_service
    first_app=create_app(first_factory)
    second_app=create_app(second_factory)
    with TestClient(first_app),TestClient(second_app):
        assert first_app.state.rag_service is first_service
        assert second_app.state.rag_service is second_service
        assert first_app.state.rag_service is not second_app.state.rag_service
    assert first_app.state.rag_service is None
    assert second_app.state.rag_service is None