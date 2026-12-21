from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from fastapi.testclient import TestClient
from app.api.application import create_app
from app.generation.exceptions import GenerationError
from app.api.config import APISettings
QUERY_ENDPOINT="/api/v1/query"
@pytest.fixture
def rag_result():
    citation=SimpleNamespace(
        citation_id="S1",
        chunk_id="chunk-001",
        source="https://docs.python.org/3.11/tutorial/errors.html",
        title="Errors and Exceptions",
        framework="python",
        topic="exceptions",
        content="Internal document content"
    )
    usage=SimpleNamespace(
        prompt_tokens=1200,
        completion_tokens=150,
        total_tokens=1350
    )
    generation=SimpleNamespace(
        model="openai/gpt-oss-20b",
        api_called=True,
        finish_reason="stop",
        usage=usage,
        llm_latency_ms=2500.0,
        citation_validation_latency_ms=1.5,
        generation_attempts=1,
        repair_attempts=0,
        repair_succeeded=False
    )
    context=SimpleNamespace(
        requested_top_k=10,
        retrieved_document_count=10,
        selected_document_count=5,
        filtered_document_count=5,
        unique_source_count=3,
        context_token_count=1000,
        estimated_input_tokens=1150,
        retrieval_latency_ms=35.0,
        prompt_building_latency_ms=5.0
    )
    return SimpleNamespace(
        query="How do Python exceptions work?",
        answer=(
            "Python handles exceptions using "
            "try and except blocks. [S1]"
        ),
        status="answered",
        citations=(citation,),
        context_diagnostics=context,
        total_latency_ms=2550.0,
        answer_result=SimpleNamespace(
            diagnostics=generation
        )
    )
@pytest.fixture
def api_client(rag_result):
    service=Mock(spec=["ask"])
    service.ask.return_value=rag_result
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
    application=create_app(
        service_factory=service_factory,
        api_settings=settings
    )
    with TestClient(application) as client:
        yield client,service
def test_successful_query(api_client):
    client,service=api_client
    response=client.post(
        QUERY_ENDPOINT,
        json={
            "query":"How do Python exceptions work?",
            "top_k":5,
            "source":"python.html"
        }
    )
    assert response.status_code==200
    payload=response.json()
    assert payload["status"]=="answered"
    assert payload["query"]=="How do Python exceptions work?"
    assert "[S1]" in payload["answer"]
    assert len(payload["citations"])==1
    assert payload["citations"][0]["citation_id"]=="S1"
    assert payload["diagnostics"]["total_latency_ms"]==2550.0
    assert (
        payload["diagnostics"]["generation"]["usage"]["total_tokens"]
        ==1350
    )
    assert "content" not in payload["citations"][0]
    service.ask.assert_called_once_with(
        query="How do Python exceptions work?",
        top_k=5,
        source="python.html"
    )
def test_default_request_parameters(api_client):
    client,service=api_client
    response=client.post(
        QUERY_ENDPOINT,
        json={
            "query":"  Python exceptions  "
        }
    )
    assert response.status_code==200
    service.ask.assert_called_once_with(
        query="Python exceptions",
        top_k=10,
        source=None
    )
def test_insufficient_evidence(
    api_client,
    rag_result
):
    client,service=api_client
    rag_result.status="insufficient_evidence"
    rag_result.answer="Insufficient documentation available."
    rag_result.citations=()
    response=client.post(
        QUERY_ENDPOINT,
        json={
            "query":"How do I cook biryani?"
        }
    )
    assert response.status_code==200
    payload=response.json()
    assert payload["status"]=="insufficient_evidence"
    assert payload["citations"]==[]
    service.ask.assert_called_once()
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query":""},
        {"query":"   "},
        {"query":123},
        {"query":"a"*4001},
        {"query":"Python","top_k":0},
        {"query":"Python","top_k":51},
        {"query":"Python","unexpected":True}
    ]
)
def test_invalid_requests(api_client,payload):
    client,service=api_client
    response=client.post(
        QUERY_ENDPOINT,
        json=payload
    )
    assert response.status_code==422
    service.ask.assert_not_called()
def test_service_unavailable():
    application=create_app()
    with TestClient(application) as client:
        response=client.post(
            QUERY_ENDPOINT,
            json={
                "query":"Python functions"
            }
        )
        assert response.status_code==503
        data=response.json()
        assert data["detail"]=="RAG service is not ready"
        assert data["error_code"]=="SERVICE_UNAVAILABLE"
        assert data["metadata"]["request_id"]==response.headers["X-Request-ID"]
def test_generation_error(api_client):
    client,service=api_client
    service.ask.side_effect=GenerationError(
        "Internal provider error"
    )
    response=client.post(
        QUERY_ENDPOINT,
        json={
            "query":"Python functions"
        }
    )
    assert response.status_code==502
    data=response.json()
    assert data["detail"]=="Answer generation failed"
    assert data["error_code"]=="ANSWER_GENERATION_FAILED"
    assert data["metadata"]["request_id"]==response.headers["X-Request-ID"]
    assert "Internal provider error" not in response.text
    service.ask.assert_called_once()
def test_unexpected_internal_error():
    service=Mock(spec=["ask"])
    service.ask.side_effect=RuntimeError(
        "Internal private details"
    )
    @asynccontextmanager
    async def service_factory():
        yield service
    application=create_app(
        service_factory=service_factory
    )
    with TestClient(
        application,
        raise_server_exceptions=False
    ) as client:
        response=client.post(
            QUERY_ENDPOINT,
            json={
                "query":"Python functions"
            }
        )
        assert response.status_code==500
        assert "Internal private details" not in response.text
def test_query_openapi_documentation(api_client):
    client,service=api_client
    response=client.get("/openapi.json")
    assert response.status_code==200
    schema=response.json()
    operation=schema["paths"][QUERY_ENDPOINT]["post"]
    assert "requestBody" in operation
    assert "200" in operation["responses"]
    assert "422" in operation["responses"]
    assert "502" in operation["responses"]
    assert "503" in operation["responses"]
    assert "QueryRequest" in schema["components"]["schemas"]
    assert "QueryResponse" in schema["components"]["schemas"]
    service.ask.assert_not_called()
def test_unsupported_http_method(api_client):
    client,service=api_client
    response=client.get(
        QUERY_ENDPOINT
    )
    assert response.status_code==405
    service.ask.assert_not_called()