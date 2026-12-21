import json
from types import SimpleNamespace
import pytest
from pydantic import ValidationError
from app.api.schemas import (
    QueryRequest,
    QueryResponse,
    TokenUsageResponse
)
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
        generation_attempts=2,
        repair_attempts=1,
        repair_succeeded=True,
        attempt_details=("Internal attempt details",)
    )
    context=SimpleNamespace(
        requested_top_k=10,
        retrieved_document_count=10,
        selected_document_count=5,
        filtered_document_count=5,
        unique_source_count=3,
        context_token_count=1500,
        estimated_input_tokens=1150,
        retrieval_latency_ms=35.0,
        prompt_building_latency_ms=5.0
    )
    return SimpleNamespace(
        query="How do Python exceptions work?",
        answer="Python handles exceptions using try and except. [S1]",
        status="answered",
        citations=(citation,),
        context_diagnostics=context,
        total_latency_ms=2550.0,
        answer_result=SimpleNamespace(
            diagnostics=generation
        )
    )
def test_default_request():
    request=QueryRequest(
        query="Python functions"
    )
    assert request.query=="Python functions"
    assert request.top_k is None
    assert request.source is None
def test_request_whitespace_normalization():
    request=QueryRequest(
        query="  Python functions  ",
        source="  python.html  "
    )
    assert request.query=="Python functions"
    assert request.source=="python.html"
@pytest.mark.parametrize(
    "top_k",
    [1,10,50]
)
def test_valid_top_k(top_k):
    request=QueryRequest(
        query="Python functions",
        top_k=top_k
    )
    assert request.top_k==top_k
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query":""},
        {"query":"   "},
        {"query":None},
        {"query":123},
        {"query":[]},
        {"query":"a"*4001},
        {"query":"Python","top_k":0},
        {"query":"Python","top_k":51},
        {"query":"Python","top_k":-1},
        {"query":"Python","top_k":True},
        {"query":"Python","top_k":5.0},
        {"query":"Python","top_k":"5"},
        {"query":"Python","source":""},
        {"query":"Python","source":"a"*2049},
        {"query":"Python","source":42},
        {"query":"Python","temperature":0.5}
    ]
)
def test_invalid_requests(payload):
    with pytest.raises(ValidationError):
        QueryRequest.model_validate(payload)
def test_maximum_lengths():
    request=QueryRequest(
        query="a"*4000,
        source="b"*2048
    )
    assert len(request.query)==4000
    assert len(request.source)==2048
def test_explicit_null_optional_fields():
    request=QueryRequest(
        query="Python",
        top_k=None,
        source=None
    )
    assert request.top_k is None
    assert request.source is None
def test_rag_response_conversion(rag_result):
    response=QueryResponse.from_rag_response(
        rag_result
    )
    assert response.query==rag_result.query
    assert response.answer==rag_result.answer
    assert response.status=="answered"
    assert len(response.citations)==1
    assert response.citations[0].citation_id=="S1"
    assert response.citations[0].chunk_id=="chunk-001"
    assert response.diagnostics.total_latency_ms==2550.0
    assert (
        response.diagnostics.context.selected_document_count
        ==5
    )
    assert (
        response.diagnostics.generation.usage.total_tokens
        ==1350
    )
    assert response.diagnostics.generation.generation_attempts==2
    assert response.diagnostics.generation.repair_attempts==1
    assert response.diagnostics.generation.repair_succeeded is True
def test_internal_fields_are_excluded(rag_result):
    response=QueryResponse.from_rag_response(
        rag_result
    )
    payload=response.model_dump()
    assert "content" not in payload["citations"][0]
    assert (
        "attempt_details"
        not in payload["diagnostics"]["generation"]
    )
    assert "answer_result" not in payload
def test_insufficient_evidence_response(rag_result):
    rag_result.status="insufficient_evidence"
    rag_result.answer="Insufficient documentation available."
    rag_result.citations=()
    response=QueryResponse.from_rag_response(
        rag_result
    )
    assert response.status=="insufficient_evidence"
    assert response.citations==[]
def test_unavailable_token_usage(rag_result):
    usage=rag_result.answer_result.diagnostics.usage
    usage.prompt_tokens=None
    usage.completion_tokens=None
    usage.total_tokens=None
    response=QueryResponse.from_rag_response(
        rag_result
    )
    token_usage=response.diagnostics.generation.usage
    assert token_usage.prompt_tokens is None
    assert token_usage.completion_tokens is None
    assert token_usage.total_tokens is None
@pytest.mark.parametrize(
    "field_name",
    [
        "prompt_tokens",
        "completion_tokens",
        "total_tokens"
    ]
)
def test_negative_token_usage(field_name):
    payload={
        "prompt_tokens":100,
        "completion_tokens":20,
        "total_tokens":120
    }
    payload[field_name]=-1
    with pytest.raises(ValidationError):
        TokenUsageResponse.model_validate(payload)
@pytest.mark.parametrize(
    "latency",
    [
        -1.0,
        float("nan"),
        float("inf")
    ]
)
def test_invalid_latency(rag_result,latency):
    rag_result.total_latency_ms=latency
    with pytest.raises(ValidationError):
        QueryResponse.from_rag_response(
            rag_result
        )
def test_invalid_response_status(rag_result):
    rag_result.status="unknown"
    with pytest.raises(ValidationError):
        QueryResponse.from_rag_response(
            rag_result
        )
def test_json_serialization(rag_result):
    response=QueryResponse.from_rag_response(
        rag_result
    )
    payload=json.loads(
        response.model_dump_json()
    )
    assert payload["status"]=="answered"
    assert payload["citations"][0]["citation_id"]=="S1"
    restored=QueryResponse.model_validate(payload)
    assert restored==response