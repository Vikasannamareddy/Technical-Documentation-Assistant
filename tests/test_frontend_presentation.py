import json
import pytest
from frontend.api_client import QueryResult
from frontend.presentation import (
    as_dict,
    valid_number,
    extract_metrics,
    format_latency,
    format_count,
    summarize_conversation,
    export_conversation
)
@pytest.fixture
def result():
    return QueryResult(
        query="Python functions",
        answer="Python functions use the def keyword.",
        status="answered",
        citations=[
            {
                "citation_id":"S1",
                "source":"https://docs.python.org/3.11/tutorial/controlflow.html"
            }
        ],
        diagnostics={
            "total_latency_ms":1500,
            "context":{
                "requested_top_k":20,
                "retrieved_document_count":20,
                "selected_document_count":5,
                "context_token_count":1300,
                "retrieval_latency_ms":100
            },
            "generation":{
                "model":"openai/gpt-oss-20b",
                "api_called":True,
                "llm_latency_ms":1300,
                "generation_attempts":1,
                "repair_attempts":0,
                "usage":{
                    "prompt_tokens":1500,
                    "completion_tokens":300,
                    "total_tokens":1800
                }
            }
        },
        metadata={"request_id":"test-request"},
        cache_status="MISS"
    )
def test_as_dict():
    assert as_dict({"a":1})=={"a":1}
    assert as_dict(None)=={}
    assert as_dict([])=={}
@pytest.mark.parametrize(
    "value",
    [None,True,False,-1,"100",float("nan"),float("inf")]
)
def test_invalid_number(value):
    assert valid_number(value) is None
@pytest.mark.parametrize(
    "value",
    [0,10,25.5]
)
def test_valid_number(value):
    assert valid_number(value)==value
def test_extract_metrics(result):
    metrics=extract_metrics(result,elapsed_ms=1600)
    assert metrics["request_latency_ms"]==1600
    assert metrics["pipeline_latency_ms"]==1500
    assert metrics["retrieval_latency_ms"]==100
    assert metrics["llm_latency_ms"]==1300
    assert metrics["total_tokens"]==1800
    assert metrics["retrieved_documents"]==20
    assert metrics["selected_documents"]==5
    assert metrics["requested_top_k"]==20
    assert metrics["citation_count"]==1
    assert metrics["request_id"]=="test-request"
    assert metrics["cache_status"]=="MISS"
    assert metrics["api_called"] is True
def test_missing_diagnostics():
    result=QueryResult(
        query="Test",
        answer="Test answer",
        status="answered",
        citations=[],
        diagnostics={},
        metadata={},
        cache_status="UNKNOWN"
    )
    metrics=extract_metrics(result)
    assert metrics["total_tokens"] is None
    assert metrics["request_latency_ms"] is None
    assert metrics["retrieved_documents"] is None
    assert metrics["request_id"] is None
@pytest.mark.parametrize(
    "value,expected",
    [
        (0,"0.00 ms"),
        (100,"100.00 ms"),
        (999,"999.00 ms"),
        (1000,"1.00 s"),
        (1500,"1.50 s"),
        (None,"N/A"),
        (-10,"N/A")
    ]
)
def test_format_latency(value,expected):
    assert format_latency(value)==expected
@pytest.mark.parametrize(
    "value,expected",
    [
        (0,"0"),
        (1800,"1,800"),
        (None,"N/A"),
        (True,"N/A")
    ]
)
def test_format_count(value,expected):
    assert format_count(value)==expected
def test_empty_conversation():
    summary=summarize_conversation([])
    assert summary=={
        "questions":0,
        "answered":0,
        "abstained":0,
        "errors":0,
        "cache_hits":0
    }
def test_conversation_summary(result):
    messages=[
        {"role":"user","content":"Python functions"},
        {"role":"assistant","result":result},
        {"role":"user","content":"Another question"},
        {"role":"assistant","error":"Connection failed"}
    ]
    summary=summarize_conversation(messages)
    assert summary["questions"]==2
    assert summary["answered"]==1
    assert summary["errors"]==1
    assert summary["cache_hits"]==0
def test_cache_hit_summary(result):
    from dataclasses import replace
    cached=replace(
        result,
        cache_status="HIT"
    )
    summary=summarize_conversation([
        {"role":"assistant","result":cached}
    ])
    assert summary["cache_hits"]==1
def test_abstention_summary(result):
    from dataclasses import replace
    abstained=replace(
        result,
        status="insufficient_evidence",
        citations=[]
    )
    summary=summarize_conversation([
        {"role":"assistant","result":abstained}
    ])
    assert summary["abstained"]==1
    assert summary["answered"]==0
def test_export_conversation(result):
    messages=[
        {"role":"user","content":"Python functions"},
        {
            "role":"assistant",
            "result":result,
            "elapsed_ms":1600,
            "requested_top_k":20
        }
    ]
    exported=json.loads(
        export_conversation(messages)
    )
    assert len(exported)==2
    assert exported[0]["content"]=="Python functions"
    assert exported[1]["result"]["status"]=="answered"
    assert exported[1]["result"]["citations"][0]["citation_id"]=="S1"
    assert exported[1]["elapsed_ms"]==1600
    assert exported[1]["requested_top_k"]==20
def test_export_empty_conversation():
    assert json.loads(export_conversation([]))==[]
def test_export_error():
    messages=[
        {
            "role":"assistant",
            "error":"Backend unavailable"
        }
    ]
    assert json.loads(
        export_conversation(messages)
    )==messages
def test_llm_called_on_cache_miss(result):
    metrics=extract_metrics(result)
    assert metrics["api_called"] is True
    assert metrics["current_request_api_called"] is True
def test_llm_not_called_on_cache_hit(result):
    from dataclasses import replace
    cached=replace(
        result,
        cache_status="HIT"
    )
    metrics=extract_metrics(cached)
    assert metrics["api_called"] is True
    assert metrics["current_request_api_called"] is False
def test_llm_called_on_cache_bypass(result):
    from dataclasses import replace
    bypassed=replace(
        result,
        cache_status="BYPASS"
    )
    metrics=extract_metrics(bypassed)
    assert metrics["current_request_api_called"] is True
def test_llm_not_called_for_abstention(result):
    from dataclasses import replace
    abstained=replace(
        result,
        status="insufficient_evidence",
        citations=[],
        diagnostics={
            "generation":{
                "api_called":False
            }
        },
        cache_status="MISS"
    )
    metrics=extract_metrics(abstained)
    assert metrics["current_request_api_called"] is False