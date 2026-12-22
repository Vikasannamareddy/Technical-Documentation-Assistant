import json
import logging
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from app.core.observability import (
    JSONFormatter,
    request_id_context,
    relevance_observer,
    record_relevance_decision
)
from app.api.metrics import APIMetrics
from app.api.lifecycle import ManagedRAGService
from app.retrieval.relevance_gate import SemanticRelevanceGate
@pytest.fixture
def metrics():
    return APIMetrics()
def test_json_logging_format():
    record=logging.LogRecord(
        name="app.api.test",
        level=logging.INFO,
        pathname="test.py",
        lineno=1,
        msg="Test message",
        args=(),
        exc_info=None
    )
    result=json.loads(
        JSONFormatter().format(record)
    )
    assert result["level"]=="INFO"
    assert result["message"]=="Test message"
    assert result["logger"]=="app.api.test"
    assert result["timestamp"]
def test_json_logging_request_id():
    token=request_id_context.set(
        "test-request-id"
    )
    try:
        record=logging.LogRecord(
            name="app.api.test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="Test message",
            args=(),
            exc_info=None
        )
        result=json.loads(
            JSONFormatter().format(record)
        )
        assert result["request_id"]=="test-request-id"
    finally:
        request_id_context.reset(token)
def test_request_context_reset():
    original=request_id_context.get()
    token=request_id_context.set("temporary-id")
    assert request_id_context.get()=="temporary-id"
    request_id_context.reset(token)
    assert request_id_context.get()==original
def test_request_id_propagates_to_rag_worker():
    service=SimpleNamespace(
        ask=lambda:request_id_context.get()
    )
    token=request_id_context.set(
        "worker-request-id"
    )
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            managed=ManagedRAGService(
                service=service,
                executor=executor
            )
            assert managed.ask()=="worker-request-id"
    finally:
        request_id_context.reset(token)
def test_relevance_observer():
    observer=Mock()
    token=relevance_observer.set(observer)
    try:
        record_relevance_decision(True)
        observer.assert_called_once_with(True)
    finally:
        relevance_observer.reset(token)
def test_relevance_without_observer():
    token=relevance_observer.set(None)
    try:
        record_relevance_decision(True)
    finally:
        relevance_observer.reset(token)
def test_independent_metric_registries():
    first=APIMetrics()
    second=APIMetrics()
    first.pipeline_executions.inc()
    assert first.registry.get_sample_value(
        "rag_pipeline_executions_total"
    )==1
    assert second.registry.get_sample_value(
        "rag_pipeline_executions_total"
    )==0
def test_http_request_counter(metrics):
    metrics.observe_http(
        method="GET",
        path="/health",
        status=200,
        latency_seconds=0.01
    )
    value=metrics.registry.get_sample_value(
        "rag_http_requests_total",
        {
            "method":"GET",
            "route":"/health",
            "status":"200"
        }
    )
    assert value==1
def test_http_latency_histogram(metrics):
    metrics.observe_http(
        method="GET",
        path="/health",
        status=200,
        latency_seconds=0.05
    )
    labels={
        "method":"GET",
        "route":"/health"
    }
    assert metrics.registry.get_sample_value(
        "rag_http_request_duration_seconds_count",
        labels
    )==1
    assert metrics.registry.get_sample_value(
        "rag_http_request_duration_seconds_sum",
        labels
    )==pytest.approx(0.05)
def test_unknown_path_uses_bounded_label(metrics):
    metrics.observe_http(
        method="GET",
        path="/random-user-generated-path",
        status=404,
        latency_seconds=0.01
    )
    assert metrics.registry.get_sample_value(
        "rag_http_requests_total",
        {
            "method":"GET",
            "route":"other",
            "status":"404"
        }
    )==1
def test_cache_metrics(metrics):
    metrics.observe_cache("HIT")
    metrics.observe_cache("MISS")
    metrics.observe_cache("HIT")
    assert metrics.registry.get_sample_value(
        "rag_cache_lookups_total",
        {"status":"HIT"}
    )==2
    assert metrics.registry.get_sample_value(
        "rag_cache_lookups_total",
        {"status":"MISS"}
    )==1
def test_gate_metrics_propagate_to_worker(metrics):
    semantic=Mock()
    semantic.retrieve.return_value=[
        SimpleNamespace(score=0.2)
    ]
    hybrid=Mock()
    gate=SemanticRelevanceGate(
        semantic_retriever=semantic,
        hybrid_retriever=hybrid,
        min_score=0.5
    )
    service=SimpleNamespace(
        ask=gate.retrieve
    )
    token=relevance_observer.set(
        metrics.record_relevance
    )
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            managed=ManagedRAGService(
                service=service,
                executor=executor
            )
            assert managed.ask("Unrelated question")==[]
    finally:
        relevance_observer.reset(token)
    assert metrics.registry.get_sample_value(
        "rag_relevance_decisions_total",
        {"decision":"rejected"}
    )==1
    hybrid.retrieve.assert_not_called()