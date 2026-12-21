from threading import get_ident
from unittest.mock import Mock
import pytest
from fastapi.testclient import TestClient
from app.api.application import create_app
from app.api.lifecycle import rag_service_lifespan
def test_service_startup_and_cleanup():
    events=[]
    service=Mock(spec=["ask"])
    def builder(resources):
        events.append("initialize")
        resources.callback(
            events.append,
            "cleanup"
        )
        return service
    application=create_app(
        lambda:rag_service_lifespan(
            builder=builder
        )
    )
    with TestClient(application) as client:
        assert events==["initialize"]
        assert client.get("/ready").status_code==200
    assert events==["initialize","cleanup"]
    assert application.state.rag_service is None
def test_cleanup_reverse_order():
    events=[]
    service=Mock(spec=["ask"])
    def builder(resources):
        resources.callback(
            events.append,
            "qdrant"
        )
        resources.callback(
            events.append,
            "groq"
        )
        return service
    application=create_app(
        lambda:rag_service_lifespan(
            builder=builder
        )
    )
    with TestClient(application):
        assert events==[]
    assert events==["groq","qdrant"]
def test_partial_initialization_failure():
    events=[]
    def builder(resources):
        resources.callback(
            events.append,
            "qdrant_closed"
        )
        raise RuntimeError(
            "Groq initialization failed"
        )
    application=create_app(
        lambda:rag_service_lifespan(
            builder=builder
        )
    )
    with pytest.raises(
        RuntimeError,
        match="Groq initialization failed"
    ):
        with TestClient(application):
            pass
    assert events==["qdrant_closed"]
    assert application.state.rag_service is None
def test_managed_service_delegates_query():
    service=Mock(spec=["ask"])
    service.ask.return_value="Generated answer"
    def builder(resources):
        return service
    application=create_app(
        lambda:rag_service_lifespan(
            builder=builder
        )
    )
    with TestClient(application):
        result=application.state.rag_service.ask(
            "Python functions",
            top_k=5
        )
        assert result=="Generated answer"
        service.ask.assert_called_once_with(
            "Python functions",
            top_k=5
        )
def test_worker_thread_consistency():
    threads={}
    service=Mock(spec=["ask"])
    def execute_query(query):
        threads["query"]=get_ident()
        return "Generated answer"
    service.ask.side_effect=execute_query
    def cleanup():
        threads["cleanup"]=get_ident()
    def builder(resources):
        threads["startup"]=get_ident()
        resources.callback(cleanup)
        return service
    application=create_app(
        lambda:rag_service_lifespan(
            builder=builder
        )
    )
    with TestClient(application):
        result=application.state.rag_service.ask(
            "Test query"
        )
        assert result=="Generated answer"
    assert (
        threads["startup"]
        ==threads["query"]
        ==threads["cleanup"]
    )
@pytest.mark.parametrize(
    "invalid_service",
    [None,object()]
)
def test_invalid_service_cleanup(invalid_service):
    events=[]
    def builder(resources):
        resources.callback(
            events.append,
            "cleanup"
        )
        return invalid_service
    application=create_app(
        lambda:rag_service_lifespan(
            builder=builder
        )
    )
    with pytest.raises(
        RuntimeError,
        match="valid RAG service"
    ):
        with TestClient(application):
            pass
    assert events==["cleanup"]