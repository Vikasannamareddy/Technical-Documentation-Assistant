from contextlib import asynccontextmanager
from unittest.mock import Mock
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from app.api.application import create_app
from app.api.config import APISettings
from app.api.schemas import QueryRequest
from app.api.input_validation import (
    validate_query_characters,
    validate_source_characters
)
@pytest.mark.parametrize(
    "query",
    [
        "How do Python functions work?",
        "Explain __init__ in Python",
        "What is HTTPException(status_code=404)?",
        "Explain this code:\ndef add(a,b):\n\treturn a+b",
        "Line one\r\nLine two",
        "What is the meaning of café?",
        "Explain α and β in Python",
        "What does 🚀 mean?",
        "Explain x != y and x >= y",
        "How do I use app.get('/items/{item_id}')?"
    ]
)
def test_valid_query_characters(query):
    assert validate_query_characters(query)==query
@pytest.mark.parametrize(
    "character",
    [
        "\x00",
        "\x01",
        "\x07",
        "\x08",
        "\x0b",
        "\x0c",
        "\x1b",
        "\x7f",
        "\x85",
        "\x9f"
    ]
)
def test_invalid_query_control_characters(character):
    with pytest.raises(ValueError,match="control character"):
        validate_query_characters(
            f"Python{character}functions"
        )
@pytest.mark.parametrize("character",["\ud800","\udfff"])
def test_invalid_query_unicode(character):
    with pytest.raises(ValueError,match="Unicode"):
        validate_query_characters(character)
@pytest.mark.parametrize("value",[None,123,True,[],{}])
def test_invalid_query_utility_type(value):
    with pytest.raises(TypeError):
        validate_query_characters(value)
@pytest.mark.parametrize(
    "source",
    [
        "https://docs.python.org/3.11/tutorial/controlflow.html",
        "https://fastapi.tiangolo.com/tutorial/",
        "python.html",
        "fastapi documentation",
        "documentation/python/functions.md"
    ]
)
def test_valid_source_characters(source):
    assert validate_source_characters(source)==source
@pytest.mark.parametrize(
    "character",
    [
        "\x00",
        "\n",
        "\r",
        "\t",
        "\x1b",
        "\x7f",
        "\x85"
    ]
)
def test_invalid_source_control_characters(character):
    with pytest.raises(ValueError,match="control character"):
        validate_source_characters(
            f"python{character}.html"
        )
@pytest.mark.parametrize("character",["\ud800","\udfff"])
def test_invalid_source_unicode(character):
    with pytest.raises(ValueError,match="Unicode"):
        validate_source_characters(character)
@pytest.mark.parametrize("value",[None,123,True,[],{}])
def test_invalid_source_utility_type(value):
    with pytest.raises(TypeError):
        validate_source_characters(value)
def test_query_whitespace_normalization():
    request=QueryRequest(
        query="  Explain Python functions  "
    )
    assert request.query=="Explain Python functions"
def test_multiline_query_preserves_indentation():
    query="Explain this code:\ndef add(a,b):\n    return a+b"
    request=QueryRequest(query=query)
    assert request.query==query
def test_query_preserves_tabs():
    query="Explain:\n\tprint('Hello')"
    request=QueryRequest(query=query)
    assert request.query==query
def test_source_whitespace_normalization():
    request=QueryRequest(
        query="Explain functions",
        source="  python.html  "
    )
    assert request.source=="python.html"
def test_optional_source():
    request=QueryRequest(query="Explain Python")
    assert request.source is None
def test_explicit_null_source():
    request=QueryRequest(
        query="Explain Python",
        source=None
    )
    assert request.source is None
@pytest.mark.parametrize(
    "query",
    [
        "",
        " ",
        "\n\t",
        "\x00Python",
        "Python\x00",
        "Python\x1bfunctions",
        "Python\x85functions",
        "\ud800"
    ]
)
def test_schema_rejects_invalid_queries(query):
    with pytest.raises(ValidationError):
        QueryRequest(query=query)
@pytest.mark.parametrize(
    "source",
    [
        "",
        " ",
        "\tpython.html",
        "python.html\n",
        "python\x00.html",
        "\udfff"
    ]
)
def test_schema_rejects_invalid_sources(source):
    with pytest.raises(ValidationError):
        QueryRequest(
            query="Explain Python",
            source=source
        )
@pytest.mark.parametrize("query",[None,123,True,[],{}])
def test_schema_rejects_invalid_query_types(query):
    with pytest.raises(ValidationError):
        QueryRequest(query=query)
@pytest.mark.parametrize("source",[123,True,[],{}])
def test_schema_rejects_invalid_source_types(source):
    with pytest.raises(ValidationError):
        QueryRequest(
            query="Explain Python",
            source=source
        )
def test_schema_preserves_technical_identifiers():
    query="Explain HTTPException and __init__"
    request=QueryRequest(query=query)
    assert request.query==query
def test_schema_accepts_maximum_query_length():
    request=QueryRequest(query="a"*4000)
    assert len(request.query)==4000
def test_schema_accepts_maximum_source_length():
    request=QueryRequest(
        query="Explain Python",
        source="a"*2048
    )
    assert len(request.source)==2048
@pytest.fixture
def service():
    return Mock()
@pytest.fixture
def client(service):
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
        yield client
@pytest.mark.parametrize(
    "payload",
    [
        {"query":""},
        {"query":"   "},
        {"query":"Python\x00functions"},
        {"query":"Python\x1bfunctions"},
        {"query":"Explain Python","source":"python.html\n"},
        {"query":"Explain Python","source":"\tpython.html"},
        {"query":"Explain Python","source":123},
        {"query":"Explain Python","top_k":0},
        {"query":"Explain Python","top_k":51},
        {"query":"Explain Python","top_k":True},
        {"query":"Explain Python","top_k":"5"},
        {"query":"Explain Python","unknown_field":True},
        {"query":"a"*4001},
        {"query":"Explain Python","source":"a"*2049},
        {"query":None},
        {},
        [],
        "Explain Python",
        None
    ]
)
def test_invalid_api_requests_do_not_call_service(
    client,
    service,
    payload
):
    response=client.post(
        "/api/v1/query",
        json=payload
    )
    assert response.status_code==422
    service.ask.assert_not_called()
@pytest.mark.parametrize(
    "body",
    [
        '{"query":',
        '{"query":"Python"',
        '{"query":invalid}',
        '{"query":"Python",}',
        '{'
    ]
)
def test_malformed_json_does_not_call_service(
    client,
    service,
    body
):
    response=client.post(
        "/api/v1/query",
        content=body,
        headers={"Content-Type":"application/json"}
    )
    assert response.status_code==422
    service.ask.assert_not_called()
def test_validation_failure_preserves_request_id(client,service):
    response=client.post(
        "/api/v1/query",
        json={"query":"Python\x00"}
    )
    assert response.status_code==422
    assert response.headers.get("X-Request-ID")
    service.ask.assert_not_called()
def test_validation_failure_preserves_process_time(client,service):
    response=client.post(
        "/api/v1/query",
        json={"query":"Python\x00"}
    )
    assert response.status_code==422
    assert float(response.headers["X-Process-Time-MS"])>=0
    service.ask.assert_not_called()
