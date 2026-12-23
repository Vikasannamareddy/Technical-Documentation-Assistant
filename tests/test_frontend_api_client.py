import httpx
import pytest
from frontend.api_client import (
    RAGAPIClient,
    FrontendAPIError
)
def create_client(handler):
    return RAGAPIClient(
        transport=httpx.MockTransport(handler)
    )
def create_response(status="answered"):
    return {
        "query":"Python functions",
        "answer":"Python functions use the def keyword.",
        "status":status,
        "citations":[
            {
                "citation_id":"S1",
                "source":"https://docs.python.org/3.11/tutorial/controlflow.html"
            }
        ],
        "diagnostics":{},
        "metadata":{}
    }
def test_successful_query():
    def handler(request):
        assert request.method=="POST"
        assert request.url.path=="/api/v1/query"
        return httpx.Response(
            200,
            json=create_response(),
            headers={"X-Cache":"MISS"}
        )
    client=create_client(handler)
    result=client.ask("Python functions")
    assert result.status=="answered"
    assert result.answer=="Python functions use the def keyword."
    assert len(result.citations)==1
    assert result.cache_status=="MISS"
def test_default_top_k_not_sent():
    import json
    def handler(request):
        payload=json.loads(request.content)
        assert "top_k" not in payload
        return httpx.Response(
            200,
            json=create_response()
        )
    client=create_client(handler)
    client.ask("Python functions")
def test_explicit_top_k():
    import json
    def handler(request):
        payload=json.loads(request.content)
        assert payload["top_k"]==20
        return httpx.Response(
            200,
            json=create_response()
        )
    client=create_client(handler)
    client.ask("Python functions",top_k=20)
def test_insufficient_evidence():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "answer":"I cannot answer this question from the available documentation.",
                "status":"insufficient_evidence",
                "citations":[]
            }
        )
    client=create_client(handler)
    result=client.ask("What causes earthquakes?")
    assert result.status=="insufficient_evidence"
    assert result.citations==[]
@pytest.mark.parametrize(
    "status_code,expected",
    [
        (400,"invalid"),
        (401,"Authentication"),
        (403,"denied"),
        (422,"validation"),
        (429,"Too many requests"),
        (500,"internal server error"),
        (502,"generation"),
        (503,"not ready"),
        (504,"timed out")
    ]
)
def test_http_errors(status_code,expected):
    def handler(request):
        return httpx.Response(status_code)
    client=create_client(handler)
    with pytest.raises(FrontendAPIError,match=expected):
        client.ask("Python functions")
def test_connection_error():
    def handler(request):
        raise httpx.ConnectError(
            "Connection failed",
            request=request
        )
    client=create_client(handler)
    with pytest.raises(
        FrontendAPIError,
        match="Cannot connect"
    ):
        client.ask("Python functions")
def test_timeout():
    def handler(request):
        raise httpx.ReadTimeout(
            "Timeout",
            request=request
        )
    client=create_client(handler)
    with pytest.raises(
        FrontendAPIError,
        match="timed out"
    ):
        client.ask("Python functions")
def test_invalid_json():
    def handler(request):
        return httpx.Response(
            200,
            text="Invalid JSON"
        )
    client=create_client(handler)
    with pytest.raises(FrontendAPIError,match="invalid response"):
        client.ask("Python functions")
@pytest.mark.parametrize(
    "response_data",
    [
        [],
        {},
        {"status":"unknown","answer":"Test","citations":[]},
        {"status":"answered","answer":None,"citations":[]},
        {"status":"answered","answer":"Test","citations":"Invalid"},
        {"status":"answered","answer":"Test","citations":[None]}
    ]
)
def test_invalid_response_format(response_data):
    def handler(request):
        return httpx.Response(
            200,
            json=response_data
        )
    client=create_client(handler)
    with pytest.raises(
        FrontendAPIError,
        match="Unexpected response format"
    ):
        client.ask("Python functions")
@pytest.mark.parametrize(
    "query",
    ["","   ",None,123]
)
def test_invalid_query(query):
    client=RAGAPIClient()
    with pytest.raises(ValueError):
        client.ask(query)
@pytest.mark.parametrize(
    "top_k",
    [0,-1,51,True,"20"]
)
def test_invalid_top_k(top_k):
    client=RAGAPIClient()
    with pytest.raises(ValueError):
        client.ask("Python functions",top_k=top_k)
def test_access_key_header():
    def handler(request):
        assert request.headers["Authorization"]=="Bearer test-key"
        return httpx.Response(
            200,
            json=create_response()
        )
    client=RAGAPIClient(
        transport=httpx.MockTransport(handler),
        access_key="test-key"
    )
    assert client.ask("Python functions").status=="answered"