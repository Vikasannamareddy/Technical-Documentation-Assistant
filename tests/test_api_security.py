import pytest
from fastapi import FastAPI,Depends,HTTPException
from fastapi.testclient import TestClient
from app.api.security import (
    SlidingWindowRateLimiter,
    QuerySecurity,
    enforce_query_security
)
TEST_KEY="test-access-key-"+"x"*32
def test_authentication_disabled():
    security=QuerySecurity()
    security.authenticate(None)
    assert not security.authentication_enabled
def test_correct_access_key():
    security=QuerySecurity(access_key=TEST_KEY)
    security.authenticate(TEST_KEY)
    assert security.authentication_enabled
@pytest.mark.parametrize(
    "access_key",
    [None,"","incorrect-key"]
)
def test_invalid_access_key(access_key):
    security=QuerySecurity(access_key=TEST_KEY)
    with pytest.raises(HTTPException) as exc:
        security.authenticate(access_key)
    assert exc.value.status_code==401
    assert exc.value.headers["WWW-Authenticate"]=="Bearer"
@pytest.mark.parametrize(
    "access_key",
    ["","short","x"*32+" "]
)
def test_invalid_configured_key(access_key):
    with pytest.raises(ValueError):
        QuerySecurity(access_key=access_key)
def test_rate_limit_disabled():
    limiter=SlidingWindowRateLimiter(max_requests=0)
    for _ in range(100):
        assert limiter.acquire()==(True,0)
def test_rate_limit_exceeded():
    limiter=SlidingWindowRateLimiter(
        max_requests=2,
        window_seconds=60,
        clock=lambda:0
    )
    assert limiter.acquire()==(True,0)
    assert limiter.acquire()==(True,0)
    assert limiter.acquire()==(False,60)
def test_rate_limit_window_expiration():
    current_time=[0]
    limiter=SlidingWindowRateLimiter(
        max_requests=1,
        window_seconds=60,
        clock=lambda:current_time[0]
    )
    assert limiter.acquire()==(True,0)
    current_time[0]=30
    assert limiter.acquire()==(False,30)
    current_time[0]=60
    assert limiter.acquire()==(True,0)
def test_invalid_credentials_do_not_consume_limit():
    security=QuerySecurity(
        access_key=TEST_KEY,
        max_requests=1
    )
    with pytest.raises(HTTPException):
        security.authorize("wrong-key")
    security.authorize(TEST_KEY)
    with pytest.raises(HTTPException) as exc:
        security.authorize(TEST_KEY)
    assert exc.value.status_code==429
def test_required_key_missing(monkeypatch):
    monkeypatch.setenv(
        "RAG_API_AUTH_REQUIRED",
        "true"
    )
    monkeypatch.delenv(
        "RAG_API_ACCESS_KEY",
        raising=False
    )
    with pytest.raises(RuntimeError):
        QuerySecurity.from_environment()
def test_environment_configuration(monkeypatch):
    monkeypatch.setenv(
        "RAG_API_AUTH_REQUIRED",
        "true"
    )
    monkeypatch.setenv(
        "RAG_API_ACCESS_KEY",
        TEST_KEY
    )
    monkeypatch.setenv(
        "RAG_API_RATE_LIMIT",
        "5"
    )
    security=QuerySecurity.from_environment()
    assert security.authentication_enabled
    assert security.rate_limiter.max_requests==5
    security.authenticate(TEST_KEY)
def test_invalid_rate_limit():
    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(max_requests=-1)
def test_invalid_window():
    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(
            max_requests=10,
            window_seconds=0
        )
@pytest.fixture
def secured_client():
    app=FastAPI()
    app.state.query_security=QuerySecurity(
        access_key=TEST_KEY,
        max_requests=2
    )
    @app.post(
        "/query",
        dependencies=[
            Depends(enforce_query_security)
        ]
    )
    async def query():
        return {"status":"answered"}
    @app.get("/health")
    async def health():
        return {"status":"healthy"}
    with TestClient(app) as client:
        yield client
def test_endpoint_requires_authentication(secured_client):
    response=secured_client.post("/query")
    assert response.status_code==401
def test_endpoint_rejects_invalid_key(secured_client):
    response=secured_client.post(
        "/query",
        headers={
            "Authorization":"Bearer invalid-key"
        }
    )
    assert response.status_code==401
def test_endpoint_accepts_valid_key(secured_client):
    response=secured_client.post(
        "/query",
        headers={
            "Authorization":f"Bearer {TEST_KEY}"
        }
    )
    assert response.status_code==200
def test_endpoint_rate_limit(secured_client):
    headers={
        "Authorization":f"Bearer {TEST_KEY}"
    }
    assert secured_client.post(
        "/query",
        headers=headers
    ).status_code==200
    assert secured_client.post(
        "/query",
        headers=headers
    ).status_code==200
    response=secured_client.post(
        "/query",
        headers=headers
    )
    assert response.status_code==429
    assert int(response.headers["Retry-After"])>0
def test_health_remains_accessible(secured_client):
    response=secured_client.get("/health")
    assert response.status_code==200
def test_actual_application_security(monkeypatch):
    from app.api.application import create_app
    monkeypatch.setenv(
        "RAG_API_AUTH_REQUIRED",
        "true"
    )
    monkeypatch.setenv(
        "RAG_API_ACCESS_KEY",
        TEST_KEY
    )
    monkeypatch.setenv(
        "RAG_API_RATE_LIMIT",
        "1"
    )
    application=create_app()
    payload={"query":"Python functions"}
    with TestClient(application) as client:
        response=client.post(
            "/api/v1/query",
            json=payload
        )
        assert response.status_code==401
        assert response.headers["WWW-Authenticate"]=="Bearer"
        response=client.post(
            "/api/v1/query",
            json=payload,
            headers={
                "Authorization":"Bearer incorrect-key"
            }
        )
        assert response.status_code==401
        headers={
            "Authorization":f"Bearer {TEST_KEY}"
        }
        response=client.post(
            "/api/v1/query",
            json=payload,
            headers=headers
        )
        assert response.status_code==503
        response=client.post(
            "/api/v1/query",
            json=payload,
            headers=headers
        )
        assert response.status_code==429
        assert int(response.headers["Retry-After"])>0
        assert client.get("/health").status_code==200