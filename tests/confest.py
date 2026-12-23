import pytest
@pytest.fixture(autouse=True)
def isolate_api_security_environment(monkeypatch):
    monkeypatch.delenv("RAG_API_AUTH_REQUIRED",raising=False)
    monkeypatch.delenv("RAG_API_ACCESS_KEY",raising=False)
    monkeypatch.delenv("RAG_API_RATE_LIMIT",raising=False)
    monkeypatch.delenv("RAG_API_RATE_WINDOW_SECONDS",raising=False)