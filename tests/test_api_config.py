from contextlib import asynccontextmanager
from unittest.mock import Mock
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from app.api.application import create_app
from app.api.config import APISettings
from app.generation.exceptions import GenerationError
@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    variables=[
        "API_MAX_QUERY_CHARS",
        "API_MAX_TOP_K",
        "API_DEFAULT_TOP_K",
        "API_MAX_SOURCE_CHARS"
    ]
    for variable in variables:
        monkeypatch.delenv(
            variable,
            raising=False
        )
def test_default_settings():
    settings=APISettings(
        _env_file=None
    )
    assert settings.max_query_chars==4000
    assert settings.max_top_k==50
    assert settings.default_top_k==10
    assert settings.max_source_chars==2048
def test_environment_configuration(monkeypatch):
    monkeypatch.setenv(
        "API_MAX_TOP_K",
        "20"
    )
    monkeypatch.setenv(
        "API_DEFAULT_TOP_K",
        "5"
    )
    settings=APISettings(
        _env_file=None
    )
    assert settings.max_top_k==20
    assert settings.default_top_k==5
def test_dotenv_configuration(tmp_path):
    env_file=tmp_path/".env.api"
    env_file.write_text(
        "API_MAX_TOP_K=15\n"
        "API_DEFAULT_TOP_K=5\n",
        encoding="utf-8"
    )
    settings=APISettings(
        _env_file=env_file
    )
    assert settings.max_top_k==15
    assert settings.default_top_k==5
@pytest.mark.parametrize(
    "values",
    [
        {"max_query_chars":0},
        {"max_query_chars":4001},
        {"max_top_k":0},
        {"max_top_k":51},
        {"max_source_chars":2049},
        {"max_top_k":5,"default_top_k":10}
    ]
)
def test_invalid_configuration(values):
    with pytest.raises(ValidationError):
        APISettings(
            _env_file=None,
            **values
        )
@pytest.fixture
def configured_client():
    settings=APISettings(
        _env_file=None,
        max_query_chars=100,
        max_top_k=20,
        default_top_k=5,
        max_source_chars=50
    )
    service=Mock(spec=["ask"])
    service.ask.side_effect=GenerationError(
        "Intentional test generation failure"
    )
    @asynccontextmanager
    async def service_factory():
        yield service
    application=create_app(
        service_factory=service_factory,
        api_settings=settings
    )
    with TestClient(application) as client:
        yield client,service
@pytest.mark.parametrize(
    "payload,expected_message",
    [
        (
            {"query":"a"*101},
            "Query exceeds"
        ),
        (
            {"query":"Python","top_k":21},
            "top_k exceeds"
        ),
        (
            {"query":"Python","source":"a"*51},
            "Source exceeds"
        )
    ]
)
def test_operational_limits(
    configured_client,
    payload,
    expected_message
):
    client,service=configured_client
    response=client.post(
        "/api/v1/query",
        json=payload
    )
    assert response.status_code==422
    assert expected_message in response.json()["detail"]
    service.ask.assert_not_called()
def test_configured_default_top_k(
    configured_client
):
    client,service=configured_client
    response=client.post(
        "/api/v1/query",
        json={
            "query":"Python functions"
        }
    )
    assert response.status_code==502
    service.ask.assert_called_once_with(
        query="Python functions",
        top_k=5,
        source=None
    )
def test_explicit_top_k(
    configured_client
):
    client,service=configured_client
    response=client.post(
        "/api/v1/query",
        json={
            "query":"Python functions",
            "top_k":15
        }
    )
    assert response.status_code==502
    service.ask.assert_called_once_with(
        query="Python functions",
        top_k=15,
        source=None
    )
def test_application_configuration_isolation():
    first_settings=APISettings(
        _env_file=None,
        max_top_k=20,
        default_top_k=5
    )
    second_settings=APISettings(
        _env_file=None,
        max_top_k=30,
        default_top_k=15
    )
    first_app=create_app(
        api_settings=first_settings
    )
    second_app=create_app(
        api_settings=second_settings
    )
    assert first_app.state.api_settings is first_settings
    assert second_app.state.api_settings is second_settings
    assert first_app.state.api_settings.default_top_k==5
    assert second_app.state.api_settings.default_top_k==15