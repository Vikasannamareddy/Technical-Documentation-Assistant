from types import SimpleNamespace
from unittest.mock import Mock,patch
from pydantic import SecretStr
import pytest
from groq import APIConnectionError
import httpx
from app.generation.groq_client import GroqLLMClient
from app.generation.exceptions import (
    LLMInitializationError,
    LLMRequestError,
    InvalidLLMResponseError,
    IncompleteGenerationError
)
@pytest.fixture(autouse=True)
def mock_settings():
    settings=SimpleNamespace(
        GROQ_API_KEY=SecretStr("test-key"),
        GROQ_CHAT_MODEL="openai/gpt-oss-20b",
        GROQ_TEMPERATURE=0.1,
        GROQ_TIMEOUT=30,
        GROQ_MAX_RETRIES=3
    )
    with patch(
        "app.generation.groq_client.get_settings",
        return_value=settings
    ):
        yield settings
@pytest.fixture
def messages():
    return [
        {
            "role":"system",
            "content":"Answer using documentation."
        },
        {
            "role":"user",
            "content":"Explain Python exceptions."
        }
    ]
@pytest.fixture
def response():
    return SimpleNamespace(
        id="completion-1",
        model="openai/gpt-oss-20b",
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    content="Python uses try and except [S1]."
                )
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120
        )
    )
@pytest.fixture
def sdk(response):
    client=Mock()
    client.chat.completions.create.return_value=response
    return client
@pytest.fixture
def client(sdk):
    return GroqLLMClient(client=sdk)
def test_default_initialization(mock_settings):
    with patch(
        "app.generation.groq_client.Groq"
    ) as factory:
        GroqLLMClient()
    factory.assert_called_once_with(
        api_key="test-key",
        timeout=30,
        max_retries=3
    )
def test_initialization_failure():
    with patch(
        "app.generation.groq_client.Groq",
        side_effect=RuntimeError("Initialization failed")
    ):
        with pytest.raises(LLMInitializationError):
            GroqLLMClient()
def test_valid_generation(client,messages):
    result=client.generate(messages,100)
    assert result.content=="Python uses try and except [S1]."
    assert result.finish_reason=="stop"
    assert result.request_id=="completion-1"
    assert result.latency_ms>=0
def test_request_parameters(client,sdk,messages):
    client.generate(messages,100)
    sdk.chat.completions.create.assert_called_once_with(
        model="openai/gpt-oss-20b",
        messages=messages,
        temperature=0.1,
        max_completion_tokens=100,
        stream=False
    )
def test_usage(client,messages):
    result=client.generate(messages,100)
    assert result.usage.prompt_tokens==100
    assert result.usage.completion_tokens==20
    assert result.usage.total_tokens==120
def test_missing_usage(client,messages,response):
    response.usage=None
    result=client.generate(messages,100)
    assert result.usage.is_available is False
def test_invalid_usage(client,messages,response):
    response.usage.prompt_tokens=-1
    with pytest.raises(InvalidLLMResponseError):
        client.generate(messages,100)
def test_empty_choices(client,messages,response):
    response.choices=[]
    with pytest.raises(InvalidLLMResponseError):
        client.generate(messages,100)
@pytest.mark.parametrize(
    "content",
    [None,""," ","\n",123]
)
def test_empty_content(
    client,messages,response,content
):
    response.choices[0].message.content=content
    with pytest.raises(InvalidLLMResponseError):
        client.generate(messages,100)
def test_truncated_completion(client,messages,response):
    response.choices[0].finish_reason="length"
    with pytest.raises(IncompleteGenerationError):
        client.generate(messages,100)
@pytest.mark.parametrize(
    "reason",
    [None,"tool_calls","content_filter"]
)
def test_unexpected_finish_reason(
    client,messages,response,reason
):
    response.choices[0].finish_reason=reason
    with pytest.raises(InvalidLLMResponseError):
        client.generate(messages,100)
@pytest.mark.parametrize(
    "messages",
    [
        None,
        [],
        {},
        ["invalid"],
        [{"role":"user"}],
        [{"role":"invalid","content":"hello"}],
        [{"role":"user","content":""}],
        [{"role":"user","content":123}]
    ]
)
def test_invalid_messages(client,sdk,messages):
    with pytest.raises(ValueError):
        client.generate(messages,100)
    sdk.chat.completions.create.assert_not_called()
@pytest.mark.parametrize(
    "limit",
    [0,-1,True,1.5,"100"]
)
def test_invalid_completion_limit(
    client,messages,limit
):
    with pytest.raises(ValueError):
        client.generate(messages,limit)
@pytest.mark.parametrize(
    "temperature",
    [-1,3,True,"0.1",float("nan")]
)
def test_invalid_temperature(sdk,temperature):
    with pytest.raises(ValueError):
        GroqLLMClient(
            client=sdk,
            temperature=temperature
        )
@pytest.mark.parametrize(
    "model",
    [""," ",123]
)
def test_invalid_model(sdk,model):
    with pytest.raises(ValueError):
        GroqLLMClient(
            client=sdk,
            model_name=model
        )
def test_invalid_timeout(sdk,mock_settings):
    mock_settings.GROQ_TIMEOUT=0
    with pytest.raises(ValueError):
        GroqLLMClient(client=sdk)
def test_invalid_retries(sdk,mock_settings):
    mock_settings.GROQ_MAX_RETRIES=-1
    with pytest.raises(ValueError):
        GroqLLMClient(client=sdk)
def test_api_error(client,sdk,messages):
    sdk.chat.completions.create.side_effect=(
        APIConnectionError(
            request=httpx.Request(
                "POST",
                "https://example.invalid"
            )
        )
    )
    with pytest.raises(LLMRequestError):
        client.generate(messages,100)
def test_close(client,sdk):
    client.close()
    sdk.close.assert_called_once()
