from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest.mock import Mock,patch
import pytest
from app.context.token_counter import (
    TokenCounter,
    TokenBudget,
    TokenCountingError,
    TokenizerInitializationError,
    TokenBudgetExceededError
)
class FakeEncoder:
    def encode_ordinary(self,text:str)->list[int]:
        return list(range(len(text)))
@pytest.fixture(autouse=True)
def mock_settings():
    settings=SimpleNamespace(
        LLM_TOKEN_ENCODING="o200k_harmony",
        LLM_CONTEXT_WINDOW=8192,
        CONTEXT_MAX_TOKENS=2000,
        LLM_MAX_OUTPUT_TOKENS=1024,
        LLM_TOKEN_SAFETY_MARGIN=256,
        LLM_MESSAGE_OVERHEAD_TOKENS=8,
        LLM_REPLY_OVERHEAD_TOKENS=8
    )
    with patch(
        "app.context.token_counter.get_settings",
        return_value=settings
    ):
        yield settings
@pytest.fixture
def counter():
    return TokenCounter(
        encoder=FakeEncoder()
    )
def test_default_configuration(counter):
    assert counter.encoding_name=="o200k_harmony"
    assert counter.context_window==8192
    assert counter.max_context_tokens==2000
    assert counter.reserved_output_tokens==1024
    assert counter.safety_margin_tokens==256
    assert counter.message_overhead_tokens==8
    assert counter.reply_overhead_tokens==8
def test_configuration_from_settings(mock_settings):
    mock_settings.LLM_CONTEXT_WINDOW=4096
    mock_settings.CONTEXT_MAX_TOKENS=1000
    counter=TokenCounter(
        encoder=FakeEncoder()
    )
    assert counter.context_window==4096
    assert counter.max_context_tokens==1000
def test_configuration_overrides():
    counter=TokenCounter(
        encoder=FakeEncoder(),
        encoding_name="custom",
        context_window=4096,
        max_context_tokens=1000,
        reserved_output_tokens=512,
        safety_margin_tokens=128,
        message_overhead_tokens=4,
        reply_overhead_tokens=2
    )
    assert counter.encoding_name=="custom"
    assert counter.context_window==4096
    assert counter.max_context_tokens==1000
    assert counter.reserved_output_tokens==512
    assert counter.safety_margin_tokens==128
    assert counter.message_overhead_tokens==4
    assert counter.reply_overhead_tokens==2
def test_tokenizer_initialization():
    encoder=FakeEncoder()
    with patch(
        "app.context.token_counter.tiktoken.get_encoding",
        return_value=encoder
    ) as mock_get_encoding:
        counter=TokenCounter()
        assert counter.encoder is encoder
        mock_get_encoding.assert_called_once_with(
            "o200k_harmony"
        )
def test_tokenizer_initialization_failure():
    with patch(
        "app.context.token_counter.tiktoken.get_encoding",
        side_effect=RuntimeError("Initialization failed")
    ):
        with pytest.raises(
            TokenizerInitializationError
        ) as error:
            TokenCounter()
    assert isinstance(
        error.value.__cause__,
        RuntimeError
    )
def test_invalid_encoder():
    with pytest.raises(ValueError):
        TokenCounter(encoder=object())
def test_count_tokens(counter):
    assert counter.count_tokens("Python")==6
def test_count_empty_text(counter):
    assert counter.count_tokens("")==0
def test_count_whitespace(counter):
    assert counter.count_tokens("    ")==4
def test_count_newlines(counter):
    assert counter.count_tokens("a\nb")==3
def test_count_unicode_text(counter):
    assert counter.count_tokens("你好")==2
def test_count_code(counter):
    text="def greet():\n    return 'hello'"
    assert counter.count_tokens(text)==len(text)
def test_original_text_passed_to_encoder():
    encoder=Mock()
    encoder.encode_ordinary.return_value=[1,2,3]
    counter=TokenCounter(encoder=encoder)
    text="  Python\n"
    assert counter.count_tokens(text)==3
    encoder.encode_ordinary.assert_called_once_with(
        text
    )
def test_empty_text_skips_encoder():
    encoder=Mock()
    counter=TokenCounter(encoder=encoder)
    assert counter.count_tokens("")==0
    encoder.encode_ordinary.assert_not_called()
@pytest.mark.parametrize(
    "text",
    [None,123,True,[],{},b"Python"]
)
def test_invalid_text(counter,text):
    with pytest.raises(TypeError):
        counter.count_tokens(text)
def test_encoder_failure():
    encoder=Mock()
    encoder.encode_ordinary.side_effect=RuntimeError(
        "Encoding failed"
    )
    counter=TokenCounter(encoder=encoder)
    with pytest.raises(TokenCountingError) as error:
        counter.count_tokens("Python")
    assert isinstance(
        error.value.__cause__,
        RuntimeError
    )
@pytest.mark.parametrize(
    "token_ids",
    [
        None,
        "invalid",
        (1,2),
        [1,"2"],
        [True],
        [-1],
        [1.5]
    ]
)
def test_invalid_encoder_output(token_ids):
    encoder=Mock()
    encoder.encode_ordinary.return_value=token_ids
    counter=TokenCounter(encoder=encoder)
    with pytest.raises(TokenCountingError):
        counter.count_tokens("Python")
def test_count_multiple_texts(counter):
    assert counter.count_texts(
        ["Python","FastAPI",""]
    )==[6,7,0]
def test_count_empty_text_list(counter):
    assert counter.count_texts([])==[]
def test_count_texts_invalid_item(counter):
    with pytest.raises(TypeError):
        counter.count_texts(["Python",None])
@pytest.mark.parametrize(
    "texts",
    [None,"Python",(),{},123]
)
def test_invalid_text_container(counter,texts):
    with pytest.raises(TypeError):
        counter.count_texts(texts)
def test_count_single_message(counter):
    messages=[
        {
            "role":"user",
            "content":"Python"
        }
    ]
    assert counter.count_messages(messages)==26
def test_count_multiple_messages(counter):
    messages=[
        {
            "role":"system",
            "content":"Rules"
        },
        {
            "role":"user",
            "content":"Python"
        }
    ]
    assert counter.count_messages(messages)==45
def test_count_empty_messages(counter):
    assert counter.count_messages([])==0
def test_count_empty_message_content(counter):
    messages=[
        {
            "role":"user",
            "content":""
        }
    ]
    assert counter.count_messages(messages)==20
def test_count_messages_custom_overhead():
    counter=TokenCounter(
        encoder=FakeEncoder(),
        message_overhead_tokens=2,
        reply_overhead_tokens=3
    )
    messages=[
        {
            "role":"user",
            "content":"Hello"
        }
    ]
    assert counter.count_messages(messages)==14
@pytest.mark.parametrize(
    "role",
    ["system","developer","user","assistant"]
)
def test_supported_roles(counter,role):
    messages=[
        {
            "role":role,
            "content":"Hello"
        }
    ]
    expected=8+8+len(role)+5
    assert counter.count_messages(messages)==expected
@pytest.mark.parametrize(
    "role",
    ["unknown","tool","",None,123,[]]
)
def test_invalid_message_role(counter,role):
    messages=[
        {
            "role":role,
            "content":"Hello"
        }
    ]
    with pytest.raises(ValueError):
        counter.count_messages(messages)
@pytest.mark.parametrize(
    "message",
    [
        {},
        {"role":"user"},
        {"content":"Hello"},
        {
            "role":"user",
            "content":"Hello",
            "extra":"value"
        }
    ]
)
def test_invalid_message_fields(counter,message):
    with pytest.raises(ValueError):
        counter.count_messages([message])
@pytest.mark.parametrize(
    "content",
    [None,123,[],{},True]
)
def test_invalid_message_content(counter,content):
    messages=[
        {
            "role":"user",
            "content":content
        }
    ]
    with pytest.raises(TypeError):
        counter.count_messages(messages)
@pytest.mark.parametrize(
    "message",
    [None,"Hello",123,[]]
)
def test_invalid_message_item(counter,message):
    with pytest.raises(TypeError):
        counter.count_messages([message])
@pytest.mark.parametrize(
    "messages",
    [None,{},(),"Hello",123]
)
def test_invalid_message_container(counter,messages):
    with pytest.raises(TypeError):
        counter.count_messages(messages)
def test_message_count_is_estimated(counter):
    assert counter.message_count_is_estimated is True
def test_default_token_budget(counter):
    budget=counter.calculate_budget(
        fixed_input_tokens=500
    )
    assert isinstance(budget,TokenBudget)
    assert budget.context_window==8192
    assert budget.fixed_input_tokens==500
    assert budget.reserved_output_tokens==1024
    assert budget.safety_margin_tokens==256
    assert budget.available_context_tokens==6412
    assert budget.effective_context_tokens==2000
    assert budget.reserved_tokens==1780
    assert budget.unused_window_tokens==4412
    assert budget.has_context_budget is True
    assert budget.is_overcommitted is False
def test_budget_limited_by_context_window(counter):
    budget=counter.calculate_budget(
        fixed_input_tokens=6000
    )
    assert budget.available_context_tokens==912
    assert budget.effective_context_tokens==912
    assert budget.unused_window_tokens==0
def test_budget_exactly_exhausted(counter):
    budget=counter.calculate_budget(
        fixed_input_tokens=6912
    )
    assert budget.available_context_tokens==0
    assert budget.effective_context_tokens==0
    assert budget.has_context_budget is False
    assert budget.is_overcommitted is False
def test_overcommitted_budget(counter):
    budget=counter.calculate_budget(
        fixed_input_tokens=8000
    )
    assert budget.available_context_tokens==0
    assert budget.effective_context_tokens==0
    assert budget.has_context_budget is False
    assert budget.is_overcommitted is True
    assert budget.unused_window_tokens==0
def test_budget_custom_context_limit(counter):
    budget=counter.calculate_budget(
        fixed_input_tokens=500,
        max_context_tokens=1000
    )
    assert budget.effective_context_tokens==1000
def test_budget_zero_context_limit(counter):
    budget=counter.calculate_budget(
        fixed_input_tokens=500,
        max_context_tokens=0
    )
    assert budget.effective_context_tokens==0
    assert budget.has_context_budget is False
def test_budget_custom_output_reservation(counter):
    budget=counter.calculate_budget(
        fixed_input_tokens=500,
        reserved_output_tokens=2048
    )
    assert budget.reserved_output_tokens==2048
    assert budget.available_context_tokens==5388
def test_budget_custom_safety_margin(counter):
    budget=counter.calculate_budget(
        fixed_input_tokens=500,
        safety_margin_tokens=512
    )
    assert budget.safety_margin_tokens==512
    assert budget.available_context_tokens==6156
def test_budget_zero_safety_margin(counter):
    budget=counter.calculate_budget(
        fixed_input_tokens=500,
        safety_margin_tokens=0
    )
    assert budget.available_context_tokens==6668
def test_budget_is_immutable(counter):
    budget=counter.calculate_budget(
        fixed_input_tokens=500
    )
    with pytest.raises(FrozenInstanceError):
        budget.effective_context_tokens=100
def test_budget_calls_are_independent(counter):
    first=counter.calculate_budget(
        fixed_input_tokens=500,
        max_context_tokens=100
    )
    second=counter.calculate_budget(
        fixed_input_tokens=500
    )
    assert first.effective_context_tokens==100
    assert second.effective_context_tokens==2000
    assert counter.max_context_tokens==2000
@pytest.mark.parametrize(
    "fixed_input_tokens",
    [-1,True,1.5,"100",None]
)
def test_invalid_fixed_input_tokens(
    counter,
    fixed_input_tokens
):
    with pytest.raises(ValueError):
        counter.calculate_budget(
            fixed_input_tokens=fixed_input_tokens
        )
@pytest.mark.parametrize(
    "overrides",
    [
        {"max_context_tokens":-1},
        {"max_context_tokens":True},
        {"max_context_tokens":1.5},
        {"reserved_output_tokens":0},
        {"reserved_output_tokens":-1},
        {"reserved_output_tokens":True},
        {"safety_margin_tokens":-1},
        {"safety_margin_tokens":False},
        {"safety_margin_tokens":"100"}
    ]
)
def test_invalid_budget_overrides(counter,overrides):
    with pytest.raises(ValueError):
        counter.calculate_budget(
            fixed_input_tokens=100,
            **overrides
        )
@pytest.mark.parametrize(
    "text,available,expected",
    [
        ("Python",10,True),
        ("Python",6,True),
        ("Python",5,False),
        ("Python",0,False),
        ("",0,True),
        ("",10,True),
        ("   ",2,False)
    ]
)
def test_fits_budget(counter,text,available,expected):
    assert counter.fits_budget(
        text,
        available
    ) is expected
@pytest.mark.parametrize(
    "available",
    [-1,True,1.5,"100",None]
)
def test_invalid_available_budget(counter,available):
    with pytest.raises(ValueError):
        counter.fits_budget(
            "Python",
            available
        )
def test_validate_request_budget(counter):
    messages=[
        {
            "role":"user",
            "content":"Python"
        }
    ]
    total=counter.validate_request_budget(
        messages
    )
    assert total==1306
def test_validate_request_exact_window(counter):
    messages=[
        {
            "role":"user",
            "content":"a"*6892
        }
    ]
    total=counter.validate_request_budget(
        messages
    )
    assert total==8192
def test_validate_request_exceeds_window(counter):
    messages=[
        {
            "role":"user",
            "content":"a"*6893
        }
    ]
    with pytest.raises(
        TokenBudgetExceededError
    ) as error:
        counter.validate_request_budget(
            messages
        )
    assert "8193" in str(error.value)
    assert "8192" in str(error.value)
def test_validate_request_custom_reservations(counter):
    messages=[
        {
            "role":"user",
            "content":"Python"
        }
    ]
    total=counter.validate_request_budget(
        messages,
        reserved_output_tokens=512,
        safety_margin_tokens=128
    )
    assert total==666
def test_validate_empty_request(counter):
    with pytest.raises(ValueError):
        counter.validate_request_budget([])
@pytest.mark.parametrize(
    "overrides",
    [
        {"encoding_name":""},
        {"encoding_name":"   "},
        {"encoding_name":123},
        {"context_window":0},
        {"context_window":-1},
        {"context_window":True},
        {"context_window":8192.5},
        {"context_window":"8192"},
        {"max_context_tokens":-1},
        {"max_context_tokens":True},
        {"max_context_tokens":1.5},
        {"reserved_output_tokens":0},
        {"reserved_output_tokens":-1},
        {"reserved_output_tokens":True},
        {"safety_margin_tokens":-1},
        {"safety_margin_tokens":True},
        {"message_overhead_tokens":-1},
        {"message_overhead_tokens":True},
        {"message_overhead_tokens":1.5},
        {"reply_overhead_tokens":-1},
        {"reply_overhead_tokens":True},
        {"reply_overhead_tokens":"8"},
        {
            "context_window":1280,
            "reserved_output_tokens":1024,
            "safety_margin_tokens":256
        },
        {
            "context_window":1000,
            "reserved_output_tokens":1024
        }
    ]
)
def test_invalid_configuration(overrides):
    with pytest.raises(ValueError):
        TokenCounter(
            encoder=FakeEncoder(),
            **overrides
        )
