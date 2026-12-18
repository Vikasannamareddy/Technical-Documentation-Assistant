from types import SimpleNamespace
from unittest.mock import Mock,patch
import pytest
from app.context.prompt_builder import PromptBuilder
from app.context.token_counter import TokenBudgetExceededError
from app.generation.answer_generator import AnswerGenerator
from app.generation.generation_models import (
    LLMResponse,
    TokenUsage
)
from app.generation.exceptions import (
    CitationValidationError,
    LLMRequestError,
    IncompleteGenerationError
)
@pytest.fixture(autouse=True)
def mock_settings():
    with patch(
        "app.generation.answer_generator.get_settings",
        return_value=SimpleNamespace(
            GENERATION_REQUIRE_CITATIONS=True,
            GENERATION_MAX_REPAIR_ATTEMPTS=1
        )
    ):
        yield
@pytest.fixture
def prompt():
    document=SimpleNamespace(
        chunk_id="chunk-1",
        page_content=(
            "Python uses try and except clauses "
            "to handle exceptions during execution."
        ),
        score=0.9,
        metadata={
            "source":"https://example.com/python",
            "title":"Python exceptions",
            "framework":"python",
            "topic":"exceptions"
        }
    )
    return PromptBuilder().build_prompt(
        query="Explain Python exceptions",
        documents=[document]
    )
@pytest.fixture
def token_counter(prompt):
    counter=Mock()
    counter.count_messages.return_value=(
        prompt.estimated_input_tokens+100
    )
    return counter
@pytest.fixture
def llm_client():
    return Mock()
@pytest.fixture
def generator(llm_client,token_counter):
    return AnswerGenerator(
        llm_client=llm_client,
        token_counter=token_counter
    )
def create_response(
    content,
    prompt_tokens=100,
    completion_tokens=20,
    total_tokens=120,
    latency_ms=100.0
):
    return LLMResponse(
        content=content,
        model="test-model",
        finish_reason="stop",
        usage=TokenUsage(
            prompt_tokens,
            completion_tokens,
            total_tokens
        ),
        latency_ms=latency_ms,
        request_id="test-request"
    )
def test_first_attempt_success(
    generator,llm_client,prompt
):
    llm_client.generate.return_value=create_response(
        "Python uses try and except [S1]."
    )
    result=generator.generate(prompt)
    assert result.status=="answered"
    assert result.diagnostics.generation_attempts==1
    assert result.diagnostics.repair_attempts==0
    assert result.diagnostics.repair_succeeded is False
    assert llm_client.generate.call_count==1
def test_missing_citation_repair(
    generator,llm_client,prompt
):
    llm_client.generate.side_effect=[
        create_response(
            "Python uses try and except."
        ),
        create_response(
            "Python uses try and except [S1]."
        )
    ]
    result=generator.generate(prompt)
    assert result.status=="answered"
    assert result.diagnostics.generation_attempts==2
    assert result.diagnostics.repair_attempts==1
    assert result.diagnostics.repair_succeeded is True
    assert llm_client.generate.call_count==2
def test_unknown_citation_repair(
    generator,llm_client,prompt
):
    llm_client.generate.side_effect=[
        create_response("Answer [S9]"),
        create_response("Corrected answer [S1]")
    ]
    result=generator.generate(prompt)
    assert result.answer=="Corrected answer [S1]"
    assert result.citations[0].citation_id=="S1"
    assert result.diagnostics.repair_succeeded is True
def test_repair_exhaustion(
    generator,llm_client,prompt
):
    llm_client.generate.side_effect=[
        create_response("Missing citations"),
        create_response("Still missing citations")
    ]
    with pytest.raises(CitationValidationError):
        generator.generate(prompt)
    assert llm_client.generate.call_count==2
def test_unknown_citation_after_repair(
    generator,llm_client,prompt
):
    llm_client.generate.side_effect=[
        create_response("Answer [S9]"),
        create_response("Answer [S10]")
    ]
    with pytest.raises(CitationValidationError):
        generator.generate(prompt)
    assert llm_client.generate.call_count==2
def test_repair_disabled(
    llm_client,token_counter,prompt
):
    generator=AnswerGenerator(
        llm_client=llm_client,
        token_counter=token_counter,
        max_repair_attempts=0
    )
    llm_client.generate.return_value=create_response(
        "Answer without citations"
    )
    with pytest.raises(CitationValidationError):
        generator.generate(prompt)
    assert llm_client.generate.call_count==1
def test_repair_prompt(
    generator,llm_client,prompt
):
    llm_client.generate.side_effect=[
        create_response("Missing citations"),
        create_response("Answer [S1]")
    ]
    original_messages=prompt.to_messages()
    generator.generate(prompt)
    first_call=llm_client.generate.call_args_list[0]
    second_call=llm_client.generate.call_args_list[1]
    first_messages=first_call.kwargs["messages"]
    second_messages=second_call.kwargs["messages"]
    assert first_messages==original_messages
    assert "MANDATORY CITATION REQUIREMENTS" in second_messages[0]["content"]
    assert first_messages[1]==second_messages[1]
    assert prompt.to_messages()==original_messages
    assert "Missing citations" not in second_messages[0]["content"]
def test_cumulative_usage(
    generator,llm_client,prompt
):
    llm_client.generate.side_effect=[
        create_response(
            "Missing citations",
            100,20,120
        ),
        create_response(
            "Answer [S1]",
            200,30,230
        )
    ]
    result=generator.generate(prompt)
    usage=result.diagnostics.usage
    assert usage.prompt_tokens==300
    assert usage.completion_tokens==50
    assert usage.total_tokens==350
def test_missing_usage_during_repair(
    generator,llm_client,prompt
):
    llm_client.generate.side_effect=[
        create_response(
            "Missing citations",
            None,None,None
        ),
        create_response("Answer [S1]")
    ]
    result=generator.generate(prompt)
    assert result.diagnostics.usage.is_available is False
    assert result.diagnostics.usage.total_tokens is None
def test_cumulative_latency(
    generator,llm_client,prompt
):
    llm_client.generate.side_effect=[
        create_response(
            "Missing citations",
            latency_ms=100.0
        ),
        create_response(
            "Answer [S1]",
            latency_ms=200.0
        )
    ]
    result=generator.generate(prompt)
    assert result.diagnostics.llm_latency_ms==300.0
    assert result.diagnostics.citation_validation_latency_ms>=0
def test_attempt_details(
    generator,llm_client,prompt
):
    llm_client.generate.side_effect=[
        create_response("Missing citations"),
        create_response("Answer [S1]")
    ]
    result=generator.generate(prompt)
    attempts=result.diagnostics.attempt_details
    assert len(attempts)==2
    assert attempts[0].attempt_number==1
    assert attempts[0].status=="citation_failed"
    assert attempts[0].failure_reason is not None
    assert attempts[1].attempt_number==2
    assert attempts[1].status=="answered"
    assert attempts[1].failure_reason is None
def test_cumulative_estimated_tokens(
    generator,llm_client,prompt
):
    llm_client.generate.side_effect=[
        create_response("Missing citations"),
        create_response("Answer [S1]")
    ]
    result=generator.generate(prompt)
    expected=2*prompt.estimated_input_tokens+100
    assert result.diagnostics.estimated_input_tokens==expected
    assert result.diagnostics.prompt_token_difference==200-expected
def test_repair_budget_validation(
    generator,llm_client,token_counter,prompt
):
    llm_client.generate.side_effect=[
        create_response("Missing citations"),
        create_response("Answer [S1]")
    ]
    generator.generate(prompt)
    token_counter.validate_request_budget.assert_called_once()
    arguments=token_counter.validate_request_budget.call_args.kwargs
    assert arguments["reserved_output_tokens"]==prompt.reserved_output_tokens
    assert arguments["safety_margin_tokens"]==prompt.token_safety_margin
def test_repair_budget_exceeded(
    generator,llm_client,token_counter,prompt
):
    llm_client.generate.return_value=create_response(
        "Missing citations"
    )
    token_counter.validate_request_budget.side_effect=(
        TokenBudgetExceededError(
            "Repair prompt exceeds budget"
        )
    )
    with pytest.raises(TokenBudgetExceededError):
        generator.generate(prompt)
    assert llm_client.generate.call_count==1
def test_first_attempt_abstention(
    generator,llm_client,prompt
):
    llm_client.generate.return_value=create_response(
        "INSUFFICIENT_EVIDENCE"
    )
    result=generator.generate(prompt)
    assert result.status=="insufficient_evidence"
    assert result.diagnostics.generation_attempts==1
    assert result.diagnostics.repair_attempts==0
    assert llm_client.generate.call_count==1
def test_repair_abstention(
    generator,llm_client,prompt
):
    llm_client.generate.side_effect=[
        create_response("Missing citations"),
        create_response("INSUFFICIENT_EVIDENCE")
    ]
    result=generator.generate(prompt)
    assert result.status=="insufficient_evidence"
    assert result.citations==()
    assert result.diagnostics.repair_succeeded is True
    assert result.diagnostics.generation_attempts==2
def test_empty_context_no_repair(
    generator,llm_client
):
    prompt=PromptBuilder().build_prompt(
        query="Explain exceptions",
        documents=[]
    )
    result=generator.generate(prompt)
    assert result.status=="insufficient_evidence"
    assert result.diagnostics.generation_attempts==0
    assert result.diagnostics.repair_attempts==0
    assert result.diagnostics.usage.total_tokens==0
    assert result.diagnostics.prompt_token_difference is None
    llm_client.generate.assert_not_called()
@pytest.mark.parametrize(
    "error",
    [
        LLMRequestError("API failure"),
        IncompleteGenerationError("Truncated response")
    ]
)
def test_non_citation_errors_not_repaired(
    generator,llm_client,prompt,error
):
    llm_client.generate.side_effect=error
    with pytest.raises(type(error)):
        generator.generate(prompt)
    assert llm_client.generate.call_count==1
@pytest.mark.parametrize(
    "attempts",
    [-1,2,10,True,False,1.5,"1"]
)
def test_invalid_repair_configuration(
    llm_client,attempts
):
    with pytest.raises(ValueError):
        AnswerGenerator(
            llm_client=llm_client,
            max_repair_attempts=attempts
        )
def test_optional_citations_no_repair(
    llm_client,token_counter,prompt
):
    generator=AnswerGenerator(
        llm_client=llm_client,
        token_counter=token_counter,
        require_citations=False
    )
    llm_client.generate.return_value=create_response(
        "Answer without citations"
    )
    result=generator.generate(prompt)
    assert result.status=="answered"
    assert result.diagnostics.repair_attempts==0
    assert llm_client.generate.call_count==1
