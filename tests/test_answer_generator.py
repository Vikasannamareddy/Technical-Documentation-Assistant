from types import SimpleNamespace
from unittest.mock import Mock,patch
import pytest
from app.context.context_models import (
    ContextDocument,
    ContextDiagnostics,
    ContextResult,
    PromptResult
)
from app.generation.answer_generator import AnswerGenerator
from app.generation.generation_models import (
    LLMResponse,
    TokenUsage
)
from app.generation.exceptions import (
    CitationValidationError,
    LLMRequestError
)
@pytest.fixture(autouse=True)
def mock_settings():
    with patch(
        "app.generation.answer_generator.get_settings",
        return_value=SimpleNamespace(
            GENERATION_REQUIRE_CITATIONS=True,
            GENERATION_MAX_REPAIR_ATTEMPTS=0
        )
    ):
        yield
def create_prompt(has_context=True):
    documents=(
        ContextDocument(
            citation_id="S1",
            chunk_id="chunk-1",
            content="Python uses try and except.",
            source="https://example.com/python",
            title="Python exceptions",
            framework="python",
            topic="exceptions",
            retrieval_score=0.9,
            retrieval_rank=1,
            token_count=20
        ),
    ) if has_context else ()
    diagnostics=ContextDiagnostics(
        input_document_count=len(documents),
        selected_document_count=len(documents),
        filtered_document_count=0,
        invalid_document_count=0,
        exact_duplicate_count=0,
        near_duplicate_count=0,
        short_document_count=0,
        budget_excluded_count=0,
        document_limit_excluded_count=0,
        context_token_count=20 if has_context else 0,
        max_context_tokens=2000,
        token_count_is_estimated=True,
        filtering_latency_ms=1.0,
        context_building_latency_ms=1.0,
        total_latency_ms=2.0
    )
    context=ContextResult(
        query="Explain exceptions",
        context_text="Python uses try and except." if has_context else "",
        documents=documents,
        filtered_documents=(),
        diagnostics=diagnostics
    )
    return PromptResult(
        system_prompt="Answer using documentation.",
        user_prompt="Explain exceptions",
        context_result=context,
        estimated_input_tokens=100,
        reserved_output_tokens=1024,
        token_safety_margin=256
    )
@pytest.fixture
def prompt():
    return create_prompt()
@pytest.fixture
def llm_client():
    client=Mock()
    client.generate.return_value=LLMResponse(
        content="Python uses try and except [S1].",
        model="test-model",
        finish_reason="stop",
        usage=TokenUsage(105,20,125),
        latency_ms=0.0
    )
    return client
@pytest.fixture
def generator(llm_client):
    return AnswerGenerator(
        llm_client=llm_client
    )
def test_valid_answer(generator,prompt):
    result=generator.generate(prompt)
    assert result.status=="answered"
    assert result.is_answered is True
    assert len(result.citations)==1
    assert result.citations[0].citation_id=="S1"
def test_request_arguments(generator,llm_client,prompt):
    generator.generate(prompt)
    llm_client.generate.assert_called_once_with(
        messages=prompt.to_messages(),
        max_completion_tokens=1024
    )
def test_empty_context(generator,llm_client):
    result=generator.generate(
        create_prompt(False)
    )
    assert result.status=="insufficient_evidence"
    assert result.citations==()
    assert result.diagnostics.api_called is False
    assert result.diagnostics.usage.total_tokens==0
    llm_client.generate.assert_not_called()
def set_response(llm_client,content):
    llm_client.generate.return_value=LLMResponse(
        content=content,
        model="test-model",
        finish_reason="stop",
        usage=TokenUsage(100,10,110),
        latency_ms=0.0
    )
def test_model_abstention(generator,llm_client,prompt):
    set_response(
        llm_client,
        "INSUFFICIENT_EVIDENCE"
    )
    result=generator.generate(prompt)
    assert result.status=="insufficient_evidence"
    assert result.diagnostics.api_called is True
    assert result.citations==()
    assert result.answer==generator.ABSTENTION_MESSAGE
def test_invalid_citation(generator,llm_client,prompt):
    set_response(
        llm_client,
        "Unsupported reference [S9]"
    )
    with pytest.raises(CitationValidationError):
        generator.generate(prompt)
def test_missing_citation(generator,llm_client,prompt):
    set_response(
        llm_client,
        "Python handles exceptions."
    )
    with pytest.raises(CitationValidationError):
        generator.generate(prompt)
def test_optional_citations(llm_client,prompt):
    set_response(
        llm_client,
        "Python handles exceptions."
    )
    generator=AnswerGenerator(
        llm_client=llm_client,
        require_citations=False
    )
    result=generator.generate(prompt)
    assert result.status=="answered"
    assert result.citations==()
def test_unknown_citations_still_rejected(
    llm_client,prompt
):
    set_response(llm_client,"Answer [S9]")
    generator=AnswerGenerator(
        llm_client=llm_client,
        require_citations=False
    )
    with pytest.raises(CitationValidationError):
        generator.generate(prompt)
def test_usage_diagnostics(generator,prompt):
    result=generator.generate(prompt)
    assert result.diagnostics.usage.total_tokens==125
    assert result.diagnostics.prompt_token_difference==5
    assert result.diagnostics.api_called is True
def test_latency_diagnostics(generator,prompt):
    result=generator.generate(prompt)
    assert result.diagnostics.llm_latency_ms>=0
    assert result.diagnostics.citation_validation_latency_ms>=0
    assert result.diagnostics.total_latency_ms>=0
def test_invalid_prompt(generator):
    with pytest.raises(TypeError):
        generator.generate(None)
def test_invalid_configuration(llm_client):
    with pytest.raises(ValueError):
        AnswerGenerator(
            llm_client=llm_client,
            require_citations="True"
        )
def test_api_failure_propagates(
    generator,llm_client,prompt
):
    llm_client.generate.side_effect=LLMRequestError(
        "Request failed"
    )
    with pytest.raises(LLMRequestError):
        generator.generate(prompt)
def test_default_client():
    with patch(
        "app.generation.answer_generator.GroqLLMClient"
    ) as factory:
        generator=AnswerGenerator()
    assert generator.llm_client is factory.return_value
