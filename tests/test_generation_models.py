from dataclasses import FrozenInstanceError
import pytest
from app.generation.generation_models import (
    TokenUsage,
    CitationValidationResult,
    GenerationDiagnostics,
    AnswerResult
)
def test_available_usage():
    usage=TokenUsage(100,20,120)
    assert usage.is_available is True
def test_unavailable_usage():
    usage=TokenUsage(None,None,None)
    assert usage.is_available is False
def test_partial_usage():
    usage=TokenUsage(100,None,None)
    assert usage.is_available is False
def test_zero_usage():
    usage=TokenUsage(0,0,0)
    assert usage.is_available is True
def test_usage_is_immutable():
    usage=TokenUsage(100,20,120)
    with pytest.raises(FrozenInstanceError):
        usage.prompt_tokens=200
def test_valid_citations():
    result=CitationValidationResult(
        cited_ids=("S1",),
        valid_ids=("S1",),
        invalid_ids=(),
        citations=()
    )
    assert result.has_citations is True
    assert result.is_valid is True
def test_invalid_citations():
    result=CitationValidationResult(
        cited_ids=("S9",),
        valid_ids=(),
        invalid_ids=("S9",),
        citations=()
    )
    assert result.is_valid is False
def test_empty_citations():
    result=CitationValidationResult(
        cited_ids=(),
        valid_ids=(),
        invalid_ids=(),
        citations=()
    )
    assert result.has_citations is False
    assert result.is_valid is True
def create_diagnostics(usage):
    return GenerationDiagnostics(
        model="test-model",
        api_called=True,
        finish_reason="stop",
        estimated_input_tokens=100,
        reserved_output_tokens=50,
        usage=usage,
        llm_latency_ms=20.0,
        citation_validation_latency_ms=1.0,
        total_latency_ms=22.0
    )
def test_prompt_token_difference():
    diagnostics=create_diagnostics(
        TokenUsage(110,20,130)
    )
    assert diagnostics.prompt_token_difference==10
def test_negative_token_difference():
    diagnostics=create_diagnostics(
        TokenUsage(90,20,110)
    )
    assert diagnostics.prompt_token_difference==-10
def test_unavailable_token_difference():
    diagnostics=create_diagnostics(
        TokenUsage(None,None,None)
    )
    assert diagnostics.prompt_token_difference is None
@pytest.mark.parametrize(
    "status,expected",
    [
        ("answered",True),
        ("insufficient_evidence",False)
    ]
)
def test_answer_status(status,expected):
    result=AnswerResult(
        answer="Test answer",
        status=status,
        citations=(),
        diagnostics=create_diagnostics(
            TokenUsage(100,20,120)
        )
    )
    assert result.is_answered is expected
def test_prompt_token_difference_without_api_call():
    diagnostics=GenerationDiagnostics(
        model=None,
        api_called=False,
        finish_reason=None,
        estimated_input_tokens=357,
        reserved_output_tokens=1024,
        usage=TokenUsage(0,0,0),
        llm_latency_ms=0.0,
        citation_validation_latency_ms=0.0,
        total_latency_ms=1.0
    )
    assert diagnostics.prompt_token_difference is None

def test_combine_token_usage():
    first=TokenUsage(100,20,120)
    second=TokenUsage(200,30,230)
    result=first.combine(second)
    assert result.prompt_tokens==300
    assert result.completion_tokens==50
    assert result.total_tokens==350
def test_combine_with_zero_usage():
    first=TokenUsage(0,0,0)
    second=TokenUsage(100,20,120)
    assert first.combine(second)==second
def test_combine_missing_usage():
    first=TokenUsage(100,20,120)
    second=TokenUsage(None,None,None)
    result=first.combine(second)
    assert result.prompt_tokens is None
    assert result.completion_tokens is None
    assert result.total_tokens is None
def test_combine_partial_usage():
    first=TokenUsage(100,None,None)
    second=TokenUsage(200,30,230)
    result=first.combine(second)
    assert result.prompt_tokens==300
    assert result.completion_tokens is None
    assert result.total_tokens is None
def test_combine_does_not_mutate_original():
    first=TokenUsage(100,20,120)
    second=TokenUsage(200,30,230)
    first.combine(second)
    assert first==TokenUsage(100,20,120)
    assert second==TokenUsage(200,30,230)

