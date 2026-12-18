from types import SimpleNamespace
from unittest.mock import Mock,patch
import pytest
from app.services.rag_service import RAGService
from app.generation.generation_models import (
    AnswerResult,
    GenerationDiagnostics,
    TokenUsage,
    RAGResponse
)
@pytest.fixture
def context_pipeline():
    pipeline=Mock()
    pipeline.run.return_value=SimpleNamespace(
        query="Explain exceptions",
        prompt_result=Mock(),
        diagnostics=SimpleNamespace(
            retrieved_document_count=10,
            selected_document_count=5
        )
    )
    return pipeline
@pytest.fixture
def answer_generator():
    generator=Mock()
    generator.generate.return_value=AnswerResult(
        answer="Python uses try and except [S1].",
        status="answered",
        citations=(),
        diagnostics=GenerationDiagnostics(
            model="test-model",
            api_called=True,
            finish_reason="stop",
            estimated_input_tokens=100,
            reserved_output_tokens=1024,
            usage=TokenUsage(100,20,120),
            llm_latency_ms=0.0,
            citation_validation_latency_ms=0.0,
            total_latency_ms=0.0
        )
    )
    return generator
@pytest.fixture
def service(context_pipeline,answer_generator):
    return RAGService(
        context_pipeline=context_pipeline,
        answer_generator=answer_generator
    )
def test_valid_response(service):
    result=service.ask("Explain exceptions")
    assert isinstance(result,RAGResponse)
    assert result.status=="answered"
    assert result.answer=="Python uses try and except [S1]."
    assert result.total_latency_ms>=0
def test_default_generator(context_pipeline):
    with patch(
        "app.services.rag_service.AnswerGenerator"
    ) as factory:
        service=RAGService(context_pipeline)
    assert service.answer_generator is factory.return_value
def test_invalid_pipeline():
    with pytest.raises(TypeError):
        RAGService(None)
def test_pipeline_arguments(service,context_pipeline):
    service.ask(
        query="Explain exceptions",
        top_k=5,
        source="https://example.com",
        max_context_tokens=500,
        reserved_output_tokens=256,
        safety_margin_tokens=128
    )
    context_pipeline.run.assert_called_once_with(
        query="Explain exceptions",
        top_k=5,
        source="https://example.com",
        max_context_tokens=500,
        reserved_output_tokens=256,
        safety_margin_tokens=128
    )
def test_prompt_forwarding(
    service,context_pipeline,answer_generator
):
    service.ask("Explain exceptions")
    answer_generator.generate.assert_called_once_with(
        context_pipeline.run.return_value.prompt_result
    )
def test_retrieval_failure(
    service,context_pipeline,answer_generator
):
    context_pipeline.run.side_effect=RuntimeError(
        "Retrieval failed"
    )
    with pytest.raises(RuntimeError):
        service.ask("Explain exceptions")
    answer_generator.generate.assert_not_called()
def test_generation_failure(service,answer_generator):
    answer_generator.generate.side_effect=RuntimeError(
        "Generation failed"
    )
    with pytest.raises(RuntimeError):
        service.ask("Explain exceptions")
def test_response_diagnostics(service):
    result=service.ask("Explain exceptions")
    assert result.context_diagnostics.retrieved_document_count==10
    assert result.context_diagnostics.selected_document_count==5
    assert result.answer_result.diagnostics.usage.total_tokens==120
def test_response_citations(service):
    result=service.ask("Explain exceptions")
    assert result.citations==result.answer_result.citations
