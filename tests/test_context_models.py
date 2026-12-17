from dataclasses import FrozenInstanceError
import pytest
from app.context.context_models import (
    ContextDocument,
    FilteredDocument,
    ContextDiagnostics,
    ContextResult,
    PromptResult
)
@pytest.fixture
def context_document():
    return ContextDocument(
        citation_id="S1",
        chunk_id="chunk-001",
        content="Python uses try and except to handle exceptions.",
        source="https://docs.python.org/3.11/tutorial/errors.html",
        title="Errors and Exceptions",
        framework="python",
        topic="exceptions",
        retrieval_score=0.032,
        retrieval_rank=1,
        token_count=12
    )
@pytest.fixture
def diagnostics():
    return ContextDiagnostics(
        input_document_count=3,
        selected_document_count=1,
        filtered_document_count=2,
        invalid_document_count=0,
        exact_duplicate_count=1,
        near_duplicate_count=0,
        short_document_count=0,
        budget_excluded_count=1,
        document_limit_excluded_count=0,
        context_token_count=100,
        max_context_tokens=2000,
        token_count_is_estimated=True,
        filtering_latency_ms=1.2,
        context_building_latency_ms=2.5,
        total_latency_ms=3.7
    )
@pytest.fixture
def context_result(context_document,diagnostics):
    return ContextResult(
        query="How do Python exceptions work?",
        context_text="[S1]\nPython uses try and except.",
        documents=(context_document,),
        filtered_documents=(
            FilteredDocument(
                chunk_id="chunk-002",
                retrieval_rank=2,
                reason="exact_duplicate",
                duplicate_of="chunk-001"
            ),
            FilteredDocument(
                chunk_id="chunk-003",
                retrieval_rank=3,
                reason="token_budget_exceeded"
            )
        ),
        diagnostics=diagnostics
    )
def test_context_document_fields(context_document):
    assert context_document.citation_id=="S1"
    assert context_document.chunk_id=="chunk-001"
    assert context_document.retrieval_rank==1
    assert context_document.token_count==12
    assert context_document.framework=="python"
def test_context_document_is_immutable(context_document):
    with pytest.raises(FrozenInstanceError):
        context_document.citation_id="S2"
def test_filtered_document_duplicate_reference():
    document=FilteredDocument(
        chunk_id="chunk-002",
        retrieval_rank=2,
        reason="exact_duplicate",
        duplicate_of="chunk-001"
    )
    assert document.duplicate_of=="chunk-001"
    assert document.reason=="exact_duplicate"
def test_filtered_document_default_duplicate_reference():
    document=FilteredDocument(
        chunk_id="chunk-003",
        retrieval_rank=3,
        reason="token_budget_exceeded"
    )
    assert document.duplicate_of is None
def test_token_budget_remaining(diagnostics):
    assert diagnostics.token_budget_remaining==1900
def test_token_budget_utilization(diagnostics):
    assert diagnostics.token_budget_utilization==pytest.approx(0.05)
def test_context_result_has_context(context_result):
    assert context_result.has_context is True
def test_context_result_source_count(context_result):
    assert context_result.source_count==1
def test_context_result_citation_map(context_result):
    citation_map=context_result.get_citation_map()
    assert set(citation_map)=={"S1"}
    assert citation_map["S1"].chunk_id=="chunk-001"
def test_context_result_is_immutable(context_result):
    with pytest.raises(FrozenInstanceError):
        context_result.context_text="Modified context"
def test_empty_context_result(diagnostics):
    result=ContextResult(
        query="Unknown question",
        context_text="",
        documents=(),
        filtered_documents=(),
        diagnostics=diagnostics
    )
    assert result.has_context is False
    assert result.source_count==0
    assert result.get_citation_map()=={}
def test_whitespace_context_result(context_document,diagnostics):
    result=ContextResult(
        query="Python question",
        context_text="   ",
        documents=(context_document,),
        filtered_documents=(),
        diagnostics=diagnostics
    )
    assert result.has_context is False
def test_multiple_documents_same_source(context_document,diagnostics):
    second_document=ContextDocument(
        citation_id="S2",
        chunk_id="chunk-002",
        content="Multiple except clauses can be used.",
        source=context_document.source,
        title=context_document.title,
        framework="python",
        topic="exceptions",
        retrieval_score=0.025,
        retrieval_rank=2,
        token_count=10
    )
    result=ContextResult(
        query="Python exceptions",
        context_text="[S1]\nFirst document\n[S2]\nSecond document",
        documents=(context_document,second_document),
        filtered_documents=(),
        diagnostics=diagnostics
    )
    assert result.source_count==1
    assert len(result.get_citation_map())==2
def test_prompt_result_total_tokens(context_result):
    result=PromptResult(
        system_prompt="Answer using documentation.",
        user_prompt="Explain exceptions.",
        context_result=context_result,
        estimated_input_tokens=500,
        reserved_output_tokens=1024,
        token_safety_margin=256
    )
    assert result.estimated_total_tokens==1780
def test_prompt_result_messages(context_result):
    result=PromptResult(
        system_prompt="System instructions",
        user_prompt="User question",
        context_result=context_result,
        estimated_input_tokens=100,
        reserved_output_tokens=1024,
        token_safety_margin=256
    )
    assert result.to_messages()==[
        {
            "role":"system",
            "content":"System instructions"
        },
        {
            "role":"user",
            "content":"User question"
        }
    ]
def test_prompt_result_messages_are_independent(context_result):
    result=PromptResult(
        system_prompt="Original system prompt",
        user_prompt="Original user prompt",
        context_result=context_result,
        estimated_input_tokens=100,
        reserved_output_tokens=1024,
        token_safety_margin=256
    )
    messages=result.to_messages()
    messages[0]["content"]="Modified"
    assert result.system_prompt=="Original system prompt"
    assert result.to_messages()[0]["content"]=="Original system prompt"
