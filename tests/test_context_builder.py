import json
from copy import deepcopy
from dataclasses import dataclass,field
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from app.context.context_builder import ContextBuilder
from app.context.context_models import (
    ContextDocument,
    ContextResult
)
from app.context.document_filter import DocumentFilter
from app.context.token_counter import (
    TokenCounter,
    TokenBudgetExceededError
)
class FakeEncoder:
    def encode_ordinary(self,text:str)->list[int]:
        return list(range(len(text)))
@dataclass
class MockDocument:
    chunk_id:str
    page_content:str
    score:float=0.5
    metadata:dict=field(
        default_factory=lambda:{
            "source":"https://docs.python.org/errors.html",
            "title":"Errors and Exceptions",
            "framework":"python",
            "topic":"exceptions"
        }
    )
@pytest.fixture(autouse=True)
def mock_settings():
    settings=SimpleNamespace(
        CONTEXT_MAX_DOCUMENTS=5,
        CONTEXT_MAX_TOKENS=2000,
        CONTEXT_MAX_QUERY_CHARS=4000,
        CONTEXT_ENABLE_DEDUPLICATION=True,
        CONTEXT_ENABLE_NEAR_DUPLICATE_FILTER=True,
        CONTEXT_DUPLICATE_SIMILARITY_THRESHOLD=0.90,
        CONTEXT_MIN_DOCUMENT_CHARS=30,
        LLM_TOKEN_ENCODING="o200k_harmony",
        LLM_CONTEXT_WINDOW=8192,
        LLM_MAX_OUTPUT_TOKENS=1024,
        LLM_TOKEN_SAFETY_MARGIN=256,
        LLM_MESSAGE_OVERHEAD_TOKENS=8,
        LLM_REPLY_OVERHEAD_TOKENS=8
    )
    with (
        patch(
            "app.context.context_builder.get_settings",
            return_value=settings
        ),
        patch(
            "app.context.document_filter.get_settings",
            return_value=settings
        ),
        patch(
            "app.context.token_counter.get_settings",
            return_value=settings
        )
    ):
        yield settings
@pytest.fixture
def token_counter():
    return TokenCounter(
        encoder=FakeEncoder()
    )
@pytest.fixture
def document_filter():
    return DocumentFilter(
        enable_deduplication=True,
        enable_near_duplicate_filter=True,
        similarity_threshold=0.90,
        min_document_chars=30
    )
@pytest.fixture
def builder(document_filter,token_counter):
    return ContextBuilder(
        document_filter=document_filter,
        token_counter=token_counter
    )
@pytest.fixture
def documents():
    return [
        MockDocument(
            "chunk-1",
            "Python uses try and except clauses to handle runtime exceptions.",
            0.9
        ),
        MockDocument(
            "chunk-2",
            "The finally clause executes regardless of whether an exception occurs.",
            0.8
        ),
        MockDocument(
            "chunk-3",
            "Custom exceptions can be defined by inheriting from the Exception class.",
            0.7
        )
    ]
def build(builder,documents,**kwargs):
    return builder.build_context(
        query="Explain Python exceptions",
        documents=documents,
        fixed_input_tokens=100,
        **kwargs
    )
def test_default_configuration(builder):
    assert builder.max_documents==5
    assert builder.max_context_tokens==2000
    assert builder.max_query_chars==4000
def test_dependency_injection(
    builder,
    document_filter,
    token_counter
):
    assert builder.document_filter is document_filter
    assert builder.token_counter is token_counter
def test_default_dependency_initialization():
    with patch(
        "app.context.token_counter.tiktoken.get_encoding",
        return_value=FakeEncoder()
    ):
        builder=ContextBuilder()
    assert isinstance(
        builder.document_filter,
        DocumentFilter
    )
    assert isinstance(
        builder.token_counter,
        TokenCounter
    )
def test_configuration_overrides(
    document_filter,
    token_counter
):
    builder=ContextBuilder(
        document_filter=document_filter,
        token_counter=token_counter,
        max_documents=2,
        max_context_tokens=1000,
        max_query_chars=100
    )
    assert builder.max_documents==2
    assert builder.max_context_tokens==1000
    assert builder.max_query_chars==100
def test_configuration_from_settings(
    mock_settings,
    document_filter,
    token_counter
):
    mock_settings.CONTEXT_MAX_DOCUMENTS=3
    mock_settings.CONTEXT_MAX_TOKENS=1500
    mock_settings.CONTEXT_MAX_QUERY_CHARS=500
    builder=ContextBuilder(
        document_filter=document_filter,
        token_counter=token_counter
    )
    assert builder.max_documents==3
    assert builder.max_context_tokens==1500
    assert builder.max_query_chars==500
def test_build_valid_context(builder,documents):
    result=build(builder,documents)
    assert isinstance(result,ContextResult)
    assert result.has_context is True
    assert len(result.documents)==3
    assert result.diagnostics.input_document_count==3
    assert result.diagnostics.selected_document_count==3
    assert result.diagnostics.filtered_document_count==0
def test_empty_documents(builder):
    result=build(builder,[])
    assert result.context_text==""
    assert result.documents==()
    assert result.filtered_documents==()
    assert result.has_context is False
    assert result.source_count==0
    assert result.diagnostics.context_token_count==0
def test_query_is_trimmed(builder,documents):
    result=builder.build_context(
        query="  Explain exceptions  ",
        documents=documents,
        fixed_input_tokens=100
    )
    assert result.query=="Explain exceptions"
@pytest.mark.parametrize(
    "query",
    [""," ","\n\t"]
)
def test_empty_query(builder,documents,query):
    with pytest.raises(ValueError):
        builder.build_context(
            query=query,
            documents=documents,
            fixed_input_tokens=100
        )
@pytest.mark.parametrize(
    "query",
    [None,123,True,[],{}]
)
def test_invalid_query(builder,documents,query):
    with pytest.raises(TypeError):
        builder.build_context(
            query=query,
            documents=documents,
            fixed_input_tokens=100
        )
def test_query_at_character_limit(builder):
    result=builder.build_context(
        query="a"*4000,
        documents=[],
        fixed_input_tokens=4000
    )
    assert len(result.query)==4000
def test_query_exceeds_character_limit(builder):
    with pytest.raises(ValueError):
        builder.build_context(
            query="a"*4001,
            documents=[],
            fixed_input_tokens=4001
        )
@pytest.mark.parametrize(
    "documents",
    [None,{},(),"invalid",123]
)
def test_invalid_document_container(builder,documents):
    with pytest.raises(TypeError):
        build(builder,documents)
def test_sequential_citation_ids(builder,documents):
    result=build(builder,documents)
    assert [
        document.citation_id
        for document in result.documents
    ]==["S1","S2","S3"]
def test_preserve_chunk_ids(builder,documents):
    result=build(builder,documents)
    assert [
        document.chunk_id
        for document in result.documents
    ]==["chunk-1","chunk-2","chunk-3"]
def test_preserve_content(builder,documents):
    result=build(builder,documents)
    assert [
        document.content
        for document in result.documents
    ]==[
        document.page_content
        for document in documents
    ]
def test_preserve_retrieval_scores(builder,documents):
    result=build(builder,documents)
    assert [
        document.retrieval_score
        for document in result.documents
    ]==[0.9,0.8,0.7]
def test_preserve_original_order(builder,documents):
    documents[0].score=-5.0
    documents[1].score=100.0
    result=build(builder,documents)
    assert [
        document.chunk_id
        for document in result.documents
    ]==["chunk-1","chunk-2","chunk-3"]
def test_preserve_retrieval_ranks(builder,documents):
    result=build(builder,documents)
    assert [
        document.retrieval_rank
        for document in result.documents
    ]==[1,2,3]
def test_metadata_extraction(builder,documents):
    result=build(builder,documents)
    document=result.documents[0]
    assert document.source==(
        "https://docs.python.org/errors.html"
    )
    assert document.title=="Errors and Exceptions"
    assert document.framework=="python"
    assert document.topic=="exceptions"
def test_missing_optional_metadata(builder,documents):
    documents[0].metadata={
        "source":"https://example.com/docs"
    }
    result=build(builder,[documents[0]])
    document=result.documents[0]
    assert document.title=="Untitled documentation"
    assert document.framework=="unknown"
    assert document.topic=="unknown"
def test_invalid_optional_metadata(builder,documents):
    documents[0].metadata.update({
        "title":None,
        "framework":123,
        "topic":" "
    })
    result=build(builder,[documents[0]])
    document=result.documents[0]
    assert document.title=="Untitled documentation"
    assert document.framework=="unknown"
    assert document.topic=="unknown"
def test_metadata_whitespace_is_trimmed(builder,documents):
    documents[0].metadata["title"]="  Python Docs  "
    result=build(builder,[documents[0]])
    assert result.documents[0].title=="Python Docs"
def test_format_document(builder,documents):
    result=build(builder,[documents[0]])
    formatted=builder.format_document(
        result.documents[0]
    )
    payload=json.loads(formatted)
    assert payload["citation_id"]=="S1"
    assert payload["content"]==documents[0].page_content
    assert payload["source"]==documents[0].metadata["source"]
    assert payload["title"]=="Errors and Exceptions"
    assert payload["framework"]=="python"
    assert payload["topic"]=="exceptions"
    assert "retrieval_score" not in payload
    assert "retrieval_rank" not in payload
    assert "chunk_id" not in payload
def test_format_context(builder,documents):
    result=build(builder,documents)
    assert builder.format_context(
        result.documents
    )==result.context_text
    records=result.context_text.split("\n\n")
    assert len(records)==3
    assert [
        json.loads(record)["citation_id"]
        for record in records
    ]==["S1","S2","S3"]
def test_format_empty_context(builder):
    assert builder.format_context([])==""
def test_code_content_is_preserved(builder):
    content=(
        "try:\n"
        "    execute()\n"
        "except ValueError:\n"
        "    handle_error()"
    )
    result=build(
        builder,
        [MockDocument("chunk-1",content)]
    )
    assert result.documents[0].content==content
    payload=json.loads(result.context_text)
    assert payload["content"]==content
def test_quotes_and_newlines_are_escaped(builder):
    content=(
        'Python documentation contains "quoted text".\n'
        'It also contains multiple lines.\n\n'
        'Additional explanation follows.'
    )
    result=build(
        builder,
        [MockDocument("chunk-1",content)]
    )
    payload=json.loads(result.context_text)
    assert payload["content"]==content
    assert len(result.context_text.split("\n\n"))==1
def test_unicode_content_is_preserved(builder):
    content=(
        "Python supports Unicode text and international "
        "characters such as తెలుగు and 中文."
    )
    result=build(
        builder,
        [MockDocument("chunk-1",content)]
    )
    assert json.loads(
        result.context_text
    )["content"]==content
def test_exact_duplicate_removed(builder,documents):
    duplicate=MockDocument(
        "chunk-duplicate",
        documents[0].page_content
    )
    result=build(
        builder,
        [documents[0],duplicate,documents[1]]
    )
    assert len(result.documents)==2
    assert result.diagnostics.exact_duplicate_count==1
    assert result.filtered_documents[0].reason=="exact_duplicate"
    assert result.filtered_documents[0].duplicate_of=="chunk-1"
def test_duplicate_chunk_id_removed(builder,documents):
    duplicate=MockDocument(
        "chunk-1",
        "This document contains different content but the same identifier."
    )
    result=build(
        builder,
        [documents[0],duplicate]
    )
    assert len(result.documents)==1
    assert result.diagnostics.filtered_document_count==1
    assert result.filtered_documents[0].reason=="duplicate_chunk_id"
def test_near_duplicate_removed(builder):
    content=(
        "Python exception handling allows developers to manage "
        "unexpected errors during program execution. The interpreter "
        "searches for an appropriate exception handler when an error "
        "occurs. Exception handlers can recover from failures and "
        "allow the application to continue running normally. "
        "Specific exception types help developers distinguish "
        "between different categories of runtime problems."
    )
    result=build(
        builder,
        [
            MockDocument("chunk-1",content),
            MockDocument(
                "chunk-2",
                content+" Additional details."
            )
        ]
    )
    assert len(result.documents)==1
    assert result.diagnostics.near_duplicate_count==1
def test_invalid_document_removed(builder,documents):
    result=build(
        builder,
        [None,documents[0]]
    )
    assert len(result.documents)==1
    assert result.diagnostics.invalid_document_count==1
    assert result.documents[0].retrieval_rank==2
def test_short_document_removed(builder,documents):
    result=build(
        builder,
        [
            MockDocument("short","Short text"),
            documents[0]
        ]
    )
    assert len(result.documents)==1
    assert result.diagnostics.short_document_count==1
def test_all_documents_filtered(builder):
    result=build(
        builder,
        [
            None,
            MockDocument("short","Short")
        ]
    )
    assert result.has_context is False
    assert result.context_text==""
    assert result.diagnostics.filtered_document_count==2
def test_citations_after_filtering(builder,documents):
    duplicate=MockDocument(
        "duplicate",
        documents[0].page_content
    )
    result=build(
        builder,
        [
            documents[0],
            duplicate,
            documents[1]
        ]
    )
    assert [
        document.citation_id
        for document in result.documents
    ]==["S1","S2"]
    assert [
        document.retrieval_rank
        for document in result.documents
    ]==[1,3]
def test_document_limit(
    document_filter,
    token_counter,
    documents
):
    builder=ContextBuilder(
        document_filter=document_filter,
        token_counter=token_counter,
        max_documents=2
    )
    result=build(builder,documents)
    assert len(result.documents)==2
    assert result.diagnostics.document_limit_excluded_count==1
    assert result.filtered_documents[0].reason==(
        "document_limit_exceeded"
    )
def test_default_context_budget(builder,documents):
    result=build(builder,documents)
    assert result.diagnostics.max_context_tokens==2000
    assert result.diagnostics.context_token_count<=2000
def test_request_specific_budget(builder,documents):
    result=build(
        builder,
        documents,
        max_context_tokens=1000
    )
    assert result.diagnostics.max_context_tokens==1000
    assert result.diagnostics.context_token_count<=1000
def test_request_cannot_increase_context_limit(
    builder,
    documents
):
    result=build(
        builder,
        documents,
        max_context_tokens=5000
    )
    assert result.diagnostics.max_context_tokens==2000
def test_token_counter_limit_is_respected(
    document_filter,
    token_counter,
    documents
):
    token_counter.max_context_tokens=500
    builder=ContextBuilder(
        document_filter=document_filter,
        token_counter=token_counter,
        max_context_tokens=2000
    )
    result=build(builder,documents)
    assert result.diagnostics.max_context_tokens==500
    assert result.diagnostics.context_token_count<=500
def test_zero_context_budget(builder,documents):
    result=build(
        builder,
        documents,
        max_context_tokens=0
    )
    assert result.has_context is False
    assert result.diagnostics.budget_excluded_count==3
    assert result.diagnostics.context_token_count==0
def test_budget_exact_boundary(builder,documents):
    first=build(builder,[documents[0]])
    exact_budget=first.diagnostics.context_token_count
    result=build(
        builder,
        [documents[0]],
        max_context_tokens=exact_budget
    )
    assert result.has_context is True
    assert result.diagnostics.context_token_count==exact_budget
    assert result.diagnostics.token_budget_remaining==0
def test_budget_one_token_below_boundary(builder,documents):
    first=build(builder,[documents[0]])
    result=build(
        builder,
        [documents[0]],
        max_context_tokens=(
            first.diagnostics.context_token_count-1
        )
    )
    assert result.has_context is False
    assert result.diagnostics.budget_excluded_count==1
def test_oversized_document_skipped(builder,documents):
    oversized=MockDocument(
        "oversized",
        "Large documentation section. "*200
    )
    result=build(
        builder,
        [oversized,documents[0]],
        max_context_tokens=1000
    )
    assert len(result.documents)==1
    assert result.documents[0].chunk_id=="chunk-1"
    assert result.documents[0].retrieval_rank==2
    assert result.documents[0].citation_id=="S1"
    assert result.diagnostics.budget_excluded_count==1
def test_skip_middle_document_and_continue(
    builder,
    documents
):
    oversized=MockDocument(
        "oversized",
        "Large documentation section. "*200
    )
    result=build(
        builder,
        [documents[0],oversized,documents[1]],
        max_context_tokens=1000
    )
    assert [
        document.chunk_id
        for document in result.documents
    ]==["chunk-1","chunk-2"]
    assert [
        document.retrieval_rank
        for document in result.documents
    ]==[1,3]
    assert [
        document.citation_id
        for document in result.documents
    ]==["S1","S2"]
def test_separator_tokens_are_counted(builder,documents):
    result=build(
        builder,
        documents[:2]
    )
    standalone_tokens=sum(
        document.token_count
        for document in result.documents
    )
    assert result.diagnostics.context_token_count==(
        standalone_tokens+2
    )
def test_combined_context_budget_is_enforced(
    builder,
    documents
):
    initial=build(builder,documents[:2])
    budget=sum(
        document.token_count
        for document in initial.documents
    )
    result=build(
        builder,
        documents[:2],
        max_context_tokens=budget
    )
    assert len(result.documents)==1
    assert result.diagnostics.budget_excluded_count==1
def test_context_token_count_matches_formatted_text(
    builder,
    documents
):
    result=build(builder,documents)
    assert result.diagnostics.context_token_count==(
        builder.token_counter.count_tokens(
            result.context_text
        )
    )
def test_individual_document_token_counts(
    builder,
    documents
):
    result=build(builder,documents)
    for document in result.documents:
        assert document.token_count==(
            builder.token_counter.count_tokens(
                builder.format_document(document)
            )
        )
def test_context_window_limits_budget(builder,documents):
    result=builder.build_context(
        query="Explain exceptions",
        documents=documents,
        fixed_input_tokens=6500
    )
    assert result.diagnostics.max_context_tokens==412
    assert result.diagnostics.context_token_count<=412
def test_context_window_exactly_exhausted(builder,documents):
    result=builder.build_context(
        query="Explain exceptions",
        documents=documents,
        fixed_input_tokens=6912
    )
    assert result.diagnostics.max_context_tokens==0
    assert result.has_context is False
def test_overcommitted_request_rejected(builder,documents):
    with pytest.raises(TokenBudgetExceededError):
        builder.build_context(
            query="Explain exceptions",
            documents=documents,
            fixed_input_tokens=8000
        )
def test_custom_output_reservation(builder,documents):
    result=builder.build_context(
        query="Explain exceptions",
        documents=documents,
        fixed_input_tokens=6000,
        reserved_output_tokens=1500
    )
    assert result.diagnostics.max_context_tokens==436
def test_custom_safety_margin(builder,documents):
    result=builder.build_context(
        query="Explain exceptions",
        documents=documents,
        fixed_input_tokens=6000,
        safety_margin_tokens=512
    )
    assert result.diagnostics.max_context_tokens==656
def test_citation_map(builder,documents):
    result=build(builder,documents)
    citation_map=result.get_citation_map()
    assert set(citation_map)=={"S1","S2","S3"}
    assert citation_map["S2"].chunk_id=="chunk-2"
    assert isinstance(
        citation_map["S2"],
        ContextDocument
    )
def test_empty_citation_map(builder):
    result=build(builder,[])
    assert result.get_citation_map()=={}
def test_citation_map_is_independent(builder,documents):
    result=build(builder,documents)
    citation_map=result.get_citation_map()
    citation_map.clear()
    assert len(result.get_citation_map())==3
def test_unique_source_count(builder,documents):
    result=build(builder,documents)
    assert result.source_count==1
def test_multiple_sources(builder,documents):
    documents[1].metadata["source"]=(
        "https://example.com/another-source"
    )
    result=build(builder,documents)
    assert result.source_count==2
def test_original_documents_not_modified(builder,documents):
    original=deepcopy(documents)
    build(builder,documents)
    assert documents==original
def test_build_calls_are_independent(builder,documents):
    first=build(builder,documents)
    second=build(builder,documents)
    assert first.documents==second.documents
    assert first.context_text==second.context_text
    assert first.documents[0].citation_id=="S1"
    assert second.documents[0].citation_id=="S1"
def test_document_accounting(builder,documents):
    result=build(
        builder,
        [
            None,
            documents[0],
            MockDocument("short","Short"),
            MockDocument(
                "duplicate",
                documents[0].page_content
            ),
            documents[1]
        ]
    )
    diagnostics=result.diagnostics
    assert diagnostics.input_document_count==5
    assert diagnostics.selected_document_count==2
    assert diagnostics.filtered_document_count==3
    assert (
        diagnostics.selected_document_count
        +diagnostics.filtered_document_count
        ==diagnostics.input_document_count
    )
def test_filtered_documents_order(builder,documents):
    oversized=MockDocument(
        "oversized",
        "Large documentation section. "*200
    )
    result=build(
        builder,
        [
            oversized,
            None,
            documents[0],
            MockDocument("short","Short")
        ],
        max_context_tokens=1000
    )
    assert [
        document.retrieval_rank
        for document in result.filtered_documents
    ]==[1,2,4]
def test_diagnostics_latency(builder,documents):
    result=build(builder,documents)
    diagnostics=result.diagnostics
    assert diagnostics.filtering_latency_ms>=0
    assert diagnostics.context_building_latency_ms>=0
    assert diagnostics.total_latency_ms>=0
    assert diagnostics.total_latency_ms>=(
        diagnostics.filtering_latency_ms
    )
    assert diagnostics.total_latency_ms>=(
        diagnostics.context_building_latency_ms
    )
def test_token_budget_utilization(builder,documents):
    result=build(builder,documents)
    diagnostics=result.diagnostics
    assert diagnostics.token_budget_utilization==pytest.approx(
        diagnostics.context_token_count
        /diagnostics.max_context_tokens
    )
    assert 0<=diagnostics.token_budget_utilization<=1
def test_zero_budget_utilization(builder,documents):
    result=build(
        builder,
        documents,
        max_context_tokens=0
    )
    assert result.diagnostics.token_budget_utilization==0.0
    assert result.diagnostics.token_budget_remaining==0
def test_token_count_is_estimated(builder,documents):
    result=build(builder,documents)
    assert result.diagnostics.token_count_is_estimated is True
def test_selected_documents_are_tuple(builder,documents):
    result=build(builder,documents)
    assert isinstance(result.documents,tuple)
def test_filtered_documents_are_tuple(builder,documents):
    result=build(builder,documents)
    assert isinstance(result.filtered_documents,tuple)
def test_all_retrieval_ranks_accounted_for(builder,documents):
    result=build(
        builder,
        [None,*documents],
        max_context_tokens=500
    )
    selected_ranks=[
        document.retrieval_rank
        for document in result.documents
    ]
    filtered_ranks=[
        document.retrieval_rank
        for document in result.filtered_documents
    ]
    assert sorted(
        selected_ranks+filtered_ranks
    )==[1,2,3,4]
@pytest.mark.parametrize(
    "overrides",
    [
        {"max_documents":0},
        {"max_documents":-1},
        {"max_documents":True},
        {"max_documents":1.5},
        {"max_documents":"5"},
        {"max_context_tokens":-1},
        {"max_context_tokens":True},
        {"max_context_tokens":1.5},
        {"max_context_tokens":"2000"},
        {"max_query_chars":0},
        {"max_query_chars":-1},
        {"max_query_chars":True},
        {"max_query_chars":1.5},
        {"max_query_chars":"4000"}
    ]
)
def test_invalid_configuration(
    document_filter,
    token_counter,
    overrides
):
    with pytest.raises(ValueError):
        ContextBuilder(
            document_filter=document_filter,
            token_counter=token_counter,
            **overrides
        )
@pytest.mark.parametrize(
    "budget",
    [-1,True,1.5,"1000"]
)
def test_invalid_request_context_budget(
    builder,
    documents,
    budget
):
    with pytest.raises(ValueError):
        build(
            builder,
            documents,
            max_context_tokens=budget
        )
@pytest.mark.parametrize(
    "fixed_input_tokens",
    [-1,True,1.5,"100",None]
)
def test_invalid_fixed_input_tokens(
    builder,
    documents,
    fixed_input_tokens
):
    with pytest.raises(ValueError):
        builder.build_context(
            query="Explain exceptions",
            documents=documents,
            fixed_input_tokens=fixed_input_tokens
        )
@pytest.mark.parametrize(
    "overrides",
    [
        {"reserved_output_tokens":0},
        {"reserved_output_tokens":-1},
        {"reserved_output_tokens":True},
        {"reserved_output_tokens":1.5},
        {"reserved_output_tokens":"1024"},
        {"safety_margin_tokens":-1},
        {"safety_margin_tokens":True},
        {"safety_margin_tokens":1.5},
        {"safety_margin_tokens":"256"}
    ]
)
def test_invalid_token_reservations(
    builder,
    documents,
    overrides
):
    with pytest.raises(ValueError):
        build(
            builder,
            documents,
            **overrides
        )
