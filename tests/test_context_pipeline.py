from copy import deepcopy
from dataclasses import dataclass,field
from types import SimpleNamespace
from unittest.mock import Mock,patch
import pytest
from app.context.context_pipeline import ContextPipeline
from app.context.pipeline_models import (
    ContextPipelineResult,
    ContextPipelineDiagnostics
)
from app.context.context_builder import ContextBuilder
from app.context.prompt_builder import PromptBuilder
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
    score:float=0.8
    metadata:dict=field(
        default_factory=lambda:{
            "source":"https://docs.python.org/3.11/tutorial/errors.html",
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
def documents():
    return [
        MockDocument(
            "chunk-1",
            "Python uses try and except clauses to handle runtime exceptions.",
            0.95
        ),
        MockDocument(
            "chunk-2",
            "The finally clause executes when control leaves the try statement.",
            0.90
        ),
        MockDocument(
            "chunk-3",
            "Custom exceptions inherit from the built-in Exception class.",
            0.85
        )
    ]
@pytest.fixture
def retriever(documents):
    retriever=Mock()
    retriever.retrieve.return_value=documents
    return retriever
@pytest.fixture
def prompt_builder():
    counter=TokenCounter(
        encoder=FakeEncoder()
    )
    context_builder=ContextBuilder(
        token_counter=counter
    )
    return PromptBuilder(
        context_builder=context_builder
    )
@pytest.fixture
def pipeline(retriever,prompt_builder):
    return ContextPipeline(
        retriever=retriever,
        prompt_builder=prompt_builder
    )
def run(pipeline,**kwargs):
    return pipeline.run(
        query="Explain Python exceptions",
        **kwargs
    )
def test_default_configuration(pipeline):
    assert pipeline.default_top_k==10
    assert pipeline.max_top_k==50
def test_default_prompt_builder(retriever):
    with patch(
        "app.context.token_counter.tiktoken.get_encoding",
        return_value=FakeEncoder()
    ):
        pipeline=ContextPipeline(
            retriever=retriever
        )
    assert isinstance(
        pipeline.prompt_builder,
        PromptBuilder
    )
def test_dependency_injection(
    pipeline,
    retriever,
    prompt_builder
):
    assert pipeline.retriever is retriever
    assert pipeline.prompt_builder is prompt_builder
def test_custom_configuration(
    retriever,
    prompt_builder
):
    pipeline=ContextPipeline(
        retriever=retriever,
        prompt_builder=prompt_builder,
        default_top_k=5,
        max_top_k=20
    )
    assert pipeline.default_top_k==5
    assert pipeline.max_top_k==20
@pytest.mark.parametrize(
    "overrides",
    [
        {"default_top_k":0},
        {"default_top_k":-1},
        {"default_top_k":True},
        {"default_top_k":1.5},
        {"default_top_k":"10"},
        {"max_top_k":0},
        {"max_top_k":-1},
        {"max_top_k":True},
        {"max_top_k":"50"},
        {"default_top_k":51}
    ]
)
def test_invalid_configuration(
    retriever,
    prompt_builder,
    overrides
):
    with pytest.raises(ValueError):
        ContextPipeline(
            retriever=retriever,
            prompt_builder=prompt_builder,
            **overrides
        )
@pytest.mark.parametrize(
    "retriever",
    [None,123,object()]
)
def test_invalid_retriever(
    retriever,
    prompt_builder
):
    with pytest.raises(TypeError):
        ContextPipeline(
            retriever=retriever,
            prompt_builder=prompt_builder
        )
def test_valid_pipeline_result(pipeline):
    result=run(pipeline)
    assert isinstance(
        result,
        ContextPipelineResult
    )
    assert isinstance(
        result.diagnostics,
        ContextPipelineDiagnostics
    )
    assert result.has_context is True
    assert result.query=="Explain Python exceptions"
def test_default_retrieval_depth(
    pipeline,
    retriever
):
    run(pipeline)
    retriever.retrieve.assert_called_once_with(
        query="Explain Python exceptions",
        top_k=10,
        source=None
    )
def test_custom_retrieval_depth(
    pipeline,
    retriever
):
    run(pipeline,top_k=5)
    retriever.retrieve.assert_called_once_with(
        query="Explain Python exceptions",
        top_k=5,
        source=None
    )
def test_maximum_retrieval_depth(
    pipeline,
    retriever
):
    run(pipeline,top_k=50)
    assert (
        retriever.retrieve.call_args.kwargs["top_k"]
        ==50
    )
@pytest.mark.parametrize(
    "top_k",
    [0,-1,True,1.5,"10",51]
)
def test_invalid_top_k(
    pipeline,
    retriever,
    top_k
):
    with pytest.raises(ValueError):
        run(pipeline,top_k=top_k)
    retriever.retrieve.assert_not_called()
@pytest.mark.parametrize(
    "query",
    [""," ","\n\t","a"*4001]
)
def test_invalid_query(
    pipeline,
    retriever,
    query
):
    with pytest.raises(ValueError):
        pipeline.run(query=query)
    retriever.retrieve.assert_not_called()
@pytest.mark.parametrize(
    "query",
    [None,123,True,[],{}]
)
def test_invalid_query_type(
    pipeline,
    retriever,
    query
):
    with pytest.raises(TypeError):
        pipeline.run(query=query)
    retriever.retrieve.assert_not_called()
def test_query_is_trimmed(
    pipeline,
    retriever
):
    result=pipeline.run(
        query="  Explain exceptions  "
    )
    assert result.query=="Explain exceptions"
    assert (
        retriever.retrieve.call_args.kwargs["query"]
        =="Explain exceptions"
    )
def test_source_filter(
    pipeline,
    retriever
):
    source="https://docs.python.org/3.11/tutorial/errors.html"
    run(pipeline,source=source)
    assert (
        retriever.retrieve.call_args.kwargs["source"]
        ==source
    )
def test_source_is_trimmed(
    pipeline,
    retriever
):
    run(
        pipeline,
        source="  https://example.com/docs  "
    )
    assert (
        retriever.retrieve.call_args.kwargs["source"]
        =="https://example.com/docs"
    )
@pytest.mark.parametrize(
    "source",
    [""," ","\n"]
)
def test_empty_source(
    pipeline,
    retriever,
    source
):
    with pytest.raises(ValueError):
        run(pipeline,source=source)
    retriever.retrieve.assert_not_called()
@pytest.mark.parametrize(
    "source",
    [123,True,[],{}]
)
def test_invalid_source_type(
    pipeline,
    retriever,
    source
):
    with pytest.raises(TypeError):
        run(pipeline,source=source)
    retriever.retrieve.assert_not_called()
@pytest.mark.parametrize(
    "overrides",
    [
        {"max_context_tokens":-1},
        {"max_context_tokens":True},
        {"max_context_tokens":"100"},
        {"reserved_output_tokens":0},
        {"reserved_output_tokens":-1},
        {"safety_margin_tokens":-1}
    ]
)
def test_invalid_budget_fails_before_retrieval(
    pipeline,
    retriever,
    overrides
):
    with pytest.raises(ValueError):
        run(pipeline,**overrides)
    retriever.retrieve.assert_not_called()
def test_overcommitted_request(
    pipeline,
    retriever
):
    with pytest.raises(TokenBudgetExceededError):
        run(
            pipeline,
            reserved_output_tokens=8000
        )
    retriever.retrieve.assert_not_called()
def test_empty_retrieval(
    pipeline,
    retriever
):
    retriever.retrieve.return_value=[]
    result=run(pipeline)
    assert result.has_context is False
    assert result.diagnostics.retrieved_document_count==0
    assert result.diagnostics.selected_document_count==0
    assert result.diagnostics.document_retention_rate==0.0
    assert result.get_citation_map()=={}
@pytest.mark.parametrize(
    "returned",
    [None,{},(),"invalid",123]
)
def test_invalid_retrieval_response(
    pipeline,
    retriever,
    returned
):
    retriever.retrieve.return_value=returned
    with pytest.raises(TypeError):
        run(pipeline)
def test_retriever_exceeds_requested_depth(
    pipeline,
    retriever
):
    with pytest.raises(ValueError):
        run(pipeline,top_k=1)
def test_retrieval_error_propagates(
    pipeline,
    retriever
):
    retriever.retrieve.side_effect=RuntimeError(
        "Retrieval failed"
    )
    with pytest.raises(
        RuntimeError,
        match="Retrieval failed"
    ):
        run(pipeline)
def test_prompt_error_propagates(
    pipeline,
    prompt_builder
):
    with patch.object(
        prompt_builder,
        "build_prompt",
        side_effect=RuntimeError(
            "Prompt construction failed"
        )
    ):
        with pytest.raises(
            RuntimeError,
            match="Prompt construction failed"
        ):
            run(pipeline)
def test_document_counts(pipeline):
    result=run(pipeline)
    diagnostics=result.diagnostics
    assert diagnostics.retrieved_document_count==3
    assert diagnostics.selected_document_count==3
    assert diagnostics.filtered_document_count==0
def test_duplicate_document_filtering(
    pipeline,
    retriever,
    documents
):
    duplicate=MockDocument(
        "duplicate",
        documents[0].page_content
    )
    retriever.retrieve.return_value=[
        documents[0],
        duplicate,
        documents[1]
    ]
    result=run(pipeline)
    assert result.diagnostics.retrieved_document_count==3
    assert result.diagnostics.selected_document_count==2
    assert result.diagnostics.filtered_document_count==1
    assert result.diagnostics.document_retention_rate==pytest.approx(
        2/3
    )
def test_all_documents_filtered(
    pipeline,
    retriever
):
    retriever.retrieve.return_value=[
        None,
        MockDocument("short","Short")
    ]
    result=run(pipeline)
    assert result.has_context is False
    assert result.diagnostics.filtered_document_count==2
def test_context_budget(pipeline):
    result=run(
        pipeline,
        max_context_tokens=300
    )
    assert result.diagnostics.context_token_count<=300
def test_zero_context_budget(pipeline):
    result=run(
        pipeline,
        max_context_tokens=0
    )
    assert result.has_context is False
    assert result.diagnostics.context_token_count==0
    assert result.diagnostics.selected_document_count==0
def test_custom_output_reservation(pipeline):
    result=run(
        pipeline,
        reserved_output_tokens=512
    )
    assert result.diagnostics.reserved_output_tokens==512
def test_custom_safety_margin(pipeline):
    result=run(
        pipeline,
        safety_margin_tokens=128
    )
    assert result.diagnostics.token_safety_margin==128
def test_token_accounting(pipeline):
    result=run(pipeline)
    diagnostics=result.diagnostics
    assert diagnostics.estimated_total_tokens==(
        diagnostics.estimated_input_tokens
        +diagnostics.reserved_output_tokens
        +diagnostics.token_safety_margin
    )
    assert diagnostics.estimated_total_tokens<=8192
def test_latency_diagnostics(pipeline):
    result=run(pipeline)
    diagnostics=result.diagnostics
    assert diagnostics.retrieval_latency_ms>=0
    assert diagnostics.prompt_building_latency_ms>=0
    assert diagnostics.total_latency_ms>=(
        diagnostics.retrieval_latency_ms
        +diagnostics.prompt_building_latency_ms
    )
def test_unique_sources(pipeline):
    result=run(pipeline)
    assert result.diagnostics.unique_source_count==1
def test_citation_map(pipeline):
    result=run(pipeline)
    assert set(
        result.get_citation_map()
    )=={"S1","S2","S3"}
def test_message_format(pipeline):
    result=run(pipeline)
    messages=result.to_messages()
    assert len(messages)==2
    assert messages[0]["role"]=="system"
    assert messages[1]["role"]=="user"
    assert messages==result.prompt_result.to_messages()
def test_messages_are_independent(pipeline):
    result=run(pipeline)
    messages=result.to_messages()
    messages.clear()
    assert len(result.to_messages())==2
def test_original_documents_unchanged(
    pipeline,
    documents
):
    original=deepcopy(documents)
    run(pipeline)
    assert documents==original
def test_independent_requests(pipeline):
    first=pipeline.run(
        query="Explain exceptions"
    )
    second=pipeline.run(
        query="Explain finally"
    )
    assert first.query!=second.query
    assert first.to_messages()!=second.to_messages()
def test_diagnostics_match_context(pipeline):
    result=run(pipeline)
    context=result.prompt_result.context_result
    diagnostics=result.diagnostics
    assert diagnostics.context_token_count==(
        context.diagnostics.context_token_count
    )
    assert diagnostics.selected_document_count==len(
        context.documents
    )
    assert diagnostics.filtered_document_count==len(
        context.filtered_documents
    )
    assert diagnostics.unique_source_count==context.source_count
def test_document_accounting(pipeline):
    result=run(pipeline)
    diagnostics=result.diagnostics
    assert (
        diagnostics.selected_document_count
        +diagnostics.filtered_document_count
        ==diagnostics.retrieved_document_count
    )
def test_document_retention_rate(pipeline):
    result=run(pipeline)
    assert result.diagnostics.document_retention_rate==1.0
