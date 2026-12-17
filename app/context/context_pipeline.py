import logging
from time import perf_counter
from typing import Protocol
from app.context.document_filter import DocumentLike
from app.context.prompt_builder import PromptBuilder
from app.context.pipeline_models import (
    ContextPipelineDiagnostics,
    ContextPipelineResult
)
logger=logging.getLogger(__name__)
class RetrieverLike(Protocol):
    def retrieve(
        self,
        query:str,
        top_k:int|None=None,
        source:str|None=None
    )->list[DocumentLike]:
        ...
class ContextPipeline:
    def __init__(
        self,
        retriever:RetrieverLike,
        prompt_builder:PromptBuilder|None=None,
        default_top_k:int=10,
        max_top_k:int=50
    ):
        if (
            type(default_top_k) is not int
            or default_top_k<=0
        ):
            raise ValueError(
                "default_top_k must be a positive integer"
            )
        if (
            type(max_top_k) is not int
            or max_top_k<=0
        ):
            raise ValueError(
                "max_top_k must be a positive integer"
            )
        if default_top_k>max_top_k:
            raise ValueError(
                "default_top_k cannot exceed max_top_k"
            )
        if not callable(
            getattr(retriever,"retrieve",None)
        ):
            raise TypeError(
                "retriever must provide a retrieve method"
            )
        self.retriever=retriever
        self.prompt_builder=(
            PromptBuilder()
            if prompt_builder is None
            else prompt_builder
        )
        self.default_top_k=default_top_k
        self.max_top_k=max_top_k
    def _validate_query(self,query:str)->str:
        if not isinstance(query,str):
            raise TypeError(
                "query must be a string"
            )
        query=query.strip()
        if not query:
            raise ValueError(
                "query must not be empty"
            )
        max_query_chars=(
            self.prompt_builder
            .context_builder
            .max_query_chars
        )
        if len(query)>max_query_chars:
            raise ValueError(
                f"query exceeds maximum length "
                f"of {max_query_chars} characters"
            )
        return query
    def _resolve_top_k(
        self,
        top_k:int|None
    )->int:
        resolved=(
            self.default_top_k
            if top_k is None
            else top_k
        )
        if (
            type(resolved) is not int
            or resolved<=0
        ):
            raise ValueError(
                "top_k must be a positive integer"
            )
        if resolved>self.max_top_k:
            raise ValueError(
                f"top_k cannot exceed {self.max_top_k}"
            )
        return resolved
    @staticmethod
    def _validate_source(
        source:str|None
    )->str|None:
        if source is None:
            return None
        if not isinstance(source,str):
            raise TypeError(
                "source must be a string"
            )
        source=source.strip()
        if not source:
            raise ValueError(
                "source must not be empty"
            )
        return source
    def _validate_budget(
        self,
        query:str,
        max_context_tokens:int|None,
        reserved_output_tokens:int|None,
        safety_margin_tokens:int|None
    ):
        counter=self.prompt_builder.token_counter
        fixed_input_tokens=(
            self.prompt_builder
            .calculate_fixed_input_tokens(query)
        )
        budget=counter.calculate_budget(
            fixed_input_tokens=fixed_input_tokens,
            max_context_tokens=max_context_tokens,
            reserved_output_tokens=reserved_output_tokens,
            safety_margin_tokens=safety_margin_tokens
        )
        if budget.is_overcommitted:
            from app.context.token_counter import (
                TokenBudgetExceededError
            )
            raise TokenBudgetExceededError(
                "Request exceeds the configured context window"
            )
    def run(
        self,
        query:str,
        top_k:int|None=None,
        source:str|None=None,
        max_context_tokens:int|None=None,
        reserved_output_tokens:int|None=None,
        safety_margin_tokens:int|None=None
    )->ContextPipelineResult:
        total_start=perf_counter()
        query=self._validate_query(query)
        resolved_top_k=self._resolve_top_k(top_k)
        source=self._validate_source(source)
        self._validate_budget(
            query=query,
            max_context_tokens=max_context_tokens,
            reserved_output_tokens=reserved_output_tokens,
            safety_margin_tokens=safety_margin_tokens
        )
        retrieval_start=perf_counter()
        retrieved_documents=self.retriever.retrieve(
            query=query,
            top_k=resolved_top_k,
            source=source
        )
        retrieval_latency_ms=(
            perf_counter()-retrieval_start
        )*1000
        if not isinstance(retrieved_documents,list):
            raise TypeError(
                "Retriever must return a list of documents"
            )
        if len(retrieved_documents)>resolved_top_k:
            raise ValueError(
                "Retriever returned more documents "
                "than requested"
            )
        prompt_start=perf_counter()
        prompt_result=self.prompt_builder.build_prompt(
            query=query,
            documents=retrieved_documents,
            max_context_tokens=max_context_tokens,
            reserved_output_tokens=reserved_output_tokens,
            safety_margin_tokens=safety_margin_tokens
        )
        prompt_building_latency_ms=(
            perf_counter()-prompt_start
        )*1000
        context_result=prompt_result.context_result
        context_diagnostics=context_result.diagnostics
        total_latency_ms=(
            perf_counter()-total_start
        )*1000
        diagnostics=ContextPipelineDiagnostics(
            requested_top_k=resolved_top_k,
            retrieved_document_count=len(
                retrieved_documents
            ),
            selected_document_count=len(
                context_result.documents
            ),
            filtered_document_count=len(
                context_result.filtered_documents
            ),
            unique_source_count=context_result.source_count,
            context_token_count=(
                context_diagnostics.context_token_count
            ),
            estimated_input_tokens=(
                prompt_result.estimated_input_tokens
            ),
            reserved_output_tokens=(
                prompt_result.reserved_output_tokens
            ),
            token_safety_margin=(
                prompt_result.token_safety_margin
            ),
            estimated_total_tokens=(
                prompt_result.estimated_total_tokens
            ),
            retrieval_latency_ms=retrieval_latency_ms,
            prompt_building_latency_ms=prompt_building_latency_ms,
            total_latency_ms=total_latency_ms
        )
        logger.info(
            "Context pipeline completed: "
            "requested=%d retrieved=%d selected=%d "
            "context_tokens=%d estimated_total_tokens=%d "
            "retrieval_ms=%.3f prompt_ms=%.3f total_ms=%.3f",
            diagnostics.requested_top_k,
            diagnostics.retrieved_document_count,
            diagnostics.selected_document_count,
            diagnostics.context_token_count,
            diagnostics.estimated_total_tokens,
            diagnostics.retrieval_latency_ms,
            diagnostics.prompt_building_latency_ms,
            diagnostics.total_latency_ms
        )
        return ContextPipelineResult(
            query=query,
            prompt_result=prompt_result,
            diagnostics=diagnostics
        )
