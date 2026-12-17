import json
import logging
from dataclasses import replace
from time import perf_counter
from app.core.config import get_settings
from app.context.context_models import (
    ContextDocument,
    FilteredDocument,
    ContextDiagnostics,
    ContextResult
)
from app.context.document_filter import (
    DocumentFilter,
    DocumentLike,
    RankedDocument
)
from app.context.token_counter import (
    TokenCounter,
    TokenBudgetExceededError
)
logger=logging.getLogger(__name__)
class ContextBuilder:
    SEPARATOR="\n\n"
    def __init__(
        self,
        document_filter:DocumentFilter|None=None,
        token_counter:TokenCounter|None=None,
        max_documents:int|None=None,
        max_context_tokens:int|None=None,
        max_query_chars:int|None=None
    ):
        settings=get_settings()
        self.max_documents=(
            settings.CONTEXT_MAX_DOCUMENTS
            if max_documents is None
            else max_documents
        )
        self.max_context_tokens=(
            settings.CONTEXT_MAX_TOKENS
            if max_context_tokens is None
            else max_context_tokens
        )
        self.max_query_chars=(
            settings.CONTEXT_MAX_QUERY_CHARS
            if max_query_chars is None
            else max_query_chars
        )
        self._validate_configuration()
        self.document_filter=(
            DocumentFilter()
            if document_filter is None
            else document_filter
        )
        self.token_counter=(
            TokenCounter()
            if token_counter is None
            else token_counter
        )
    def _validate_configuration(self):
        if (
            type(self.max_documents) is not int
            or self.max_documents<=0
        ):
            raise ValueError(
                "max_documents must be a positive integer"
            )
        if (
            type(self.max_context_tokens) is not int
            or self.max_context_tokens<0
        ):
            raise ValueError(
                "max_context_tokens must be a non-negative integer"
            )
        if (
            type(self.max_query_chars) is not int
            or self.max_query_chars<=0
        ):
            raise ValueError(
                "max_query_chars must be a positive integer"
            )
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
        if len(query)>self.max_query_chars:
            raise ValueError(
                f"query exceeds maximum length of "
                f"{self.max_query_chars} characters"
            )
        return query
    @staticmethod
    def _get_metadata(
        metadata:dict,
        key:str,
        default:str=""
    )->str:
        value=metadata.get(key)
        if isinstance(value,str) and value.strip():
            return value.strip()
        return default
    def _create_context_document(
        self,
        ranked_document:RankedDocument,
        citation_id:str
    )->ContextDocument:
        document=ranked_document.document
        metadata=document.metadata
        context_document=ContextDocument(
            citation_id=citation_id,
            chunk_id=document.chunk_id,
            content=document.page_content,
            source=self._get_metadata(
                metadata,
                "source"
            ),
            title=self._get_metadata(
                metadata,
                "title",
                "Untitled documentation"
            ),
            framework=self._get_metadata(
                metadata,
                "framework",
                "unknown"
            ),
            topic=self._get_metadata(
                metadata,
                "topic",
                "unknown"
            ),
            retrieval_score=float(document.score),
            retrieval_rank=ranked_document.retrieval_rank,
            token_count=0
        )
        formatted_document=self.format_document(
            context_document
        )
        token_count=self.token_counter.count_tokens(
            formatted_document
        )
        return replace(
            context_document,
            token_count=token_count
        )
    @staticmethod
    def format_document(
        document:ContextDocument
    )->str:
        payload={
            "citation_id":document.citation_id,
            "source":document.source,
            "title":document.title,
            "framework":document.framework,
            "topic":document.topic,
            "content":document.content
        }
        return json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",",":")
        )
    def format_context(
        self,
        documents:list[ContextDocument]|tuple[ContextDocument,...]
    )->str:
        return self.SEPARATOR.join(
            self.format_document(document)
            for document in documents
        )
    def build_context(
        self,
        query:str,
        documents:list[DocumentLike],
        fixed_input_tokens:int,
        max_context_tokens:int|None=None,
        reserved_output_tokens:int|None=None,
        safety_margin_tokens:int|None=None
    )->ContextResult:
        total_start=perf_counter()
        query=self._validate_query(query)
        if not isinstance(documents,list):
            raise TypeError(
                "documents must be a list"
            )
        context_limit=self.max_context_tokens
        if max_context_tokens is not None:
            if (
                type(max_context_tokens) is not int
                or max_context_tokens<0
            ):
                raise ValueError(
                    "max_context_tokens must be a non-negative integer"
                )
            context_limit=min(
                context_limit,
                max_context_tokens
            )
        context_limit=min(
            context_limit,
            self.token_counter.max_context_tokens
        )
        budget=self.token_counter.calculate_budget(
            fixed_input_tokens=fixed_input_tokens,
            max_context_tokens=context_limit,
            reserved_output_tokens=reserved_output_tokens,
            safety_margin_tokens=safety_margin_tokens
        )
        if budget.is_overcommitted:
            raise TokenBudgetExceededError(
                "Fixed input, output reservation and safety "
                "margin exceed the configured context window"
            )
        effective_budget=budget.effective_context_tokens
        filtering_result=self.document_filter.filter_documents(
            documents
        )
        building_start=perf_counter()
        selected_documents=[]
        filtered_documents=list(
            filtering_result.filtered_documents
        )
        context_text=""
        context_token_count=0
        for ranked_document in filtering_result.documents:
            document=ranked_document.document
            retrieval_rank=ranked_document.retrieval_rank
            if len(selected_documents)>=self.max_documents:
                filtered_documents.append(
                    FilteredDocument(
                        chunk_id=document.chunk_id,
                        retrieval_rank=retrieval_rank,
                        reason="document_limit_exceeded"
                    )
                )
                continue
            if effective_budget==0:
                filtered_documents.append(
                    FilteredDocument(
                        chunk_id=document.chunk_id,
                        retrieval_rank=retrieval_rank,
                        reason="token_budget_exceeded"
                    )
                )
                continue
            citation_id=f"S{len(selected_documents)+1}"
            context_document=self._create_context_document(
                ranked_document,
                citation_id
            )
            formatted_document=self.format_document(
                context_document
            )
            candidate_context=(
                context_text
                +self.SEPARATOR
                +formatted_document
                if context_text
                else formatted_document
            )
            candidate_token_count=(
                self.token_counter.count_tokens(
                    candidate_context
                )
            )
            if candidate_token_count>effective_budget:
                filtered_documents.append(
                    FilteredDocument(
                        chunk_id=document.chunk_id,
                        retrieval_rank=retrieval_rank,
                        reason="token_budget_exceeded"
                    )
                )
                continue
            selected_documents.append(
                context_document
            )
            context_text=candidate_context
            context_token_count=candidate_token_count
        filtered_documents.sort(
            key=lambda document:document.retrieval_rank
        )
        final_token_count=self.token_counter.count_tokens(
            context_text
        )
        if final_token_count>effective_budget:
            raise TokenBudgetExceededError(
                "Final context exceeds effective token budget"
            )
        if final_token_count!=context_token_count:
            raise RuntimeError(
                "Inconsistent context token count"
            )
        if (
            len(selected_documents)
            +len(filtered_documents)
            !=len(documents)
        ):
            raise RuntimeError(
                "Context document accounting mismatch"
            )
        reason_counts={}
        for document in filtered_documents:
            reason_counts[document.reason]=(
                reason_counts.get(document.reason,0)+1
            )
        building_latency_ms=(
            perf_counter()-building_start
        )*1000
        total_latency_ms=(
            perf_counter()-total_start
        )*1000
        diagnostics=ContextDiagnostics(
            input_document_count=len(documents),
            selected_document_count=len(
                selected_documents
            ),
            filtered_document_count=len(
                filtered_documents
            ),
            invalid_document_count=reason_counts.get(
                "invalid_document",0
            ),
            exact_duplicate_count=reason_counts.get(
                "exact_duplicate",0
            ),
            near_duplicate_count=reason_counts.get(
                "near_duplicate",0
            ),
            short_document_count=reason_counts.get(
                "short_document",0
            ),
            budget_excluded_count=reason_counts.get(
                "token_budget_exceeded",0
            ),
            document_limit_excluded_count=reason_counts.get(
                "document_limit_exceeded",0
            ),
            context_token_count=final_token_count,
            max_context_tokens=effective_budget,
            token_count_is_estimated=True,
            filtering_latency_ms=filtering_result.latency_ms,
            context_building_latency_ms=building_latency_ms,
            total_latency_ms=total_latency_ms
        )
        logger.debug(
            "Context built: input=%d selected=%d filtered=%d "
            "duplicate_ids=%d tokens=%d budget=%d latency_ms=%.3f",
            diagnostics.input_document_count,
            diagnostics.selected_document_count,
            diagnostics.filtered_document_count,
            reason_counts.get("duplicate_chunk_id",0),
            diagnostics.context_token_count,
            diagnostics.max_context_tokens,
            diagnostics.total_latency_ms
        )
        return ContextResult(
            query=query,
            context_text=context_text,
            documents=tuple(selected_documents),
            filtered_documents=tuple(filtered_documents),
            diagnostics=diagnostics
        )
