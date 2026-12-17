import logging
from copy import deepcopy
from time import perf_counter
from app.core.config import get_settings
from app.retrieval.retrieved_document import RetrievedDocument
from app.retrieval.reranking_exceptions import RerankingError
from app.retrieval.reranked_retrieval_result import (
    RerankedRetrievalDiagnostics,
    RerankedRetrievalResult
)
logger=logging.getLogger(__name__)
class RerankedRetriever:
    def __init__(
        self,
        hybrid_retriever,
        reranker=None,
        candidate_top_k:int=10,
        default_top_k:int=5,
        enable_reranking:bool=True,
        enable_fallback:bool=False
    ):
        self.hybrid_retriever=hybrid_retriever
        self.reranker=reranker
        self.candidate_top_k=candidate_top_k
        self.default_top_k=default_top_k
        self.enable_reranking=enable_reranking
        self.enable_fallback=enable_fallback
        self._validate_configuration()
    @classmethod
    def from_settings(
        cls,
        hybrid_retriever,
        reranker=None,
        **overrides
    ):
        settings=get_settings()
        configuration={
            "candidate_top_k":settings.RERANKER_CANDIDATE_TOP_K,
            "default_top_k":settings.RERANKER_TOP_K,
            "enable_reranking":settings.RERANKER_ENABLED,
            "enable_fallback":settings.RERANKER_ENABLE_FALLBACK
        }
        configuration.update(overrides)
        return cls(
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
            **configuration
        )
    @staticmethod
    def _validate_positive_integer(value,name:str)->None:
        if type(value) is not int or value<=0:
            raise ValueError(
                f"{name} must be a positive integer"
            )
    def _validate_configuration(self)->None:
        self._validate_positive_integer(
            self.candidate_top_k,
            "candidate_top_k"
        )
        self._validate_positive_integer(
            self.default_top_k,
            "default_top_k"
        )
        if self.default_top_k>self.candidate_top_k:
            raise ValueError(
                "default_top_k cannot exceed candidate_top_k"
            )
        if type(self.enable_reranking) is not bool:
            raise TypeError("enable_reranking must be a boolean")
        if type(self.enable_fallback) is not bool:
            raise TypeError("enable_fallback must be a boolean")
        if not callable(
            getattr(
                self.hybrid_retriever,
                "retrieve_with_diagnostics",
                None
            )
        ):
            raise TypeError(
                "Hybrid retriever must provide retrieve_with_diagnostics"
            )
        if self.enable_reranking:
            if not callable(
                getattr(
                    self.reranker,
                    "rerank_with_diagnostics",
                    None
                )
            ):
                raise TypeError(
                    "Enabled reranking requires a valid reranker"
                )
    @staticmethod
    def _validate_query(query:str)->str:
        if not isinstance(query,str):
            raise TypeError("Query must be a string")
        query=query.strip()
        if not query:
            raise ValueError("Query cannot be empty")
        return query
    @staticmethod
    def _validate_source(source:str|None)->None:
        if source is None:
            return
        if not isinstance(source,str):
            raise TypeError("Source must be a string or None")
        if not source.strip():
            raise ValueError("Source cannot be empty")
    def _resolve_top_k(self,top_k:int|None)->int:
        resolved_top_k=(
            self.default_top_k
            if top_k is None
            else top_k
        )
        self._validate_positive_integer(
            resolved_top_k,
            "top_k"
        )
        if resolved_top_k>self.candidate_top_k:
            raise ValueError(
                "top_k cannot exceed candidate_top_k"
            )
        return resolved_top_k
    @staticmethod
    def _validate_candidates(
        candidates:list[RetrievedDocument],
        maximum_count:int
    )->None:
        if not isinstance(candidates,list):
            raise TypeError("Candidates must be a list")
        if len(candidates)>maximum_count:
            raise ValueError(
                "Hybrid retriever returned too many candidates"
            )
        seen_ids=set()
        for document in candidates:
            if not isinstance(document,RetrievedDocument):
                raise TypeError(
                    "Candidates must contain RetrievedDocument objects"
                )
            if not isinstance(document.chunk_id,str) or not document.chunk_id.strip():
                raise ValueError("Candidate chunk_id cannot be empty")
            if document.chunk_id in seen_ids:
                raise ValueError(
                    f"Duplicate candidate: {document.chunk_id}"
                )
            seen_ids.add(document.chunk_id)
    @staticmethod
    def _validate_reranked_documents(
        documents:list[RetrievedDocument],
        candidates:list[RetrievedDocument],
        top_k:int
    )->None:
        if not isinstance(documents,list):
            raise TypeError("Reranked documents must be a list")
        expected_count=min(top_k,len(candidates))
        if len(documents)!=expected_count:
            raise ValueError(
                "Unexpected number of reranked documents"
            )
        candidate_map={
            document.chunk_id:document
            for document in candidates
        }
        seen_ids=set()
        for document in documents:
            if not isinstance(document,RetrievedDocument):
                raise TypeError(
                    "Invalid reranked document type"
                )
            if document.chunk_id not in candidate_map:
                raise ValueError(
                    "Reranker returned a document outside the candidate set"
                )
            if document.chunk_id in seen_ids:
                raise ValueError(
                    "Reranker returned duplicate documents"
                )
            seen_ids.add(document.chunk_id)
            original=candidate_map[document.chunk_id]
            if document.page_content!=original.page_content:
                raise ValueError(
                    "Reranker modified original document content"
                )
    @staticmethod
    def _copy_hybrid_documents(
        candidates:list[RetrievedDocument],
        top_k:int,
        status:str
    )->list[RetrievedDocument]:
        documents=deepcopy(candidates[:top_k])
        for document in documents:
            document.metadata.update({
                "reranking_applied":False,
                "reranking_status":status,
                "reranking_fallback_used":status=="fallback"
            })
        return documents
    def retrieve_with_diagnostics(
        self,
        query:str,
        top_k:int|None=None,
        source:str|None=None
    )->RerankedRetrievalResult:
        total_start=perf_counter()
        query=self._validate_query(query)
        self._validate_source(source)
        resolved_top_k=self._resolve_top_k(top_k)
        retrieval_depth=(
            self.candidate_top_k
            if self.enable_reranking
            else resolved_top_k
        )
        hybrid_start=perf_counter()
        hybrid_result=self.hybrid_retriever.retrieve_with_diagnostics(
            query=query,
            top_k=retrieval_depth,
            source=source
        )
        hybrid_latency=(
            perf_counter()-hybrid_start
        )*1000
        candidates=hybrid_result.documents
        self._validate_candidates(
            candidates,
            retrieval_depth
        )
        reranking_applied=False
        fallback_used=False
        reranking_latency=0.0
        reranking_diagnostics=None
        error_type=None
        if not self.enable_reranking:
            status="disabled"
            documents=self._copy_hybrid_documents(
                candidates,
                resolved_top_k,
                status
            )
        elif not candidates:
            status="skipped_empty"
            documents=[]
        else:
            reranking_start=perf_counter()
            try:
                reranking_result=self.reranker.rerank_with_diagnostics(
                    query=query,
                    documents=deepcopy(candidates),
                    top_k=resolved_top_k
                )
            except RerankingError as exc:
                reranking_latency=(
                    perf_counter()-reranking_start
                )*1000
                if not self.enable_fallback:
                    raise
                status="fallback"
                fallback_used=True
                error_type=type(exc).__name__
                logger.warning(
                    "Reranking failed; returning hybrid results. Error type: %s",
                    error_type
                )
                documents=self._copy_hybrid_documents(
                    candidates,
                    resolved_top_k,
                    status
                )
            else:
                reranking_latency=(
                    perf_counter()-reranking_start
                )*1000
                self._validate_reranked_documents(
                    reranking_result.documents,
                    candidates,
                    resolved_top_k
                )
                documents=deepcopy(
                    reranking_result.documents
                )
                reranking_diagnostics=reranking_result.diagnostics
                reranking_applied=True
                status="success"
                for document in documents:
                    document.metadata.update({
                        "reranking_applied":True,
                        "reranking_status":"success",
                        "reranking_fallback_used":False
                    })
        candidate_snapshot=deepcopy(candidates)
        total_latency=(
            perf_counter()-total_start
        )*1000
        diagnostics=RerankedRetrievalDiagnostics(
            reranking_enabled=self.enable_reranking,
            reranking_applied=reranking_applied,
            fallback_enabled=self.enable_fallback,
            fallback_used=fallback_used,
            reranking_status=status,
            candidate_top_k=retrieval_depth,
            requested_top_k=resolved_top_k,
            candidate_count=len(candidates),
            final_count=len(documents),
            hybrid_latency_ms=hybrid_latency,
            reranking_latency_ms=reranking_latency,
            total_latency_ms=total_latency,
            hybrid_diagnostics=hybrid_result.diagnostics,
            reranking_diagnostics=reranking_diagnostics,
            error_type=error_type
        )
        logger.debug(
            "Retrieval completed: status=%s candidates=%d final=%d latency_ms=%.3f",
            status,
            len(candidates),
            len(documents),
            total_latency
        )
        return RerankedRetrievalResult(
            query=query,
            documents=documents,
            candidates=candidate_snapshot,
            diagnostics=diagnostics
        )
    def retrieve(
        self,
        query:str,
        top_k:int|None=None,
        source:str|None=None
    )->list[RetrievedDocument]:
        result=self.retrieve_with_diagnostics(
            query=query,
            top_k=top_k,
            source=source
        )
        return result.documents
