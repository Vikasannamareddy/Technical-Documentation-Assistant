import logging
from math import isfinite
from time import perf_counter
from app.retrieval.semantic_retriever import SemanticRetriever,RetrievalError
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.rank_fusion import RankFusion
from app.retrieval.retrieved_document import RetrievedDocument
from app.retrieval.retrieval_result import RetrievalDiagnostics,HybridRetrievalResult
from app.retrieval.hybrid_exceptions import AllRetrieversFailedError
from app.core.config import get_settings
logger=logging.getLogger(__name__)
class HybridRetriever:
    def __init__(self,semantic_retriever:SemanticRetriever,bm25_retriever:BM25Retriever,semantic_top_k:int=10,bm25_top_k:int=10,default_top_k:int|None=None,semantic_weight:float=0.5,bm25_weight:float=0.5,rrf_k:int=60,enable_fallback:bool=False,fallback_exceptions:tuple[type[Exception],...]=(RuntimeError,TimeoutError,ConnectionError,RetrievalError)):
        self.semantic_retriever=semantic_retriever
        self.bm25_retriever=bm25_retriever
        if default_top_k is None:
            default_top_k=get_settings().RETRIEVAL_TOP_K
        self._validate_positive_integer(semantic_top_k,"Semantic Top K")
        self._validate_positive_integer(bm25_top_k,"BM25 Top K")
        self._validate_positive_integer(default_top_k,"Default Top K")
        self._validate_weight(semantic_weight,"Semantic weight")
        self._validate_weight(bm25_weight,"BM25 weight")
        total_weight=semantic_weight+bm25_weight
        if not isfinite(total_weight) or total_weight<=0:
            raise ValueError("Total retrieval weight must be finite and positive")
        if type(enable_fallback) is not bool:
            raise ValueError("Enable fallback must be a boolean")
        if not isinstance(fallback_exceptions,tuple) or not fallback_exceptions:
            raise ValueError("Fallback exceptions must be a non-empty tuple")
        for exception_type in fallback_exceptions:
            if not isinstance(exception_type,type) or not issubclass(exception_type,Exception) or exception_type is Exception:
                raise ValueError("Invalid fallback exception type")
        self.semantic_top_k=semantic_top_k
        self.bm25_top_k=bm25_top_k
        self.default_top_k=default_top_k
        self.semantic_weight=semantic_weight/total_weight
        self.bm25_weight=bm25_weight/total_weight
        self.rank_fusion=RankFusion(k=rrf_k)
        self.enable_fallback=enable_fallback
        self.fallback_exceptions=fallback_exceptions
    @classmethod
    def from_settings(cls,semantic_retriever:SemanticRetriever,bm25_retriever:BM25Retriever,**overrides):
        settings=get_settings()
        configuration={
            "semantic_top_k":settings.HYBRID_SEMANTIC_TOP_K,
            "bm25_top_k":settings.HYBRID_BM25_TOP_K,
            "default_top_k":settings.HYBRID_TOP_K,
            "semantic_weight":settings.HYBRID_SEMANTIC_WEIGHT,
            "bm25_weight":settings.HYBRID_BM25_WEIGHT,
            "rrf_k":settings.HYBRID_RRF_K,
            "enable_fallback":settings.HYBRID_ENABLE_FALLBACK
        }
        configuration.update(overrides)
        return cls(
            semantic_retriever=semantic_retriever,
            bm25_retriever=bm25_retriever,
            **configuration
        )
    @staticmethod
    def _validate_positive_integer(value:int,name:str)->None:
        if type(value) is not int or value<=0:
            raise ValueError(f"{name} must be a positive integer")
    @staticmethod
    def _validate_weight(value:float,name:str)->None:
        if isinstance(value,bool) or not isinstance(value,(int,float)):
            raise ValueError(f"{name} must be numeric")
        if not isfinite(value) or value<0:
            raise ValueError(f"{name} must be finite and non-negative")
    @staticmethod
    def _validate_query(query:str)->None:
        if not isinstance(query,str):
            raise TypeError("Query must be a string")
        if not query.strip():
            raise ValueError("Query must not be empty")
    @staticmethod
    def _validate_source(source:str|None)->None:
        if source is not None:
            if not isinstance(source,str) or not source.strip():
                raise ValueError("Source must be a non-empty string")
    def _resolve_top_k(self,top_k:int|None)->int:
        resolved_top_k=self.default_top_k if top_k is None else top_k
        self._validate_positive_integer(resolved_top_k,"Top K")
        return resolved_top_k
    def _execute_retriever(self,method:str,retriever,query:str,top_k:int,source:str|None,weight:float):
        if weight==0:
            return [],0.0,"disabled",None
        start=perf_counter()
        try:
            documents=retriever.retrieve(
                query=query,
                top_k=top_k,
                source=source
            )
        except self.fallback_exceptions as error:
            latency_ms=(perf_counter()-start)*1000
            logger.warning(
                "retrieval_failed method=%s error_type=%s fallback_enabled=%s latency_ms=%.3f",
                method,
                type(error).__name__,
                self.enable_fallback,
                latency_ms
            )
            if not self.enable_fallback:
                raise
            return [],latency_ms,"failed",error
        latency_ms=(perf_counter()-start)*1000
        if not isinstance(documents,list):
            raise TypeError(f"{method} retriever must return a list")
        status="success" if documents else "empty"
        return documents,latency_ms,status,None
    def _resolve_effective_weights(self,semantic_status:str,bm25_status:str)->dict[str,float]:
        semantic_weight=self.semantic_weight
        bm25_weight=self.bm25_weight
        if semantic_status=="failed":
            semantic_weight=0.0
        if bm25_status=="failed":
            bm25_weight=0.0
        total_weight=semantic_weight+bm25_weight
        if total_weight<=0:
            failed_methods=tuple(
                method
                for method,status in (
                    ("semantic",semantic_status),
                    ("bm25",bm25_status)
                )
                if status=="failed"
            )
            raise AllRetrieversFailedError(
                "All enabled retrieval methods failed",
                failed_methods=failed_methods
            )
        return {
            "semantic":semantic_weight/total_weight,
            "bm25":bm25_weight/total_weight
        }
    def retrieve_with_diagnostics(self,query:str,top_k:int|None=None,source:str|None=None)->HybridRetrievalResult:
        total_start=perf_counter()
        self._validate_query(query)
        self._validate_source(source)
        final_top_k=self._resolve_top_k(top_k)
        query=query.strip()
        semantic_candidate_k=max(self.semantic_top_k,final_top_k)
        bm25_candidate_k=max(self.bm25_top_k,final_top_k)
        semantic_results,semantic_latency_ms,semantic_status,semantic_error=self._execute_retriever(
            method="semantic",
            retriever=self.semantic_retriever,
            query=query,
            top_k=semantic_candidate_k,
            source=source,
            weight=self.semantic_weight
        )
        bm25_results,bm25_latency_ms,bm25_status,bm25_error=self._execute_retriever(
            method="bm25",
            retriever=self.bm25_retriever,
            query=query,
            top_k=bm25_candidate_k,
            source=source,
            weight=self.bm25_weight
        )
        failed_methods=tuple(
            method
            for method,status in (
                ("semantic",semantic_status),
                ("bm25",bm25_status)
            )
            if status=="failed"
        )
        try:
            weights=self._resolve_effective_weights(
                semantic_status=semantic_status,
                bm25_status=bm25_status
            )
        except AllRetrieversFailedError as error:
            logger.error(
                "hybrid_retrieval_unavailable failed_methods=%s",
                failed_methods
            )
            raise error from (semantic_error or bm25_error)
        fallback_used=bool(failed_methods)
        if fallback_used:
            logger.warning(
                "hybrid_fallback_used failed_methods=%s semantic_weight=%.3f bm25_weight=%.3f",
                failed_methods,
                weights["semantic"],
                weights["bm25"]
            )
        rankings={
            "semantic":semantic_results,
            "bm25":bm25_results
        }
        fusion_start=perf_counter()
        fused_documents=self.rank_fusion.fuse(
            rankings=rankings,
            top_k=final_top_k,
            weights=weights
        )
        fusion_latency_ms=(perf_counter()-fusion_start)*1000
        semantic_ids={
            document.chunk_id
            for document in semantic_results
        }
        bm25_ids={
            document.chunk_id
            for document in bm25_results
        }
        overlap_count=len(semantic_ids&bm25_ids)
        unique_candidate_count=len(semantic_ids|bm25_ids)
        total_latency_ms=(perf_counter()-total_start)*1000
        diagnostics=RetrievalDiagnostics(
            semantic_latency_ms=semantic_latency_ms,
            bm25_latency_ms=bm25_latency_ms,
            fusion_latency_ms=fusion_latency_ms,
            total_latency_ms=total_latency_ms,
            semantic_count=len(semantic_results),
            bm25_count=len(bm25_results),
            overlap_count=overlap_count,
            unique_candidate_count=unique_candidate_count,
            final_count=len(fused_documents),
            semantic_top_k=semantic_candidate_k if self.semantic_weight>0 else 0,
            bm25_top_k=bm25_candidate_k if self.bm25_weight>0 else 0,
            final_top_k=final_top_k,
            semantic_weight=self.semantic_weight,
            bm25_weight=self.bm25_weight,
            rrf_k=self.rank_fusion.k,
            fallback_enabled=self.enable_fallback,
            fallback_used=fallback_used,
            failed_methods=failed_methods,
            effective_semantic_weight=weights["semantic"],
            effective_bm25_weight=weights["bm25"],
            semantic_status=semantic_status,
            bm25_status=bm25_status
        )
        logger.debug(
            "hybrid_retrieval_completed semantic_status=%s bm25_status=%s final_count=%d fallback_used=%s latency_ms=%.3f",
            semantic_status,
            bm25_status,
            len(fused_documents),
            fallback_used,
            total_latency_ms
        )
        return HybridRetrievalResult(
            query=query,
            documents=fused_documents,
            diagnostics=diagnostics
        )
    def retrieve(self,query:str,top_k:int|None=None,source:str|None=None)->list[RetrievedDocument]:
        result=self.retrieve_with_diagnostics(
            query=query,
            top_k=top_k,
            source=source
        )
        return result.documents
