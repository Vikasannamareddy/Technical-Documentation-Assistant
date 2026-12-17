from dataclasses import dataclass
from app.retrieval.retrieved_document import RetrievedDocument
from app.retrieval.retrieval_result import RetrievalDiagnostics
from app.retrieval.reranking_result import RerankingDiagnostics
@dataclass(frozen=True)
class RerankedRetrievalDiagnostics:
    reranking_enabled:bool
    reranking_applied:bool
    fallback_enabled:bool
    fallback_used:bool
    reranking_status:str
    candidate_top_k:int
    requested_top_k:int
    candidate_count:int
    final_count:int
    hybrid_latency_ms:float
    reranking_latency_ms:float
    total_latency_ms:float
    hybrid_diagnostics:RetrievalDiagnostics
    reranking_diagnostics:RerankingDiagnostics|None
    error_type:str|None=None
@dataclass(frozen=True)
class RerankedRetrievalResult:
    query:str
    documents:list[RetrievedDocument]
    candidates:list[RetrievedDocument]
    diagnostics:RerankedRetrievalDiagnostics
