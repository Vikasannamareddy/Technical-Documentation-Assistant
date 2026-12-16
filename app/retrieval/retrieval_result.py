from dataclasses import dataclass
from app.retrieval.retrieved_document import RetrievedDocument
@dataclass(frozen=True)
class RetrievalDiagnostics:
    semantic_latency_ms:float
    bm25_latency_ms:float
    fusion_latency_ms:float
    total_latency_ms:float
    semantic_count:int
    bm25_count:int
    overlap_count:int
    unique_candidate_count:int
    final_count:int
    semantic_top_k:int
    bm25_top_k:int
    final_top_k:int
    semantic_weight:float
    bm25_weight:float
    rrf_k:int
    fallback_enabled:bool=False
    fallback_used:bool=False
    failed_methods:tuple[str,...]=()
    effective_semantic_weight:float=0.5
    effective_bm25_weight:float=0.5
    semantic_status:str="success"
    bm25_status:str="success"
@dataclass
class HybridRetrievalResult:
    query:str
    documents:list[RetrievedDocument]
    diagnostics:RetrievalDiagnostics