from dataclasses import dataclass
from app.retrieval.retrieved_document import RetrievedDocument
@dataclass(frozen=True)
class RerankingDiagnostics:
    model_name:str
    device:str
    batch_size:int
    max_length:int
    candidate_count:int
    final_count:int
    requested_top_k:int
    token_inspection_latency_ms:float
    inference_latency_ms:float
    sorting_latency_ms:float
    total_latency_ms:float
    truncated_pair_count:int
    max_pair_tokens:int
    min_score:float|None
    max_score:float|None
    mean_score:float|None
@dataclass(frozen=True)
class RerankingResult:
    query:str
    documents:list[RetrievedDocument]
    diagnostics:RerankingDiagnostics
