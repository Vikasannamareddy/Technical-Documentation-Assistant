
from dataclasses import dataclass,field
from app.evaluation.advanced_metrics import RankingMetrics
@dataclass
class QueryBenchmarkResult:
    query_id:str
    query:str
    framework:str
    answerable:bool
    evaluation_status:str
    retrieved_ids:list[str]
    retrieved_scores:list[float]
    retrieved_sources:list[str]
    relevance_grades:list[int|None]
    embedding_latency_ms:float
    search_latency_ms:float
    total_latency_ms:float
    metrics:dict[int,RankingMetrics]=field(default_factory=dict)
    known_relevant_count:int=0
    annotated_candidate_count:int=0
    total_candidate_count:int=0
    annotation_complete:bool=False
@dataclass
class BenchmarkResult:
    retriever_name:str
    collection_name:str
    collection_fingerprint:str
    embedding_model:str
    total_points:int
    evaluated_at:str
    k_values:list[int]
    total_queries:int
    answerable_queries:int
    out_of_domain_queries:int
    evaluated_queries:int
    excluded_queries:int
    aggregate_metrics:dict[int,dict]
    latency_metrics:dict
    out_of_domain_metrics:dict
    annotation_metrics:dict
    results:list[QueryBenchmarkResult]=field(default_factory=list)
