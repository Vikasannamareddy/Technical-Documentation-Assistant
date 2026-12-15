from dataclasses import dataclass,field
from statistics import mean
from time import perf_counter
from app.evaluation.dataset import EvaluationQuery
from app.evaluation.metrics import hit_rate_at_k,mean_precision_at_k,mean_reciprocal_rank,percentile
from app.retrieval.retrieved_document import RetrievedDocument
from app.vector_store.qdrant_store import QdrantVectorStore
@dataclass
class QueryEvaluationResult:
    query_id:str
    query:str
    framework:str
    expected_topic:str
    answerable:bool
    relevance:list[bool]
    scores:list[float]
    sources:list[str]
    chunk_ids:list[str]
    content_previews:list[str]
    latency:float
@dataclass
class CollectionEvaluationResult:
    collection_name:str
    total_points:int
    total_queries:int
    answerable_queries:int
    out_of_domain_queries:int
    hit_rate_at_1:float
    hit_rate_at_3:float
    hit_rate_at_5:float
    mrr_at_5:float
    precision_at_5:float
    average_top_score:float
    average_ood_score:float
    average_latency:float
    p95_latency:float
    results:list[QueryEvaluationResult]=field(default_factory=list)
def is_relevant(query:EvaluationQuery,document:RetrievedDocument)->bool:
    if not query.answerable:
        return False
    content=document.page_content.lower()
    framework=document.metadata.get("framework")
    if not framework:
        source=str(document.metadata.get("source",""))
        if "docs.python.org" in source:
            framework="python"
        elif "fastapi.tiangolo.com" in source:
            framework="fastapi"
    if framework!=query.framework:
        return False
    if not query.keyword_groups:
        return False
    return all(any(keyword.lower() in content for keyword in group) for group in query.keyword_groups)
class RetrievalEvaluator:
    def __init__(self,vector_store:QdrantVectorStore):
        self.vector_store=vector_store
    def evaluate_query(self,query:EvaluationQuery,query_vector:list[float])->QueryEvaluationResult:
        start_time=perf_counter()
        documents=self.vector_store.search(
            query_vector=query_vector,
            top_k=5
        )
        latency=perf_counter()-start_time
        return QueryEvaluationResult(
            query_id=query.query_id,
            query=query.query,
            framework=query.framework,
            expected_topic=query.expected_topic,
            answerable=query.answerable,
            relevance=[is_relevant(query,document) for document in documents],
            scores=[document.score for document in documents],
            sources=[str(document.metadata.get("source","")) for document in documents],
            chunk_ids=[document.chunk_id for document in documents],
            content_previews=[document.page_content[:500] for document in documents],
            latency=latency
        )
    def evaluate(self,queries:list[EvaluationQuery],query_vectors:dict[str,list[float]])->CollectionEvaluationResult:
        if not queries:
            raise ValueError("Evaluation dataset cannot be empty")
        self.vector_store.validate_collection()
        results=[]
        for query in queries:
            result=self.evaluate_query(query,query_vectors[query.query_id])
            results.append(result)
            print(f"{query.query_id} | Relevant: {sum(result.relevance)}/{len(result.relevance)} | Latency: {result.latency*1000:.2f}ms")
        answerable_results=[result for result in results if result.answerable]
        ood_results=[result for result in results if not result.answerable]
        relevance_lists=[result.relevance for result in answerable_results]
        top_scores=[result.scores[0] for result in answerable_results if result.scores]
        ood_scores=[result.scores[0] for result in ood_results if result.scores]
        latencies=[result.latency for result in results]
        return CollectionEvaluationResult(
            collection_name=self.vector_store.collection_name,
            total_points=self.vector_store.count_points(),
            total_queries=len(results),
            answerable_queries=len(answerable_results),
            out_of_domain_queries=len(ood_results),
            hit_rate_at_1=hit_rate_at_k(relevance_lists,1),
            hit_rate_at_3=hit_rate_at_k(relevance_lists,3),
            hit_rate_at_5=hit_rate_at_k(relevance_lists,5),
            mrr_at_5=mean_reciprocal_rank(relevance_lists,5),
            precision_at_5=mean_precision_at_k(relevance_lists,5),
            average_top_score=mean(top_scores) if top_scores else 0.0,
            average_ood_score=mean(ood_scores) if ood_scores else 0.0,
            average_latency=mean(latencies),
            p95_latency=percentile(latencies,95),
            results=results
        )
