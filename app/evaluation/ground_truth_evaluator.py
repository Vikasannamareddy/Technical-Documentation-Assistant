
from datetime import datetime,timezone
from statistics import mean
from time import perf_counter
from app.embeddings.embedder import LocalEmbedder
from app.vector_store.qdrant_store import QdrantVectorStore
from app.evaluation.dataset import EvaluationQuery
from app.evaluation.ground_truth import QueryGroundTruth
from app.evaluation.advanced_metrics import calculate_ranking_metrics,aggregate_ranking_metrics
from app.evaluation.metrics import percentile
from app.evaluation.benchmark_result import QueryBenchmarkResult,BenchmarkResult
class GroundTruthEvaluator:
    def __init__(self,embedder:LocalEmbedder,vector_store:QdrantVectorStore,collection_fingerprint:str,k_values:list[int]|None=None,allow_partial:bool=False):
        self.embedder=embedder
        self.vector_store=vector_store
        self.collection_fingerprint=collection_fingerprint
        self.k_values=sorted(set(k_values if k_values is not None else [1,3,5,10]))
        self.allow_partial=allow_partial
        if not self.k_values or any(type(k) is not int or k<=0 for k in self.k_values):
            raise ValueError("K values must be positive integers")
        if embedder.dimensions!=vector_store.dimensions:
            raise ValueError("Embedding dimension mismatch")
        if embedder.model_name!=vector_store.embedding_model:
            raise ValueError("Embedding model mismatch")
        self.max_k=max(self.k_values)
    def _get_annotation_status(self,query:EvaluationQuery,ground_truth:QueryGroundTruth|None,candidate_ids:set[str])->tuple[str,int,bool]:
        if ground_truth is not None:
            if ground_truth.query!=query.query or ground_truth.answerable!=query.answerable:
                raise ValueError(f"Ground truth query mismatch: {query.query_id}")
        relevance_map=ground_truth.get_relevance_map() if ground_truth else {}
        annotated_count=len(candidate_ids.intersection(relevance_map))
        complete=bool(candidate_ids) and candidate_ids.issubset(relevance_map)
        if not query.answerable:
            return "out_of_domain",annotated_count,complete
        if not relevance_map:
            return "missing_annotations",annotated_count,complete
        if not complete and not self.allow_partial:
            return "incomplete_annotations",annotated_count,complete
        known_relevant=sum(grade>=2 for grade in relevance_map.values())
        if known_relevant==0:
            return "no_known_relevant_chunks",annotated_count,complete
        if not complete:
            return "evaluated_partial",annotated_count,complete
        return "evaluated",annotated_count,complete
    def evaluate_query(self,query:EvaluationQuery,ground_truth:QueryGroundTruth|None,candidate_ids:set[str])->QueryBenchmarkResult:
        status,annotated_count,complete=self._get_annotation_status(query,ground_truth,candidate_ids)
        relevance_map=ground_truth.get_relevance_map() if ground_truth else {}
        total_start=perf_counter()
        embedding_start=perf_counter()
        query_vector=self.embedder.embed_text(query.query)
        embedding_latency=(perf_counter()-embedding_start)*1000
        search_start=perf_counter()
        documents=self.vector_store.search(
            query_vector=query_vector,
            top_k=self.max_k
        )
        search_latency=(perf_counter()-search_start)*1000
        total_latency=(perf_counter()-total_start)*1000
        retrieved_ids=[document.chunk_id for document in documents]
        retrieved_scores=[document.score for document in documents]
        retrieved_sources=[document.metadata.get("source","") for document in documents]
        relevance_grades=[relevance_map.get(chunk_id) for chunk_id in retrieved_ids]
        metrics={}
        if status in ("evaluated","evaluated_partial"):
            for k in self.k_values:
                metrics[k]=calculate_ranking_metrics(
                    retrieved_ids=retrieved_ids,
                    relevance_map=relevance_map,
                    k=k,
                    min_grade=2
                )
        return QueryBenchmarkResult(
            query_id=query.query_id,
            query=query.query,
            framework=query.framework,
            answerable=query.answerable,
            evaluation_status=status,
            retrieved_ids=retrieved_ids,
            retrieved_scores=retrieved_scores,
            retrieved_sources=retrieved_sources,
            relevance_grades=relevance_grades,
            embedding_latency_ms=embedding_latency,
            search_latency_ms=search_latency,
            total_latency_ms=total_latency,
            metrics=metrics,
            known_relevant_count=sum(grade>=2 for grade in relevance_map.values()),
            annotated_candidate_count=annotated_count,
            total_candidate_count=len(candidate_ids),
            annotation_complete=complete
        )
    def _calculate_latency_metrics(self,results:list[QueryBenchmarkResult])->dict:
        embedding_latencies=[result.embedding_latency_ms for result in results]
        search_latencies=[result.search_latency_ms for result in results]
        total_latencies=[result.total_latency_ms for result in results]
        return {
            "sample_count":len(results),
            "average_embedding_latency_ms":mean(embedding_latencies),
            "p95_embedding_latency_ms":percentile(embedding_latencies,95),
            "average_search_latency_ms":mean(search_latencies),
            "p95_search_latency_ms":percentile(search_latencies,95),
            "average_total_latency_ms":mean(total_latencies),
            "p95_total_latency_ms":percentile(total_latencies,95),
            "minimum_total_latency_ms":min(total_latencies),
            "maximum_total_latency_ms":max(total_latencies)
        }
    def _calculate_ood_metrics(self,results:list[QueryBenchmarkResult])->dict:
        technical_results=[result for result in results if result.answerable]
        ood_results=[result for result in results if not result.answerable]
        technical_scores=[result.retrieved_scores[0] for result in technical_results if result.retrieved_scores]
        ood_scores=[result.retrieved_scores[0] for result in ood_results if result.retrieved_scores]
        threshold_results=[]
        for threshold in [0.2,0.3,0.4,0.5,0.6,0.7]:
            technical_accepted=sum(
                bool(result.retrieved_scores) and result.retrieved_scores[0]>=threshold
                for result in technical_results
            )
            ood_accepted=sum(
                bool(result.retrieved_scores) and result.retrieved_scores[0]>=threshold
                for result in ood_results
            )
            technical_acceptance=technical_accepted/len(technical_results) if technical_results else None
            false_acceptance=ood_accepted/len(ood_results) if ood_results else None
            threshold_results.append({
                "threshold":threshold,
                "technical_acceptance_rate":technical_acceptance,
                "ood_false_acceptance_rate":false_acceptance,
                "ood_rejection_rate":1-false_acceptance if false_acceptance is not None else None
            })
        return {
            "technical_query_count":len(technical_results),
            "ood_query_count":len(ood_results),
            "technical_score_count":len(technical_scores),
            "ood_score_count":len(ood_scores),
            "average_technical_top_score":mean(technical_scores) if technical_scores else None,
            "average_ood_top_score":mean(ood_scores) if ood_scores else None,
            "threshold_analysis":threshold_results
        }
    def _calculate_annotation_metrics(self,results:list[QueryBenchmarkResult])->dict:
        total_candidates=sum(result.total_candidate_count for result in results)
        annotated_candidates=sum(result.annotated_candidate_count for result in results)
        technical_results=[result for result in results if result.answerable]
        return {
            "total_candidates":total_candidates,
            "annotated_candidates":annotated_candidates,
            "annotation_progress":annotated_candidates/total_candidates if total_candidates else 0.0,
            "fully_annotated_queries":sum(result.annotation_complete for result in results),
            "fully_annotated_technical_queries":sum(result.annotation_complete for result in technical_results),
            "partially_evaluated_queries":sum(result.evaluation_status=="evaluated_partial" for result in results),
            "missing_annotation_queries":[result.query_id for result in technical_results if result.evaluation_status=="missing_annotations"],
            "incomplete_annotation_queries":[result.query_id for result in technical_results if result.evaluation_status=="incomplete_annotations"],
            "no_known_relevant_queries":[result.query_id for result in technical_results if result.evaluation_status=="no_known_relevant_chunks"]
        }
    def evaluate(self,queries:list[EvaluationQuery],ground_truth:list[QueryGroundTruth],candidate_pool:dict[str,set[str]])->BenchmarkResult:
        if not queries:
            raise ValueError("Evaluation queries cannot be empty")
        query_ids=[query.query_id for query in queries]
        if len(query_ids)!=len(set(query_ids)):
            raise ValueError("Duplicate evaluation query IDs")
        annotations={item.query_id:item for item in ground_truth}
        results=[]
        for query in queries:
            result=self.evaluate_query(
                query=query,
                ground_truth=annotations.get(query.query_id),
                candidate_ids=candidate_pool.get(query.query_id,set())
            )
            results.append(result)
            print(f"{query.query_id} | {result.evaluation_status} | Retrieved: {len(result.retrieved_ids)} | Latency: {result.total_latency_ms:.2f} ms")
        evaluated=[result for result in results if result.evaluation_status in ("evaluated","evaluated_partial")]
        answerable=[result for result in results if result.answerable]
        aggregate_metrics={}
        if evaluated:
            for k in self.k_values:
                aggregate_metrics[k]=aggregate_ranking_metrics([
                    result.metrics[k]
                    for result in evaluated
                ])
        return BenchmarkResult(
            retriever_name="semantic",
            collection_name=self.vector_store.collection_name,
            collection_fingerprint=self.collection_fingerprint,
            embedding_model=self.embedder.model_name,
            total_points=self.vector_store.count_points(),
            evaluated_at=datetime.now(timezone.utc).isoformat(),
            k_values=self.k_values,
            total_queries=len(results),
            answerable_queries=len(answerable),
            out_of_domain_queries=len(results)-len(answerable),
            evaluated_queries=len(evaluated),
            excluded_queries=len(answerable)-len(evaluated),
            aggregate_metrics=aggregate_metrics,
            latency_metrics=self._calculate_latency_metrics(results),
            out_of_domain_metrics=self._calculate_ood_metrics(results),
            annotation_metrics=self._calculate_annotation_metrics(results),
            results=results
        )
