from dataclasses import asdict
from math import isfinite
from statistics import mean,median
from time import perf_counter
from app.evaluation.advanced_metrics import calculate_ranking_metrics,aggregate_ranking_metrics
class ComparativeEvaluator:
    def __init__(self,retrievers:dict,k_values:list[int]|None=None,allow_partial:bool=False):
        if not isinstance(retrievers,dict) or not retrievers:
            raise ValueError("At least one retriever is required")
        for name,retriever in retrievers.items():
            if not isinstance(name,str) or not name.strip():
                raise ValueError("Invalid retriever name")
            if not callable(getattr(retriever,"retrieve",None)):
                raise TypeError(f"Invalid retriever: {name}")
        if k_values is None:
            k_values=[1,3,5,10]
        if not k_values or any(type(k) is not int or k<=0 for k in k_values):
            raise ValueError("K values must be positive integers")
        self.retrievers=retrievers
        self.k_values=sorted(set(k_values))
        self.max_k=max(self.k_values)
        self.allow_partial=allow_partial
    @staticmethod
    def percentile(values:list[float],percentile:float)->float:
        if not values:
            raise ValueError("Cannot calculate percentile of empty values")
        if not 0<=percentile<=100:
            raise ValueError("Percentile must be between 0 and 100")
        ordered=sorted(values)
        position=(len(ordered)-1)*percentile/100
        lower=int(position)
        upper=min(lower+1,len(ordered)-1)
        fraction=position-lower
        return ordered[lower]+fraction*(ordered[upper]-ordered[lower])
    def calculate_latency_statistics(self,latencies:list[float])->dict:
        if not latencies:
            return {}
        return {
            "mean_ms":mean(latencies),
            "median_ms":median(latencies),
            "p95_ms":self.percentile(latencies,95),
            "min_ms":min(latencies),
            "max_ms":max(latencies),
            "sample_count":len(latencies)
        }
    @staticmethod
    def get_annotation_status(query_entry:dict,ground_truth)->dict:
        candidate_ids={
            candidate["chunk_id"]
            for candidate in query_entry["candidates"]
        }
        relevance_map={}
        if ground_truth is not None:
            if ground_truth.query!=query_entry["query"]:
                raise ValueError("Ground truth query mismatch")
            if ground_truth.answerable!=query_entry["answerable"]:
                raise ValueError("Ground truth answerability mismatch")
            relevance_map=ground_truth.get_relevance_map()
        if not set(relevance_map).issubset(candidate_ids):
            raise ValueError("Annotation contains unknown candidate IDs")
        known_relevant_count=sum(
            grade>=2
            for grade in relevance_map.values()
        )
        annotation_complete=bool(candidate_ids) and candidate_ids.issubset(relevance_map)
        return {
            "relevance_map":relevance_map,
            "candidate_count":len(candidate_ids),
            "annotated_count":len(relevance_map),
            "annotation_complete":annotation_complete,
            "known_relevant_count":known_relevant_count
        }
    def validate_retrieved_documents(self,documents:list)->None:
        if not isinstance(documents,list):
            raise TypeError("Retriever must return a list")
        if len(documents)>self.max_k:
            raise ValueError("Retriever returned more than requested K")
        seen_ids=set()
        for document in documents:
            if not isinstance(document.chunk_id,str) or not document.chunk_id.strip():
                raise ValueError("Invalid retrieved chunk ID")
            if document.chunk_id in seen_ids:
                raise ValueError("Duplicate retrieved chunk ID")
            if not isfinite(document.score):
                raise ValueError("Non-finite retrieval score")
            seen_ids.add(document.chunk_id)
    def execute_retriever(self,name:str,query:str)->dict:
        retriever=self.retrievers[name]
        start=perf_counter()
        documents=retriever.retrieve(
            query=query,
            top_k=self.max_k
        )
        latency_ms=(perf_counter()-start)*1000
        self.validate_retrieved_documents(documents)
        return {
            "retrieved_ids":[
                document.chunk_id
                for document in documents
            ],
            "retrieved_scores":[
                document.score
                for document in documents
            ],
            "retrieved_sources":[
                document.metadata.get("source")
                for document in documents
            ],
            "retrieved_count":len(documents),
            "latency_ms":latency_ms
        }
    def evaluate_query(self,query_entry:dict,ground_truth,execution_order:list[str])->dict:
        annotation_status=self.get_annotation_status(
            query_entry,
            ground_truth
        )
        relevance_map=annotation_status["relevance_map"]
        answerable=query_entry["answerable"]
        if answerable and annotation_status["known_relevant_count"]==0:
            evaluation_status="no_known_relevant"
        elif not annotation_status["annotation_complete"]:
            evaluation_status="incomplete_annotations"
        else:
            evaluation_status="evaluated"
        if not self.allow_partial:
            if not annotation_status["annotation_complete"]:
                raise ValueError(
                    f"Incomplete annotations: {query_entry['query_id']}"
                )
            if answerable and annotation_status["known_relevant_count"]==0:
                raise ValueError(
                    f"No known relevant documents: {query_entry['query_id']}"
                )
        method_results={}
        for name in execution_order:
            result=self.execute_retriever(
                name=name,
                query=query_entry["query"]
            )
            retrieved_ids=result["retrieved_ids"]
            unjudged_ids=[
                chunk_id
                for chunk_id in retrieved_ids
                if chunk_id not in relevance_map
            ]
            if unjudged_ids and not self.allow_partial:
                raise ValueError(
                    f"Unjudged retrieved documents: {query_entry['query_id']} {name}"
                )
            result["unjudged_ids"]=unjudged_ids
            result["relevance_grades"]=[
                relevance_map.get(chunk_id)
                for chunk_id in retrieved_ids
            ]
            result["metrics"]={}
            result["out_of_domain_metrics"]={}
            method_results[name]=result
        has_unjudged=any(
            result["unjudged_ids"]
            for result in method_results.values()
        )
        eligible=answerable and annotation_status["known_relevant_count"]>0
        if eligible:
            if not annotation_status["annotation_complete"] or has_unjudged:
                evaluation_status="evaluated_partial"
            else:
                evaluation_status="evaluated"
        elif not answerable:
            evaluation_status="out_of_domain"
        for name,result in method_results.items():
            if eligible:
                for k in self.k_values:
                    metrics=calculate_ranking_metrics(
                        result["retrieved_ids"],
                        relevance_map,
                        k
                    )
                    result["metrics"][k]=asdict(metrics)
            if not answerable:
                for k in self.k_values:
                    grades=result["relevance_grades"][:k]
                    result["out_of_domain_metrics"][k]={
                        "retrieved_count":len(grades),
                        "irrelevant_count":sum(
                            grade is not None and grade<2
                            for grade in grades
                        ),
                        "relevant_count":sum(
                            grade is not None and grade>=2
                            for grade in grades
                        ),
                        "unjudged_count":sum(
                            grade is None
                            for grade in grades
                        ),
                        "has_retrieved_documents":bool(grades)
                    }
        return {
            "query_id":query_entry["query_id"],
            "query":query_entry["query"],
            "answerable":answerable,
            "evaluation_status":evaluation_status,
            "eligible_for_ranking_metrics":eligible,
            "annotation_complete":annotation_status["annotation_complete"],
            "known_relevant_count":annotation_status["known_relevant_count"],
            "candidate_count":annotation_status["candidate_count"],
            "annotated_count":annotation_status["annotated_count"],
            "execution_order":execution_order,
            "methods":method_results
        }
    def aggregate_method_metrics(self,results:list[dict],method:str)->dict:
        from app.evaluation.advanced_metrics import RankingMetrics
        aggregate={}
        for k in self.k_values:
            ranking_metrics=[
                RankingMetrics(**result["methods"][method]["metrics"][k])
                for result in results
                if result["eligible_for_ranking_metrics"]
            ]
            aggregate[k]=aggregate_ranking_metrics(
                ranking_metrics
            ) if ranking_metrics else None
        return aggregate
    def aggregate_out_of_domain(self,results:list[dict],method:str)->dict:
        out_of_domain=[
            result
            for result in results
            if not result["answerable"]
        ]
        if not out_of_domain:
            return {}
        aggregate={}
        for k in self.k_values:
            entries=[
                result["methods"][method]["out_of_domain_metrics"][k]
                for result in out_of_domain
            ]
            retrieved_count=sum(
                entry["retrieved_count"]
                for entry in entries
            )
            irrelevant_count=sum(
                entry["irrelevant_count"]
                for entry in entries
            )
            relevant_count=sum(
                entry["relevant_count"]
                for entry in entries
            )
            unjudged_count=sum(
                entry["unjudged_count"]
                for entry in entries
            )
            aggregate[k]={
                "query_count":len(entries),
                "nonempty_retrieval_rate":mean(
                    entry["has_retrieved_documents"]
                    for entry in entries
                ),
                "retrieved_count":retrieved_count,
                "irrelevant_count":irrelevant_count,
                "relevant_count":relevant_count,
                "unjudged_count":unjudged_count,
                "judgment_coverage":(
                    (retrieved_count-unjudged_count)/retrieved_count
                    if retrieved_count else None
                ),
                "mean_irrelevant_count":irrelevant_count/len(entries)
            }
        return aggregate
    def evaluate(self,queries:list[dict],ground_truth:list)->dict:
        if not queries:
            raise ValueError("Evaluation queries cannot be empty")
        query_ids=[
            query["query_id"]
            for query in queries
        ]
        if len(query_ids)!=len(set(query_ids)):
            raise ValueError("Duplicate evaluation query IDs")
        ground_truth_map={
            entry.query_id:entry
            for entry in ground_truth
        }
        if len(ground_truth_map)!=len(ground_truth):
            raise ValueError("Duplicate ground truth query IDs")
        if not set(ground_truth_map).issubset(query_ids):
            raise ValueError("Unknown ground truth query IDs")
        methods=list(self.retrievers)
        results=[]
        for index,query_entry in enumerate(queries):
            offset=index%len(methods)
            execution_order=methods[offset:]+methods[:offset]
            print(
                f"[{index+1}/{len(queries)}] "
                f"{query_entry['query_id']}: {query_entry['query']}"
            )
            result=self.evaluate_query(
                query_entry=query_entry,
                ground_truth=ground_truth_map.get(
                    query_entry["query_id"]
                ),
                execution_order=execution_order
            )
            results.append(result)
        method_summaries={}
        for method in methods:
            latencies=[
                result["methods"][method]["latency_ms"]
                for result in results
            ]
            method_summaries[method]={
                "aggregate_metrics":self.aggregate_method_metrics(
                    results,
                    method
                ),
                "latency_metrics":self.calculate_latency_statistics(
                    latencies
                ),
                "out_of_domain_metrics":self.aggregate_out_of_domain(
                    results,
                    method
                )
            }
        total_candidates=sum(
            result["candidate_count"]
            for result in results
        )
        total_annotations=sum(
            result["annotated_count"]
            for result in results
        )
        evaluated_queries=sum(
            result["eligible_for_ranking_metrics"]
            for result in results
        )
        answerable_queries=sum(
            result["answerable"]
            for result in results
        )
        complete_annotations=all(
            result["annotation_complete"]
            for result in results
        )
        all_retrieved_judged=all(
            not method_result["unjudged_ids"]
            for result in results
            for method_result in result["methods"].values()
        )
        preliminary=(
            not complete_annotations
            or not all_retrieved_judged
            or evaluated_queries!=answerable_queries
        )
        return {
            "benchmark_status":"preliminary" if preliminary else "complete",
            "k_values":self.k_values,
            "retriever_names":methods,
            "total_queries":len(results),
            "answerable_queries":answerable_queries,
            "out_of_domain_queries":len(results)-answerable_queries,
            "evaluated_queries":evaluated_queries,
            "excluded_answerable_queries":answerable_queries-evaluated_queries,
            "annotation_metrics":{
                "total_candidates":total_candidates,
                "total_annotations":total_annotations,
                "annotation_progress":(
                    total_annotations/total_candidates
                    if total_candidates else 0.0
                ),
                "complete_queries":sum(
                    result["annotation_complete"]
                    for result in results
                ),
                "all_retrieved_documents_judged":all_retrieved_judged
            },
            "methods":method_summaries,
            "results":results
        }
