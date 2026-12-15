
import argparse
import json
import os
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path
from app.core.config import get_settings
from app.embeddings.embedder import LocalEmbedder
from app.vector_store.qdrant_store import QdrantVectorStore
from app.evaluation.dataset import get_evaluation_queries
from app.evaluation.annotation_store import AnnotationStore
from app.evaluation.candidate_pool import get_collection_fingerprint
from app.evaluation.ground_truth_evaluator import GroundTruthEvaluator
def parse_arguments():
    parser=argparse.ArgumentParser(description="Run ground truth retrieval benchmark")
    parser.add_argument("--collection",default="technical_documentation_v2")
    parser.add_argument("--candidates",default="data/evaluation/candidates.json")
    parser.add_argument("--ground-truth",default="data/evaluation/ground_truth.json")
    parser.add_argument("--k",nargs="+",type=int,default=[1,3,5,10])
    parser.add_argument("--allow-partial",action="store_true")
    return parser.parse_args()
def load_candidate_pool(path:str,collection_name:str,fingerprint:str,queries:list)->dict[str,set[str]]:
    with Path(path).open("r",encoding="utf-8") as file:
        payload=json.load(file)
    if payload.get("schema_version")!=1:
        raise ValueError("Unsupported candidate schema")
    if payload.get("collection_name")!=collection_name:
        raise ValueError("Candidate collection mismatch")
    if payload.get("collection_fingerprint")!=fingerprint:
        raise ValueError("Candidate collection fingerprint mismatch")
    expected_queries={query.query_id:query for query in queries}
    candidate_pool={}
    for item in payload["queries"]:
        query_id=item["query_id"]
        if query_id in candidate_pool:
            raise ValueError(f"Duplicate candidate query ID: {query_id}")
        expected=expected_queries.get(query_id)
        if expected is None:
            raise ValueError(f"Unknown candidate query ID: {query_id}")
        if item["query"]!=expected.query or item["answerable"]!=expected.answerable:
            raise ValueError(f"Candidate query mismatch: {query_id}")
        chunk_ids=[candidate["chunk_id"] for candidate in item["candidates"]]
        if len(chunk_ids)!=len(set(chunk_ids)):
            raise ValueError(f"Duplicate candidate chunk IDs: {query_id}")
        candidate_pool[query_id]=set(chunk_ids)
    if set(candidate_pool)!=set(expected_queries):
        raise ValueError("Candidate dataset does not match evaluation dataset")
    return candidate_pool
def validate_annotations(ground_truth:list,queries:list,candidate_pool:dict[str,set[str]])->None:
    expected_queries={query.query_id:query for query in queries}
    for annotation in ground_truth:
        expected=expected_queries.get(annotation.query_id)
        if expected is None:
            raise ValueError(f"Unknown annotation query: {annotation.query_id}")
        if annotation.query!=expected.query or annotation.answerable!=expected.answerable:
            raise ValueError(f"Annotation query mismatch: {annotation.query_id}")
        annotation_ids=set(annotation.get_relevance_map())
        if not annotation_ids.issubset(candidate_pool[annotation.query_id]):
            raise ValueError(f"Annotations outside current candidate pool: {annotation.query_id}")
def format_value(value)->str:
    return f"{value:.4f}" if value is not None else "N/A"
def print_report(report)->None:
    print("\n"+"="*100)
    print("GROUND TRUTH RETRIEVAL BENCHMARK")
    print("="*100)
    print(f"Retriever: {report.retriever_name}")
    print(f"Collection: {report.collection_name}")
    print(f"Collection points: {report.total_points}")
    print(f"Total queries: {report.total_queries}")
    print(f"Answerable queries: {report.answerable_queries}")
    print(f"Out-of-domain queries: {report.out_of_domain_queries}")
    print(f"Evaluated technical queries: {report.evaluated_queries}")
    print(f"Excluded technical queries: {report.excluded_queries}")
    if report.excluded_queries>0 or report.annotation_metrics["partially_evaluated_queries"]>0:
        print("WARNING: Preliminary benchmark. Annotation coverage is incomplete or some queries are ineligible.")
    print("\nRANKING METRICS")
    print("-"*100)
    if not report.aggregate_metrics:
        print("No eligible annotated queries. Complete annotation first.")
    else:
        print(f"{'K':<5}{'Hit Rate':<12}{'Precision':<12}{'Recall':<12}{'MRR':<12}{'nDCG':<12}{'MAP':<12}{'Coverage':<12}")
        for k,metrics in report.aggregate_metrics.items():
            print(
                f"{k:<5}"
                f"{metrics['hit_rate']:<12.4f}"
                f"{metrics['mean_precision']:<12.4f}"
                f"{metrics['mean_recall']:<12.4f}"
                f"{metrics['mrr']:<12.4f}"
                f"{metrics['mean_ndcg']:<12.4f}"
                f"{metrics['map']:<12.4f}"
                f"{metrics['mean_judgment_coverage']:<12.4f}"
            )
    print("\nLATENCY METRICS")
    print("-"*100)
    for key,value in report.latency_metrics.items():
        print(f"{key}: {format_value(value)}")
    print("\nANNOTATION METRICS")
    print("-"*100)
    for key,value in report.annotation_metrics.items():
        if isinstance(value,float):
            print(f"{key}: {value*100:.2f}%")
        else:
            print(f"{key}: {value}")
    print("\nOUT-OF-DOMAIN ANALYSIS")
    print("-"*100)
    ood=report.out_of_domain_metrics
    print(f"Average technical top score: {format_value(ood['average_technical_top_score'])}")
    print(f"Average OOD top score: {format_value(ood['average_ood_top_score'])}")
    print(f"{'Threshold':<12}{'Technical acceptance':<25}{'OOD false acceptance':<25}{'OOD rejection':<20}")
    for item in ood["threshold_analysis"]:
        print(
            f"{item['threshold']:<12.2f}"
            f"{format_value(item['technical_acceptance_rate']):<25}"
            f"{format_value(item['ood_false_acceptance_rate']):<25}"
            f"{format_value(item['ood_rejection_rate']):<20}"
        )
def save_report(report)->Path:
    output_dir=Path("data/processed/reports")
    output_dir.mkdir(parents=True,exist_ok=True)
    timestamp=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output_path=output_dir/f"benchmark_semantic_{timestamp}.json"
    temporary_path=output_path.with_suffix(".tmp")
    payload=asdict(report)
    payload["schema_version"]=1
    payload["evaluation_method"]="pooled_human_relevance"
    payload["binary_relevance_threshold"]=2
    payload["unjudged_policy"]="zero_gain"
    payload["precision_denominator"]="fixed_k"
    payload["coverage_denominator"]="fixed_k"
    payload["ap_normalization"]="min_known_relevant_and_k"
    payload["latency_unit"]="milliseconds"
    payload["latency_scope"]="warm_model_top_max_k_retrieval"
    with temporary_path.open("w",encoding="utf-8") as file:
        json.dump(payload,file,indent=4,ensure_ascii=False)
    temporary_path.replace(output_path)
    return output_path
def main():
    args=parse_arguments()
    if not args.k or any(k<=0 for k in args.k):
        raise ValueError("K values must be positive")
    original_collection=os.environ.get("QDRANT_COLLECTION_NAME")
    os.environ["QDRANT_COLLECTION_NAME"]=args.collection
    get_settings.cache_clear()
    store=None
    try:
        store=QdrantVectorStore()
        store.validate_collection()
        if store.count_points()==0:
            raise ValueError("Collection is empty")
        fingerprint=get_collection_fingerprint(store)
        queries=get_evaluation_queries()
        candidate_pool=load_candidate_pool(
            path=args.candidates,
            collection_name=store.collection_name,
            fingerprint=fingerprint,
            queries=queries
        )
        annotation_store=AnnotationStore(
            path=args.ground_truth,
            collection_name=store.collection_name,
            collection_fingerprint=fingerprint
        )
        ground_truth=annotation_store.load()
        validate_annotations(ground_truth,queries,candidate_pool)
        embedder=LocalEmbedder()
        evaluator=GroundTruthEvaluator(
            embedder=embedder,
            vector_store=store,
            collection_fingerprint=fingerprint,
            k_values=args.k,
            allow_partial=args.allow_partial
        )
        print("Warming up embedding model and vector store...")
        warmup_vector=embedder.embed_text(queries[0].query)
        store.search(query_vector=warmup_vector,top_k=max(args.k))
        print("Warmup completed.")
        report=evaluator.evaluate(
            queries=queries,
            ground_truth=ground_truth,
            candidate_pool=candidate_pool
        )
        if get_collection_fingerprint(store)!=fingerprint:
            raise RuntimeError("Collection changed during benchmark")
        print_report(report)
        output_path=save_report(report)
        print(f"\nBenchmark report saved: {output_path}")
    finally:
        if store is not None:
            store.close()
        if original_collection is None:
            os.environ.pop("QDRANT_COLLECTION_NAME",None)
        else:
            os.environ["QDRANT_COLLECTION_NAME"]=original_collection
        get_settings.cache_clear()
if __name__=="__main__":
    main()
