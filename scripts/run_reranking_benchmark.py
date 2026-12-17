import argparse
import csv
import hashlib
import json
import os
from datetime import datetime,timezone
from pathlib import Path
from app.core.config import get_settings
from app.embeddings.embedder import LocalEmbedder
from app.vector_store.qdrant_store import QdrantVectorStore
from app.retrieval.semantic_retriever import SemanticRetriever
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.cross_encoder_reranker import CrossEncoderReranker
from app.retrieval.reranked_retriever import RerankedRetriever
from app.evaluation.candidate_pool import get_collection_fingerprint
from app.evaluation.annotation_store import AnnotationStore
from app.evaluation.paired_retrieval_evaluator import PairedRetrievalEvaluator
from scripts.expand_bm25_candidates import (
    validate_pool,
    validate_existing_annotations
)
COLLECTION_NAME="technical_documentation_v2"
CANDIDATE_DEPTH=10
SEMANTIC_TOP_K=10
BM25_TOP_K=10
SEMANTIC_WEIGHT=0.5
BM25_WEIGHT=0.5
RRF_K=60
RERANKER_MODEL="cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_DEVICE="cpu"
RERANKER_BATCH_SIZE=8
RERANKER_MAX_LENGTH=512
METHOD_NAMES=[
    "semantic",
    "bm25",
    "hybrid",
    "reranked"
]
METRIC_NAMES=[
    "hit_rate",
    "mean_precision",
    "mean_recall",
    "mrr",
    "mean_ndcg",
    "map",
    "mean_judgment_coverage"
]
def parse_args():
    parser=argparse.ArgumentParser(
        description="Compare semantic, BM25, hybrid and reranked retrieval"
    )
    parser.add_argument(
        "--candidates",
        default="data/evaluation/candidates.json"
    )
    parser.add_argument(
        "--ground-truth",
        default="data/evaluation/ground_truth.json"
    )
    parser.add_argument(
        "--k",
        nargs="+",
        type=int,
        default=[1,3,5,10]
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true"
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed/reports"
    )
    args=parser.parse_args()
    if any(k<=0 for k in args.k):
        parser.error("All K values must be positive")
    if max(args.k)>CANDIDATE_DEPTH:
        parser.error(
            f"Maximum K cannot exceed {CANDIDATE_DEPTH}"
        )
    args.k=sorted(set(args.k))
    return args
def calculate_sha256(content):
    return hashlib.sha256(content).hexdigest()
def load_json_file(path):
    path=Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )
    raw_content=path.read_bytes()
    data=json.loads(
        raw_content.decode("utf-8-sig")
    )
    return data,raw_content
def validate_candidate_depths(pool):
    required_fields=[
        "semantic_top_k",
        "bm25_top_k",
        "hybrid_top_k"
    ]
    for field in required_fields:
        value=pool.get(field)
        if type(value) is not int:
            raise ValueError(
                f"Missing or invalid candidate depth: {field}"
            )
        if value<CANDIDATE_DEPTH:
            raise ValueError(
                f"{field} must be at least {CANDIDATE_DEPTH}. "
                f"Found {value}"
            )
def validate_annotation_completeness(
    pool,
    annotations,
    allow_partial
):
    annotation_map={
        entry.query_id:entry
        for entry in annotations
    }
    incomplete_queries=[]
    no_relevant_queries=[]
    for query_entry in pool["queries"]:
        query_id=query_entry["query_id"]
        candidate_ids={
            candidate["chunk_id"]
            for candidate in query_entry["candidates"]
        }
        ground_truth=annotation_map.get(query_id)
        relevance_map=(
            ground_truth.get_relevance_map()
            if ground_truth is not None
            else {}
        )
        annotation_complete=(
            bool(candidate_ids)
            and candidate_ids.issubset(
                relevance_map.keys()
            )
        )
        known_relevant_count=sum(
            grade>=2
            for grade in relevance_map.values()
        )
        if not annotation_complete:
            incomplete_queries.append(query_id)
        if (
            query_entry["answerable"]
            and known_relevant_count==0
        ):
            no_relevant_queries.append(query_id)
    print(f"Incomplete queries: {len(incomplete_queries)}")
    print(f"Answerable queries without known relevant documents: {len(no_relevant_queries)}")
    if incomplete_queries:
        print(
            "Incomplete query IDs: "
            +", ".join(incomplete_queries)
        )
    if no_relevant_queries:
        print(
            "Queries without known relevant documents: "
            +", ".join(no_relevant_queries)
        )
    if not allow_partial:
        if incomplete_queries:
            raise ValueError(
                "Incomplete annotations: "
                +", ".join(incomplete_queries)
            )
        if no_relevant_queries:
            raise ValueError(
                "No known relevant documents: "
                +", ".join(no_relevant_queries)
            )
def initialize_retrievers(vector_store):
    print("\n"+"="*100)
    print("INITIALIZING RETRIEVAL COMPONENTS")
    print("="*100)
    embedder=LocalEmbedder()
    semantic_retriever=SemanticRetriever(
        embedder=embedder,
        vector_store=vector_store
    )
    print("Semantic retriever initialized.")
    bm25_retriever=BM25Retriever(
        vector_store=vector_store
    )
    bm25_retriever.initialize()
    print("BM25 retriever initialized.")
    hybrid_retriever=HybridRetriever.from_settings(
        semantic_retriever=semantic_retriever,
        bm25_retriever=bm25_retriever,
        semantic_top_k=SEMANTIC_TOP_K,
        bm25_top_k=BM25_TOP_K,
        default_top_k=CANDIDATE_DEPTH,
        semantic_weight=SEMANTIC_WEIGHT,
        bm25_weight=BM25_WEIGHT,
        rrf_k=RRF_K,
        enable_fallback=False
    )
    print("Hybrid retriever initialized.")
    reranker=CrossEncoderReranker(
        model_name=RERANKER_MODEL,
        device=RERANKER_DEVICE,
        batch_size=RERANKER_BATCH_SIZE,
        max_length=RERANKER_MAX_LENGTH,
        default_top_k=CANDIDATE_DEPTH
    )
    print("Cross-encoder initialized.")
    print(f"Cross-encoder model: {reranker.model_name}")
    print(f"Cross-encoder device: {reranker.device}")
    print(f"Cross-encoder batch size: {reranker.batch_size}")
    print(f"Cross-encoder max length: {reranker.max_length}")
    print(
        f"Cross-encoder initialization latency: "
        f"{reranker.initialization_latency_ms:.3f} ms"
    )
    reranked_retriever=RerankedRetriever(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        candidate_top_k=CANDIDATE_DEPTH,
        default_top_k=CANDIDATE_DEPTH,
        enable_reranking=True,
        enable_fallback=False
    )
    print("Reranked retriever initialized.")
    retrievers={
        "semantic":semantic_retriever,
        "bm25":bm25_retriever,
        "hybrid":hybrid_retriever,
        "reranked":reranked_retriever
    }
    return retrievers,reranker
def warmup_retrievers(retrievers,top_k):
    print("\n"+"="*100)
    print("WARMING UP RETRIEVAL METHODS")
    print("="*100)
    for method,retriever in retrievers.items():
        documents=retriever.retrieve(
            query="Python functions",
            top_k=top_k
        )
        print(
            f"{method:<12} | "
            f"Warm-up completed | "
            f"Documents={len(documents)}"
        )
def validate_full_depth_metrics(report):
    max_k=max(report["k_values"])
    if max_k!=CANDIDATE_DEPTH:
        print(
            "Full candidate-depth metric validation skipped "
            f"because maximum evaluation K is {max_k}"
        )
        return
    hybrid_metrics=report["methods"]["hybrid"]["aggregate_metrics"]
    reranked_metrics=report["methods"]["reranked"]["aggregate_metrics"]
    if hybrid_metrics is None or reranked_metrics is None:
        print(
            "Full-depth metric validation skipped: "
            "no eligible ranking queries"
        )
        return
    hybrid=hybrid_metrics.get(
        max_k,
        hybrid_metrics.get(str(max_k))
    )
    reranked=reranked_metrics.get(
        max_k,
        reranked_metrics.get(str(max_k))
    )
    if hybrid is None or reranked is None:
        raise ValueError(
            "Full-depth aggregate metrics are missing"
        )
    invariant_metrics=[
        "hit_rate",
        "mean_precision",
        "mean_recall",
        "mean_judgment_coverage"
    ]
    for metric in invariant_metrics:
        difference=abs(
            hybrid[metric]-reranked[metric]
        )
        if difference>1e-9:
            raise ValueError(
                f"Unexpected full-depth difference for {metric}: "
                f"Hybrid={hybrid[metric]}, "
                f"Reranked={reranked[metric]}"
            )
    print(
        f"Full-depth metric consistency passed at K={max_k}."
    )
def get_metrics_at_k(metrics,k):
    if metrics is None:
        return None
    return metrics.get(
        k,
        metrics.get(str(k))
    )
def build_configuration(settings,reranker):
    return {
        "semantic":{
            "embedding_model":settings.EMBEDDING_MODEL,
            "embedding_dimensions":settings.EMBEDDING_DIMENSIONS
        },
        "bm25":{
            "k1":settings.BM25_K1,
            "b":settings.BM25_B,
            "expand_identifiers":settings.BM25_EXPAND_IDENTIFIERS
        },
        "hybrid":{
            "semantic_top_k":SEMANTIC_TOP_K,
            "bm25_top_k":BM25_TOP_K,
            "semantic_weight":SEMANTIC_WEIGHT,
            "bm25_weight":BM25_WEIGHT,
            "rrf_k":RRF_K,
            "fallback_enabled":False
        },
        "reranked":{
            "model_name":reranker.model_name,
            "device":reranker.device,
            "batch_size":reranker.batch_size,
            "max_length":reranker.max_length,
            "candidate_top_k":CANDIDATE_DEPTH,
            "fallback_enabled":False,
            "score_type":"raw_logit",
            "candidate_method":"hybrid",
            "initialization_latency_ms":reranker.initialization_latency_ms
        }
    }
def add_report_metadata(
    report,
    args,
    settings,
    reranker,
    collection_fingerprint,
    total_points,
    candidates_raw,
    ground_truth_raw
):
    report.update({
        "schema_version":1,
        "benchmark_type":"reranking_comparative",
        "evaluation_method":"pooled_human_relevance",
        "evaluated_at":datetime.now(
            timezone.utc
        ).isoformat(),
        "collection_name":COLLECTION_NAME,
        "collection_fingerprint":collection_fingerprint,
        "total_points":total_points,
        "embedding_model":settings.EMBEDDING_MODEL,
        "embedding_dimensions":settings.EMBEDDING_DIMENSIONS,
        "candidate_file_sha256":calculate_sha256(
            candidates_raw
        ),
        "ground_truth_file_sha256":calculate_sha256(
            ground_truth_raw
        ),
        "binary_relevance_threshold":2,
        "unjudged_policy":"zero_gain",
        "precision_denominator":"fixed_k",
        "ap_normalization":"min_known_relevant_and_k",
        "latency_unit":"milliseconds",
        "latency_scope":"warm_retrieval_top_max_k",
        "execution_order":"rotating",
        "allow_partial":args.allow_partial,
        "configuration":build_configuration(
            settings,
            reranker
        )
    })
    return report
def print_benchmark_summary(report):
    print("\n"+"="*100)
    print("BENCHMARK SUMMARY")
    print("="*100)
    print(f"Benchmark status: {report['benchmark_status']}")
    print(f"Total queries: {report['total_queries']}")
    print(f"Answerable queries: {report['answerable_queries']}")
    print(f"Evaluated queries: {report['evaluated_queries']}")
    print(f"Excluded answerable queries: {report['excluded_answerable_queries']}")
    print(f"Out-of-domain queries: {report['out_of_domain_queries']}")
    annotations=report["annotation_metrics"]
    print(
        f"Annotation progress: "
        f"{annotations['annotation_progress']*100:.2f}%"
    )
    paired=report["paired_analysis"]
    print(
        f"Candidate sets equal: "
        f"{paired['all_candidate_sets_equal']}"
    )
    print(
        f"Validated paired queries: "
        f"{paired['validated_queries']}"
    )
def print_quality_comparison(report):
    for k in report["k_values"]:
        print("\n"+"="*100)
        print(f"RETRIEVAL QUALITY COMPARISON AT K={k}")
        print("="*100)
        print(
            f"{'Metric':<28}"
            f"{'Semantic':>16}"
            f"{'BM25':>16}"
            f"{'Hybrid':>16}"
            f"{'Reranked':>16}"
        )
        for metric in METRIC_NAMES:
            values=[]
            for method in METHOD_NAMES:
                aggregate=report["methods"][method]["aggregate_metrics"]
                metrics=get_metrics_at_k(
                    aggregate,
                    k
                )
                if metrics is None:
                    values.append("N/A")
                else:
                    values.append(
                        f"{metrics[metric]:.4f}"
                    )
            print(
                f"{metric:<28}"
                +"".join(
                    f"{value:>16}"
                    for value in values
                )
            )


def print_latency_comparison(report):
    print("\n"+"="*100)
    print("LATENCY COMPARISON")
    print("="*100)
    print(
        f"{'Method':<15}"
        f"{'Mean(ms)':>15}"
        f"{'Median(ms)':>15}"
        f"{'P95(ms)':>15}"
        f"{'Min(ms)':>15}"
        f"{'Max(ms)':>15}"
        f"{'Samples':>10}"
    )
    print("-"*100)
    for method in METHOD_NAMES:
        latency=report["methods"][method]["latency_metrics"]
        print(
            f"{method:<15}"
            f"{latency['mean_ms']:>15.3f}"
            f"{latency['median_ms']:>15.3f}"
            f"{latency['p95_ms']:>15.3f}"
            f"{latency['min_ms']:>15.3f}"
            f"{latency['max_ms']:>15.3f}"
            f"{latency['sample_count']:>10}"
        )
    hybrid=report["methods"]["hybrid"]["latency_metrics"]
    reranked=report["methods"]["reranked"]["latency_metrics"]
    mean_overhead=reranked["mean_ms"]-hybrid["mean_ms"]
    p95_overhead=reranked["p95_ms"]-hybrid["p95_ms"]
    print(f"\nObserved mean latency difference: {mean_overhead:.3f} ms")
    print(f"Observed P95 latency difference: {p95_overhead:.3f} ms")
    if hybrid["mean_ms"]>0:
        print(
            f"Mean latency multiplier: "
            f"{reranked['mean_ms']/hybrid['mean_ms']:.2f}x"
        )
    if hybrid["p95_ms"]>0:
        print(
            f"P95 latency multiplier: "
            f"{reranked['p95_ms']/hybrid['p95_ms']:.2f}x"
        )
def print_reranking_improvements(report,k=5):
    if k not in report["k_values"]:
        return
    hybrid=get_metrics_at_k(
        report["methods"]["hybrid"]["aggregate_metrics"],
        k
    )
    reranked=get_metrics_at_k(
        report["methods"]["reranked"]["aggregate_metrics"],
        k
    )
    if hybrid is None or reranked is None:
        print("\nNo eligible queries for improvement analysis.")
        return
    print("\n"+"="*100)
    print(f"HYBRID VS RERANKED IMPROVEMENTS AT K={k}")
    print("="*100)
    for metric in METRIC_NAMES:
        delta=PairedRetrievalEvaluator.calculate_metric_delta(
            hybrid[metric],
            reranked[metric]
        )
        relative=delta["relative_change_percent"]
        relative_text=(
            f"{relative:+.2f}%"
            if relative is not None
            else "N/A"
        )
        print(
            f"{metric:<28} | "
            f"Hybrid={delta['before']:.4f} | "
            f"Reranked={delta['after']:.4f} | "
            f"Delta={delta['absolute_change']:+.4f} | "
            f"Relative={relative_text}"
        )
def print_out_of_domain_summary(report,k=5):
    if k not in report["k_values"]:
        return
    print("\n"+"="*100)
    print(f"OUT-OF-DOMAIN RETRIEVAL ANALYSIS AT K={k}")
    print("="*100)
    for method in METHOD_NAMES:
        metrics=get_metrics_at_k(
            report["methods"][method]["out_of_domain_metrics"],
            k
        )
        if metrics is None:
            continue
        print(f"\nMethod: {method}")
        for name,value in metrics.items():
            if isinstance(value,float):
                print(f"  {name}: {value:.4f}")
            else:
                print(f"  {name}: {value}")
    print(
        "\nNon-empty retrieval for an out-of-domain query "
        "does not imply that the query is answerable."
    )
def print_paired_summary(report,k=5):
    if k not in report["k_values"]:
        return
    queries=report["paired_analysis"]["queries"]
    if not queries:
        return
    print("\n"+"="*100)
    print(f"PAIRED RANK MOVEMENT ANALYSIS AT K={k}")
    print("="*100)
    total_promoted=0
    total_jaccard=0.0
    changed_queries=0
    for entry in queries:
        changes=entry["top_k_changes"][str(k)]
        total_promoted+=changes["promoted_count"]
        total_jaccard+=changes["jaccard_similarity"]
        changed_queries+=int(
            not changes["exact_order_match"]
        )
        print(
            f"{entry['query_id']:<8} | "
            f"Promoted={changes['promoted_count']} | "
            f"Removed={changes['removed_count']} | "
            f"Overlap={changes['overlap_count']} | "
            f"Jaccard={changes['jaccard_similarity']:.4f}"
        )
    query_count=len(queries)
    print(
        f"\nMean promoted documents: "
        f"{total_promoted/query_count:.3f}"
    )
    print(
        f"Mean Jaccard similarity: "
        f"{total_jaccard/query_count:.4f}"
    )
    print(
        f"Queries with changed ranking: "
        f"{changed_queries}/{query_count}"
    )
def save_json_report(report,path):
    temporary_path=path.with_suffix(".json.tmp")
    with temporary_path.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )
    temporary_path.replace(path)

def save_csv_report(report,path):
    path=Path(path)
    temporary_path=path.with_suffix(".csv.tmp")
    fieldnames=[
        "benchmark_status",
        "method",
        "k",
        "evaluated_queries",
        "hit_rate",
        "mean_precision",
        "mean_recall",
        "mrr",
        "mean_ndcg",
        "map",
        "mean_judgment_coverage",
        "mean_latency_ms",
        "median_latency_ms",
        "p95_latency_ms",
        "min_latency_ms",
        "max_latency_ms",
        "latency_sample_count",
        "latency_scope"
    ]
    with temporary_path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:
        writer=csv.DictWriter(
            file,
            fieldnames=fieldnames
        )
        writer.writeheader()
        for method in METHOD_NAMES:
            method_result=report["methods"][method]
            latency=method_result["latency_metrics"]
            aggregate=method_result["aggregate_metrics"]
            for k in report["k_values"]:
                metrics=get_metrics_at_k(
                    aggregate,
                    k
                )
                row={
                    "benchmark_status":report["benchmark_status"],
                    "method":method,
                    "k":k,
                    "evaluated_queries":report["evaluated_queries"],
                    "mean_latency_ms":latency["mean_ms"],
                    "median_latency_ms":latency["median_ms"],
                    "p95_latency_ms":latency["p95_ms"],
                    "min_latency_ms":latency["min_ms"],
                    "max_latency_ms":latency["max_ms"],
                    "latency_sample_count":latency["sample_count"],
                    "latency_scope":report["latency_scope"]
                }
                for metric in METRIC_NAMES:
                    row[metric]=(
                        metrics[metric]
                        if metrics is not None
                        else None
                    )
                writer.writerow(row)
    temporary_path.replace(path)
def save_reports(report,output_dir):
    directory=Path(output_dir)
    directory.mkdir(
        parents=True,
        exist_ok=True
    )
    timestamp=datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")
    json_path=directory/f"benchmark_reranking_{timestamp}.json"
    csv_path=directory/f"benchmark_reranking_{timestamp}.csv"
    save_json_report(
        report,
        json_path
    )
    save_csv_report(
        report,
        csv_path
    )
    return json_path,csv_path
def validate_corpus_consistency(
    vector_store,
    initial_count,
    initial_fingerprint
):
    final_count=vector_store.count_points()
    final_fingerprint=get_collection_fingerprint(
        vector_store
    )
    if final_count!=initial_count:
        raise RuntimeError(
            f"Corpus count changed: "
            f"Before={initial_count}, "
            f"After={final_count}"
        )
    if final_fingerprint!=initial_fingerprint:
        raise RuntimeError(
            "Corpus fingerprint changed during benchmark"
        )
    print("\nCorpus count unchanged.")
    print("Corpus fingerprint unchanged.")
def validate_evaluation_files(
    candidates_path,
    ground_truth_path,
    candidates_raw,
    ground_truth_raw
):
    if Path(candidates_path).read_bytes()!=candidates_raw:
        raise RuntimeError(
            "Candidate pool changed during benchmark"
        )
    if Path(ground_truth_path).read_bytes()!=ground_truth_raw:
        raise RuntimeError(
            "Ground truth changed during benchmark"
        )
    print("Candidate pool unchanged.")
    print("Ground truth unchanged.")
def main():
    args=parse_args()
    original_collection=os.environ.get(
        "QDRANT_COLLECTION_NAME"
    )
    vector_store=None
    os.environ["QDRANT_COLLECTION_NAME"]=COLLECTION_NAME
    get_settings.cache_clear()
    try:
        settings=get_settings()
        print("="*100)
        print("RERANKING COMPARATIVE BENCHMARK")
        print("="*100)
        print(f"Collection: {COLLECTION_NAME}")
        print(f"Embedding model: {settings.EMBEDDING_MODEL}")
        print(f"Embedding dimensions: {settings.EMBEDDING_DIMENSIONS}")
        print(f"Evaluation K values: {args.k}")
        print(f"Candidate depth: {CANDIDATE_DEPTH}")
        print(f"Cross-encoder batch size: {RERANKER_BATCH_SIZE}")
        print(f"Allow partial annotations: {args.allow_partial}")
        print(f"Candidate pool: {args.candidates}")
        print(f"Ground truth: {args.ground_truth}")
        pool,candidates_raw=load_json_file(
            args.candidates
        )
        _,ground_truth_raw=load_json_file(
            args.ground_truth
        )
        validate_candidate_depths(pool)
        vector_store=QdrantVectorStore()
        vector_store.validate_collection()
        initial_count=vector_store.count_points()
        initial_fingerprint=get_collection_fingerprint(
            vector_store
        )
        print(f"\nTotal points: {initial_count}")
        print(f"Collection fingerprint: {initial_fingerprint}")
        validate_pool(
            pool,
            COLLECTION_NAME,
            initial_fingerprint
        )
        annotation_store=AnnotationStore(
            path=args.ground_truth,
            collection_name=COLLECTION_NAME,
            collection_fingerprint=initial_fingerprint
        )
        annotations=annotation_store.load()
        validate_existing_annotations(
            pool,
            annotations
        )
        print("\n"+"="*100)
        print("VALIDATING EVALUATION DATA")
        print("="*100)
        print(f"Total queries: {len(pool['queries'])}")
        print(f"Ground-truth query entries: {len(annotations)}")
        validate_annotation_completeness(
            pool,
            annotations,
            args.allow_partial
        )
        retrievers,reranker=initialize_retrievers(
            vector_store
        )
        warmup_retrievers(
            retrievers,
            max(args.k)
        )
        evaluator=PairedRetrievalEvaluator(
            retrievers=retrievers,
            k_values=args.k,
            allow_partial=args.allow_partial
        )
        print("\n"+"="*100)
        print("EXECUTING FOUR-METHOD COMPARATIVE EVALUATION")
        print("="*100)
        report=evaluator.evaluate(
            pool["queries"],
            annotations
        )
        if not report["paired_analysis"]["all_candidate_sets_equal"]:
            raise RuntimeError(
                "Hybrid and reranked candidate sets differ"
            )
        if report["paired_analysis"]["validated_queries"]!=len(pool["queries"]):
            raise RuntimeError(
                "Not all evaluation queries were validated"
            )
        validate_full_depth_metrics(report)
        validate_corpus_consistency(
            vector_store,
            initial_count,
            initial_fingerprint
        )
        validate_evaluation_files(
            args.candidates,
            args.ground_truth,
            candidates_raw,
            ground_truth_raw
        )
        report=add_report_metadata(
            report=report,
            args=args,
            settings=settings,
            reranker=reranker,
            collection_fingerprint=initial_fingerprint,
            total_points=initial_count,
            candidates_raw=candidates_raw,
            ground_truth_raw=ground_truth_raw
        )
        json_path,csv_path=save_reports(
            report,
            args.output_dir
        )
        print_benchmark_summary(report)
        print_quality_comparison(report)
        print_latency_comparison(report)
        print_reranking_improvements(
            report,
            k=5
        )
        print_paired_summary(
            report,
            k=5
        )
        print_out_of_domain_summary(
            report,
            k=5
        )
        print("\n"+"="*100)
        print("BENCHMARK REPORTS")
        print("="*100)
        print(f"JSON report: {json_path}")
        print(f"CSV report: {csv_path}")
        if report["benchmark_status"]!="complete":
            print("\nWARNING: PRELIMINARY BENCHMARK")
            print(
                "Incomplete relevance judgments limit "
                "the reliability of retrieval quality conclusions."
            )
        print("\nReranking comparative benchmark completed successfully.")
    finally:
        try:
            if vector_store is not None:
                vector_store.close()
        finally:
            if original_collection is None:
                os.environ.pop(
                    "QDRANT_COLLECTION_NAME",
                    None
                )
            else:
                os.environ["QDRANT_COLLECTION_NAME"]=original_collection
            get_settings.cache_clear()
if __name__=="__main__":
    main()
