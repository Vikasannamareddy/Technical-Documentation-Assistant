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
from app.evaluation.annotation_store import AnnotationStore
from app.evaluation.candidate_pool import get_collection_fingerprint
from app.evaluation.comparative_evaluator import ComparativeEvaluator
from scripts.expand_bm25_candidates import validate_pool,validate_existing_annotations
def parse_arguments():
    parser=argparse.ArgumentParser(
        description="Compare semantic, BM25 and hybrid retrieval"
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
    return parser.parse_args()
def sha256_bytes(content:bytes)->str:
    return hashlib.sha256(content).hexdigest()
def write_json_report(path:Path,report:dict)->None:
    temporary_path=path.with_suffix(path.suffix+".tmp")
    try:
        with temporary_path.open("w",encoding="utf-8") as file:
            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False
            )
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
def write_csv_report(path:Path,report:dict)->None:
    fieldnames=[
        "benchmark_status",
        "retriever",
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
        "max_latency_ms"
    ]
    temporary_path=path.with_suffix(path.suffix+".tmp")
    try:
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
            for method,summary in report["methods"].items():
                latency=summary["latency_metrics"]
                for k,metrics in summary["aggregate_metrics"].items():
                    metrics=metrics or {}
                    writer.writerow({
                        "benchmark_status":report["benchmark_status"],
                        "retriever":method,
                        "k":k,
                        "evaluated_queries":report["evaluated_queries"],
                        "hit_rate":metrics.get("hit_rate"),
                        "mean_precision":metrics.get("mean_precision"),
                        "mean_recall":metrics.get("mean_recall"),
                        "mrr":metrics.get("mrr"),
                        "mean_ndcg":metrics.get("mean_ndcg"),
                        "map":metrics.get("map"),
                        "mean_judgment_coverage":metrics.get(
                            "mean_judgment_coverage"
                        ),
                        "mean_latency_ms":latency["mean_ms"],
                        "median_latency_ms":latency["median_ms"],
                        "p95_latency_ms":latency["p95_ms"],
                        "min_latency_ms":latency["min_ms"],
                        "max_latency_ms":latency["max_ms"]
                    })
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
def print_summary(report:dict)->None:
    print("\n"+"="*100)
    print("COMPARATIVE RETRIEVAL BENCHMARK")
    print("="*100)
    print(f"Benchmark status: {report['benchmark_status']}")
    print(f"Total queries: {report['total_queries']}")
    print(f"Evaluated queries: {report['evaluated_queries']}")
    print(f"Excluded answerable queries: {report['excluded_answerable_queries']}")
    progress=report["annotation_metrics"]["annotation_progress"]
    print(f"Annotation progress: {progress:.2%}")
    for k in report["k_values"]:
        print(f"\nRANKING METRICS AT K={k}")
        print("-"*100)
        print(
            f"{'Method':<12}"
            f"{'Hit Rate':>12}"
            f"{'Precision':>12}"
            f"{'Recall':>12}"
            f"{'MRR':>12}"
            f"{'nDCG':>12}"
            f"{'MAP':>12}"
            f"{'Coverage':>12}"
        )
        for method,summary in report["methods"].items():
            metrics=summary["aggregate_metrics"][k]
            if metrics is None:
                print(f"{method:<12} No eligible queries")
                continue
            print(
                f"{method:<12}"
                f"{metrics['hit_rate']:>12.4f}"
                f"{metrics['mean_precision']:>12.4f}"
                f"{metrics['mean_recall']:>12.4f}"
                f"{metrics['mrr']:>12.4f}"
                f"{metrics['mean_ndcg']:>12.4f}"
                f"{metrics['map']:>12.4f}"
                f"{metrics['mean_judgment_coverage']:>12.4f}"
            )
    print("\nLATENCY COMPARISON")
    print("-"*85)
    print(
        f"{'Method':<15}"
        f"{'Mean':>14}"
        f"{'Median':>14}"
        f"{'P95':>14}"
        f"{'Min':>14}"
        f"{'Max':>14}"
    )
    for method,summary in report["methods"].items():
        latency=summary["latency_metrics"]
        print(
            f"{method:<15}"
            f"{latency['mean_ms']:>14.3f}"
            f"{latency['median_ms']:>14.3f}"
            f"{latency['p95_ms']:>14.3f}"
            f"{latency['min_ms']:>14.3f}"
            f"{latency['max_ms']:>14.3f}"
        )
    print("\nAll latency measurements are in milliseconds.")
    print("\nOUT-OF-DOMAIN RETRIEVAL")
    for method,summary in report["methods"].items():
        metrics=summary["out_of_domain_metrics"].get(5)
        if metrics is None:
            continue
        print(f"\nMethod: {method}")
        print(f"Nonempty retrieval rate: {metrics['nonempty_retrieval_rate']:.2%}")
        print(f"Mean irrelevant count@5: {metrics['mean_irrelevant_count']:.3f}")
        print(f"Unjudged retrieved documents: {metrics['unjudged_count']}")
    if report["benchmark_status"]=="preliminary":
        print("\nWARNING: Preliminary benchmark.")
        print("Do not report these metrics as final retrieval quality.")
def main():
    args=parse_arguments()
    if not args.k or any(k<=0 or k>10 for k in args.k):
        raise ValueError("K must be between 1 and 10")
    candidate_path=Path(args.candidates)
    ground_truth_path=Path(args.ground_truth)
    candidate_bytes=candidate_path.read_bytes()
    ground_truth_bytes=ground_truth_path.read_bytes()
    pool=json.loads(candidate_bytes.decode("utf-8"))
    if pool.get("semantic_top_k",0)<10:
        raise ValueError("Expand semantic candidate pool to top 10")
    if pool.get("bm25_top_k",0)<10:
        raise ValueError("Expand BM25 candidate pool to top 10")
    if pool.get("hybrid_top_k",0)<10:
        raise ValueError("Expand hybrid candidate pool to top 10")
    previous_collection=os.environ.get(
        "QDRANT_COLLECTION_NAME"
    )
    os.environ["QDRANT_COLLECTION_NAME"]="technical_documentation_v2"
    get_settings.cache_clear()
    vector_store=None
    try:
        vector_store=QdrantVectorStore()
        vector_store.validate_collection()
        fingerprint=get_collection_fingerprint(
            vector_store
        )
        initial_count=vector_store.count_points()
        validate_pool(
            pool,
            vector_store.collection_name,
            fingerprint
        )
        annotation_store=AnnotationStore(
            path=str(ground_truth_path),
            collection_name=vector_store.collection_name,
            collection_fingerprint=fingerprint
        )
        annotations=annotation_store.load()
        validate_existing_annotations(
            pool,
            annotations
        )
        annotation_map={
            entry.query_id:entry
            for entry in annotations
        }
        if not args.allow_partial:
            for query_entry in pool["queries"]:
                status=ComparativeEvaluator.get_annotation_status(
                    query_entry,
                    annotation_map.get(query_entry["query_id"])
                )
                if not status["annotation_complete"]:
                    raise ValueError(
                        f"Incomplete annotations: {query_entry['query_id']}"
                    )
                if query_entry["answerable"] and status["known_relevant_count"]==0:
                    raise ValueError(
                        f"No known relevant documents: {query_entry['query_id']}"
                    )
        print(f"Collection: {vector_store.collection_name}")
        print(f"Total points: {initial_count}")
        print(f"Fingerprint: {fingerprint}")
        print("\nInitializing semantic retriever...")
        embedder=LocalEmbedder()
        semantic_retriever=SemanticRetriever(
            embedder=embedder,
            vector_store=vector_store
        )
        print("\nInitializing BM25 retriever...")
        bm25_retriever=BM25Retriever(
            vector_store=vector_store
        )
        bm25_retriever.initialize()
        hybrid_retriever=HybridRetriever.from_settings(
            semantic_retriever=semantic_retriever,
            bm25_retriever=bm25_retriever,
            semantic_top_k=10,
            bm25_top_k=10,
            default_top_k=10,
            semantic_weight=0.5,
            bm25_weight=0.5,
            rrf_k=60,
            enable_fallback=False
        )
        retrievers={
            "semantic":semantic_retriever,
            "bm25":bm25_retriever,
            "hybrid":hybrid_retriever
        }
        print("\nWarming up retrieval engines...")
        for retriever in retrievers.values():
            retriever.retrieve(
                query="Python functions",
                top_k=10
            )
        evaluator=ComparativeEvaluator(
            retrievers=retrievers,
            k_values=args.k,
            allow_partial=args.allow_partial
        )
        print("\nRunning comparative evaluation...")
        report=evaluator.evaluate(
            queries=pool["queries"],
            ground_truth=annotations
        )
        if get_collection_fingerprint(vector_store)!=fingerprint:
            raise RuntimeError("Corpus changed during benchmark")
        if vector_store.count_points()!=initial_count:
            raise RuntimeError("Collection point count changed")
        if candidate_path.read_bytes()!=candidate_bytes:
            raise RuntimeError("Candidate pool changed during benchmark")
        if ground_truth_path.read_bytes()!=ground_truth_bytes:
            raise RuntimeError("Ground truth changed during benchmark")
        settings=get_settings()
        report.update({
            "schema_version":1,
            "evaluation_method":"pooled_human_relevance",
            "evaluated_at":datetime.now(timezone.utc).isoformat(),
            "collection_name":vector_store.collection_name,
            "collection_fingerprint":fingerprint,
            "total_points":initial_count,
            "embedding_model":embedder.model_name,
            "embedding_dimensions":embedder.dimensions,
            "candidate_file_sha256":sha256_bytes(candidate_bytes),
            "ground_truth_file_sha256":sha256_bytes(ground_truth_bytes),
            "binary_relevance_threshold":2,
            "unjudged_policy":"zero_gain",
            "precision_denominator":"fixed_k",
            "ap_normalization":"min_known_relevant_and_k",
            "latency_unit":"milliseconds",
            "latency_scope":"warm_retrieval_top_max_k",
            "execution_order":"rotating",
            "allow_partial":args.allow_partial,
            "configuration":{
                "semantic":{
                    "embedding_model":embedder.model_name
                },
                "bm25":{
                    "k1":settings.BM25_K1,
                    "b":settings.BM25_B,
                    "expand_identifiers":settings.BM25_EXPAND_IDENTIFIERS
                },
                "hybrid":{
                    "semantic_top_k":10,
                    "bm25_top_k":10,
                    "semantic_weight":0.5,
                    "bm25_weight":0.5,
                    "rrf_k":60,
                    "fallback_enabled":False
                }
            }
        })
        output_dir=Path(args.output_dir)
        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )
        timestamp=datetime.now(timezone.utc).strftime(
            "%Y%m%d_%H%M%S_%f"
        )
        filename=f"benchmark_comparative_{timestamp}"
        json_path=output_dir/f"{filename}.json"
        csv_path=output_dir/f"{filename}.csv"
        write_json_report(json_path,report)
        write_csv_report(csv_path,report)
        print_summary(report)
        print(f"\nJSON report: {json_path}")
        print(f"CSV report: {csv_path}")
        print("Collection fingerprint unchanged.")
        print("Evaluation files unchanged.")
        print("Comparative benchmark completed successfully.")
    finally:
        if vector_store is not None:
            vector_store.close()
        if previous_collection is None:
            os.environ.pop(
                "QDRANT_COLLECTION_NAME",
                None
            )
        else:
            os.environ["QDRANT_COLLECTION_NAME"]=previous_collection
        get_settings.cache_clear()
if __name__=="__main__":
    main()
