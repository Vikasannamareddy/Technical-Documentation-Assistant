import argparse
import json
import os
from datetime import datetime,timezone
from pathlib import Path
from statistics import mean,median
from time import perf_counter
import psutil
from app.core.config import get_settings
from app.embeddings.embedder import LocalEmbedder
from app.vector_store.qdrant_store import QdrantVectorStore
from app.retrieval.semantic_retriever import SemanticRetriever
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.cross_encoder_reranker import CrossEncoderReranker
from app.evaluation.candidate_pool import get_collection_fingerprint
COLLECTION_NAME="technical_documentation_v2"
TEST_QUERIES=[
    "How do you define a function in Python?",
    "How do you handle exceptions in Python?",
    "How do you initialize an object in Python?",
    "How do you create a Python virtual environment?",
    "How do you return HTTP errors in FastAPI?",
    "How do you configure CORS in FastAPI?",
    "How do you run background tasks in FastAPI?",
    "How do I cook chicken biryani?"
]
def parse_args():
    parser=argparse.ArgumentParser(
        description="Benchmark cross-encoder performance"
    )
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=[1,2,4,8]
    )
    parser.add_argument(
        "--candidate-depths",
        nargs="+",
        type=int,
        default=[5,10,15,20]
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=2
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed/reports"
    )
    args=parser.parse_args()
    if args.repeats<=0:
        parser.error("repeats must be positive")
    if any(value<=0 for value in args.batch_sizes):
        parser.error("batch sizes must be positive")
    if any(value<5 for value in args.candidate_depths):
        parser.error("candidate depths must be at least 5")
    if max(args.candidate_depths)>50:
        parser.error("candidate depth cannot exceed 50")
    args.batch_sizes=sorted(set(args.batch_sizes))
    args.candidate_depths=sorted(set(args.candidate_depths))
    return args
def get_memory_mb():
    process=psutil.Process(os.getpid())
    return process.memory_info().rss/(1024**2)
def percentile(values,p):
    if not values:
        raise ValueError("Values cannot be empty")
    if not 0<=p<=100:
        raise ValueError("Percentile must be between 0 and 100")
    ordered=sorted(values)
    position=(len(ordered)-1)*p/100
    lower=int(position)
    upper=min(lower+1,len(ordered)-1)
    fraction=position-lower
    return (
        ordered[lower]+
        (ordered[upper]-ordered[lower])*fraction
    )
def calculate_statistics(values):
    return {
        "mean":mean(values),
        "median":median(values),
        "p95":percentile(values,95),
        "min":min(values),
        "max":max(values),
        "sample_count":len(values)
    }
def collect_candidates(hybrid_retriever,depth):
    candidate_sets=[]
    for query in TEST_QUERIES:
        result=hybrid_retriever.retrieve_with_diagnostics(
            query=query,
            top_k=depth
        )
        if result.diagnostics.fallback_used:
            raise RuntimeError(
                "Hybrid fallback is not allowed in benchmarks"
            )
        if not result.documents:
            raise RuntimeError(
                f"No candidates retrieved for query: {query}"
            )
        candidate_sets.append({
            "query":query,
            "documents":result.documents,
            "hybrid_latency_ms":result.diagnostics.total_latency_ms
        })
    return candidate_sets
def run_experiment(
    reranker,
    candidate_sets,
    batch_size,
    candidate_depth,
    repeats
):
    reranker.batch_size=batch_size
    warmup_documents=candidate_sets[0]["documents"][:candidate_depth]
    reranker.rerank(
        query=candidate_sets[0]["query"],
        documents=warmup_documents,
        top_k=5
    )
    measurements=[]
    for repeat in range(repeats):
        for entry in candidate_sets:
            documents=entry["documents"][:candidate_depth]
            memory_before=get_memory_mb()
            start=perf_counter()
            result=reranker.rerank_with_diagnostics(
                query=entry["query"],
                documents=documents,
                top_k=5
            )
            elapsed_ms=(perf_counter()-start)*1000
            memory_after=get_memory_mb()
            diagnostics=result.diagnostics
            measurements.append({
                "query":entry["query"],
                "repeat":repeat+1,
                "candidate_count":len(documents),
                "total_latency_ms":elapsed_ms,
                "inference_latency_ms":diagnostics.inference_latency_ms,
                "token_inspection_latency_ms":diagnostics.token_inspection_latency_ms,
                "sorting_latency_ms":diagnostics.sorting_latency_ms,
                "memory_before_mb":memory_before,
                "memory_after_mb":memory_after,
                "memory_delta_mb":memory_after-memory_before,
                "truncated_pairs":diagnostics.truncated_pair_count,
                "ranked_ids":[
                    document.chunk_id
                    for document in result.documents
                ],
                "scores":[
                    document.score
                    for document in result.documents
                ]
            })
    total_latencies=[
        item["total_latency_ms"]
        for item in measurements
    ]
    inference_latencies=[
        item["inference_latency_ms"]
        for item in measurements
    ]
    total_pairs=sum(
        item["candidate_count"]
        for item in measurements
    )
    total_inference_seconds=sum(
        inference_latencies
    )/1000
    return {
        "batch_size":batch_size,
        "candidate_depth":candidate_depth,
        "final_top_k":5,
        "repeats":repeats,
        "total_pairs":total_pairs,
        "total_latency_ms":calculate_statistics(total_latencies),
        "inference_latency_ms":calculate_statistics(inference_latencies),
        "pairs_per_second":(
            total_pairs/total_inference_seconds
            if total_inference_seconds>0
            else None
        ),
        "max_observed_rss_mb":max(
            max(
                item["memory_before_mb"],
                item["memory_after_mb"]
            )
            for item in measurements
        ),
        "mean_memory_delta_mb":mean(
            item["memory_delta_mb"]
            for item in measurements
        ),
        "total_truncated_pairs":sum(
            item["truncated_pairs"]
            for item in measurements
        ),
        "measurements":measurements
    }
def compare_rankings(reference,experiment):
    reference_map={
        (item["query"],item["repeat"]):item["ranked_ids"]
        for item in reference["measurements"]
    }
    exact_matches=0
    top_one_matches=0
    overlaps=[]
    for item in experiment["measurements"]:
        key=(item["query"],item["repeat"])
        expected=reference_map[key]
        actual=item["ranked_ids"]
        exact_matches+=int(expected==actual)
        top_one_matches+=int(expected[:1]==actual[:1])
        expected_set=set(expected)
        actual_set=set(actual)
        union=expected_set|actual_set
        overlap=(
            len(expected_set&actual_set)/len(union)
            if union
            else 1.0
        )
        overlaps.append(overlap)
    count=len(experiment["measurements"])
    return {
        "reference_batch_size":reference["batch_size"],
        "exact_ranking_match_rate":exact_matches/count,
        "top_one_match_rate":top_one_matches/count,
        "mean_top_k_jaccard_similarity":mean(overlaps)
    }
def print_experiment(experiment):
    latency=experiment["total_latency_ms"]
    inference=experiment["inference_latency_ms"]
    print(
        f"Batch={experiment['batch_size']:2d} | "
        f"Depth={experiment['candidate_depth']:2d} | "
        f"Mean={latency['mean']:9.3f} ms | "
        f"P95={latency['p95']:9.3f} ms | "
        f"Inference={inference['mean']:9.3f} ms | "
        f"RSS={experiment['max_observed_rss_mb']:8.2f} MB"
    )
def print_recommendations(experiments):
    print("\n"+"="*100)
    print("BATCH SIZE PERFORMANCE RECOMMENDATIONS")
    print("="*100)
    depths=sorted({
        experiment["candidate_depth"]
        for experiment in experiments
    })
    for depth in depths:
        matching=[
            experiment
            for experiment in experiments
            if experiment["candidate_depth"]==depth
        ]
        consistent=[
            experiment
            for experiment in matching
            if experiment["ranking_consistency"]["exact_ranking_match_rate"]==1.0
        ]
        fastest=min(
            consistent,
            key=lambda item:item["total_latency_ms"]["mean"]
        )
        print(f"\nCandidate depth: {depth}")
        print(f"Fastest ranking-consistent batch size: {fastest['batch_size']}")
        print(f"Mean latency: {fastest['total_latency_ms']['mean']:.3f} ms")
        print(f"P95 latency: {fastest['total_latency_ms']['p95']:.3f} ms")
        print(f"Observed RSS: {fastest['max_observed_rss_mb']:.2f} MB")
def save_report(report,output_dir):
    directory=Path(output_dir)
    directory.mkdir(
        parents=True,
        exist_ok=True
    )
    timestamp=datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )
    path=directory/f"reranker_performance_{timestamp}.json"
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
    return path
def main():
    args=parse_args()
    original_collection=os.environ.get(
        "QDRANT_COLLECTION_NAME"
    )
    vector_store=None
    os.environ["QDRANT_COLLECTION_NAME"]=COLLECTION_NAME
    get_settings.cache_clear()
    try:
        print("="*100)
        print("CROSS-ENCODER PERFORMANCE BENCHMARK")
        print("="*100)
        print(f"Batch sizes: {args.batch_sizes}")
        print(f"Candidate depths: {args.candidate_depths}")
        print(f"Repeats: {args.repeats}")
        print(f"Queries: {len(TEST_QUERIES)}")
        print(f"Initial RSS: {get_memory_mb():.2f} MB")
        vector_store=QdrantVectorStore()
        vector_store.validate_collection()
        initial_count=vector_store.count_points()
        initial_fingerprint=get_collection_fingerprint(
            vector_store
        )
        embedder=LocalEmbedder()
        semantic_retriever=SemanticRetriever(
            embedder=embedder,
            vector_store=vector_store
        )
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
        reranker=CrossEncoderReranker()
        print(f"Model: {reranker.model_name}")
        print(f"Device: {reranker.device}")
        print(f"RSS after initialization: {get_memory_mb():.2f} MB")
        experiments=[]
        for depth in args.candidate_depths:
            print(f"\nCollecting candidates for depth={depth}")
            candidate_sets=collect_candidates(
                hybrid_retriever,
                depth
            )
            reference=None
            for batch_size in args.batch_sizes:
                experiment=run_experiment(
                    reranker=reranker,
                    candidate_sets=candidate_sets,
                    batch_size=batch_size,
                    candidate_depth=depth,
                    repeats=args.repeats
                )
                if reference is None:
                    reference=experiment
                experiment["ranking_consistency"]=compare_rankings(
                    reference,
                    experiment
                )
                experiments.append(experiment)
                print_experiment(experiment)
        print_recommendations(experiments)
        final_count=vector_store.count_points()
        final_fingerprint=get_collection_fingerprint(
            vector_store
        )
        if initial_count!=final_count:
            raise RuntimeError("Corpus count changed")
        if initial_fingerprint!=final_fingerprint:
            raise RuntimeError("Corpus fingerprint changed")
        report={
            "schema_version":1,
            "benchmark_type":"reranker_performance",
            "created_at":datetime.now(timezone.utc).isoformat(),
            "collection_name":COLLECTION_NAME,
            "collection_fingerprint":initial_fingerprint,
            "total_points":initial_count,
            "reranker_model":reranker.model_name,
            "device":reranker.device,
            "max_length":reranker.max_length,
            "logical_cpu_count":psutil.cpu_count(),
            "system_memory_mb":psutil.virtual_memory().total/(1024**2),
            "query_count":len(TEST_QUERIES),
            "batch_sizes":args.batch_sizes,
            "candidate_depths":args.candidate_depths,
            "repeats":args.repeats,
            "latency_scope":"warm_reranking_only",
            "memory_scope":"process_rss_before_and_after_inference",
            "experiments":experiments
        }
        path=save_report(
            report,
            args.output_dir
        )
        print("\nCorpus fingerprint unchanged.")
        print(f"Performance report saved: {path}")
        print("Performance benchmark completed successfully.")
    finally:
        if vector_store is not None:
            vector_store.close()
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
