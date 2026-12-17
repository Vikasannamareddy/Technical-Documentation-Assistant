import argparse
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path
METHOD_NAMES={
    "semantic",
    "bm25",
    "hybrid",
    "reranked"
}
LATENCY_FIELDS={
    "mean_ms",
    "median_ms",
    "p95_ms",
    "min_ms",
    "max_ms",
    "sample_count"
}
def parse_args():
    parser=argparse.ArgumentParser(
        description="Export reproducible reranking benchmark baseline"
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Source benchmark JSON report"
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Destination baseline JSON file"
    )
    parser.add_argument(
        "--allow-preliminary",
        action="store_true",
        help="Explicitly allow incomplete evaluation baselines"
    )
    return parser.parse_args()
def get_latest_report():
    directory=Path("data/processed/reports")
    reports=list(
        directory.glob("benchmark_reranking_*.json")
    )
    if not reports:
        raise FileNotFoundError(
            "No reranking benchmark reports found"
        )
    return max(
        reports,
        key=lambda path:path.stat().st_mtime
    )
def load_report(path):
    path=Path(path)
    raw_data=path.read_bytes()
    report=json.loads(
        raw_data.decode("utf-8-sig")
    )
    report_hash=hashlib.sha256(
        raw_data
    ).hexdigest()
    return report,report_hash
def get_metrics_at_k(report,method,k):
    metrics=report["methods"][method]["aggregate_metrics"]
    if metrics is None:
        raise ValueError(
            f"No aggregate metrics for {method}"
        )
    result=metrics.get(str(k))
    if result is None:
        raise ValueError(
            f"Missing metrics for {method} at K={k}"
        )
    return result
def validate_full_depth_metrics(report):
    max_k=max(report["k_values"])
    candidate_depth=report["configuration"]["reranked"]["candidate_top_k"]
    if max_k!=candidate_depth:
        raise ValueError(
            "Evaluation depth must equal reranking candidate depth"
        )
    hybrid=get_metrics_at_k(
        report,
        "hybrid",
        max_k
    )
    reranked=get_metrics_at_k(
        report,
        "reranked",
        max_k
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
                f"Full-depth metric mismatch: {metric}"
            )
def validate_report(report,allow_preliminary=False):
    if report.get("schema_version")!=1:
        raise ValueError(
            "Unsupported benchmark schema"
        )
    if report.get("benchmark_type")!="reranking_comparative":
        raise ValueError(
            "Invalid benchmark type"
        )
    if report.get("evaluation_method")!="pooled_human_relevance":
        raise ValueError(
            "Unsupported evaluation method"
        )
    if set(report["methods"])!=METHOD_NAMES:
        raise ValueError(
            "Benchmark must contain all four retrieval methods"
        )
    if report["evaluated_queries"]<=0:
        raise ValueError(
            "No eligible ranking queries"
        )
    status=report["benchmark_status"]
    if status not in {"complete","preliminary"}:
        raise ValueError(
            f"Unsupported benchmark status: {status}"
        )
    if status=="preliminary" and not allow_preliminary:
        raise ValueError(
            "Preliminary benchmark cannot be exported "
            "without --allow-preliminary"
        )
    annotations=report["annotation_metrics"]
    if status=="complete":
        if annotations["annotation_progress"]!=1.0:
            raise ValueError(
                "Complete benchmark requires 100% annotations"
            )
        if not annotations["all_retrieved_documents_judged"]:
            raise ValueError(
                "Complete benchmark contains unjudged documents"
            )
        if report["excluded_answerable_queries"]!=0:
            raise ValueError(
                "Complete benchmark contains excluded queries"
            )
        if report["evaluated_queries"]!=report["answerable_queries"]:
            raise ValueError(
                "Not all answerable queries were evaluated"
            )
    paired=report["paired_analysis"]
    if not paired["all_candidate_sets_equal"]:
        raise ValueError(
            "Candidate-set consistency validation failed"
        )
    if paired["validated_queries"]!=report["total_queries"]:
        raise ValueError(
            "Not all queries passed paired validation"
        )
    for method in METHOD_NAMES:
        latency=report["methods"][method]["latency_metrics"]
        missing_fields=LATENCY_FIELDS-set(latency)
        if missing_fields:
            raise ValueError(
                f"Missing latency fields for {method}: "
                f"{sorted(missing_fields)}"
            )
        if latency["sample_count"]!=report["total_queries"]:
            raise ValueError(
                f"Unexpected latency sample count for {method}"
            )
    validate_full_depth_metrics(report)
def calculate_delta(before,after):
    absolute_change=after-before
    relative_change=(
        absolute_change/before*100
        if before!=0
        else None
    )
    return {
        "before":before,
        "after":after,
        "absolute_change":absolute_change,
        "relative_change_percent":relative_change
    }
def build_quality_comparison(report):
    comparison={}
    metric_names=[
        "hit_rate",
        "mean_precision",
        "mean_recall",
        "mrr",
        "mean_ndcg",
        "map",
        "mean_judgment_coverage"
    ]
    for k in report["k_values"]:
        hybrid=get_metrics_at_k(
            report,
            "hybrid",
            k
        )
        reranked=get_metrics_at_k(
            report,
            "reranked",
            k
        )
        comparison[str(k)]={
            metric:calculate_delta(
                hybrid[metric],
                reranked[metric]
            )
            for metric in metric_names
        }
    return comparison
def build_latency_comparison(report):
    hybrid=report["methods"]["hybrid"]["latency_metrics"]
    reranked=report["methods"]["reranked"]["latency_metrics"]
    return {
        "mean_latency":calculate_delta(
            hybrid["mean_ms"],
            reranked["mean_ms"]
        ),
        "p95_latency":calculate_delta(
            hybrid["p95_ms"],
            reranked["p95_ms"]
        ),
        "mean_latency_multiplier":(
            reranked["mean_ms"]/hybrid["mean_ms"]
            if hybrid["mean_ms"]>0
            else None
        ),
        "p95_latency_multiplier":(
            reranked["p95_ms"]/hybrid["p95_ms"]
            if hybrid["p95_ms"]>0
            else None
        )
    }
def create_baseline(report,report_hash):
    eligible_query_ids=[
        entry["query_id"]
        for entry in report["results"]
        if entry["eligible_for_ranking_metrics"]
    ]
    return {
        "schema_version":1,
        "baseline_type":"reranking_comparative",
        "baseline_status":report["benchmark_status"],
        "exported_at":datetime.now(timezone.utc).isoformat(),
        "benchmark_evaluated_at":report["evaluated_at"],
        "source_report_sha256":report_hash,
        "collection_name":report["collection_name"],
        "collection_fingerprint":report["collection_fingerprint"],
        "total_points":report["total_points"],
        "embedding_model":report["embedding_model"],
        "embedding_dimensions":report["embedding_dimensions"],
        "candidate_file_sha256":report["candidate_file_sha256"],
        "ground_truth_file_sha256":report["ground_truth_file_sha256"],
        "evaluation_method":report["evaluation_method"],
        "binary_relevance_threshold":report["binary_relevance_threshold"],
        "unjudged_policy":report["unjudged_policy"],
        "precision_denominator":report["precision_denominator"],
        "ap_normalization":report["ap_normalization"],
        "latency_scope":report["latency_scope"],
        "k_values":report["k_values"],
        "total_queries":report["total_queries"],
        "answerable_queries":report["answerable_queries"],
        "evaluated_queries":report["evaluated_queries"],
        "excluded_answerable_queries":report["excluded_answerable_queries"],
        "eligible_query_ids":eligible_query_ids,
        "annotation_metrics":report["annotation_metrics"],
        "configuration":report["configuration"],
        "methods":report["methods"],
        "paired_validation":{
            "all_candidate_sets_equal":report["paired_analysis"]["all_candidate_sets_equal"],
            "validated_queries":report["paired_analysis"]["validated_queries"]
        },
        "hybrid_vs_reranked_quality":build_quality_comparison(
            report
        ),
        "hybrid_vs_reranked_latency":build_latency_comparison(
            report
        )
    }
def resolve_output_path(report,output=None):
    if output is not None:
        return Path(output)
    directory=Path("data/evaluation/baselines")
    if report["benchmark_status"]=="preliminary":
        return directory/"reranking_v1_preliminary.json"
    return directory/"reranking_v1.json"
def save_baseline(baseline,path):
    path=Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    serialized=json.dumps(
        baseline,
        indent=2,
        ensure_ascii=False,
        allow_nan=False
    )
    with path.open(
        "x",
        encoding="utf-8"
    ) as file:
        file.write(serialized+"\n")
def print_summary(baseline,path):
    print("="*100)
    print("RERANKING BASELINE EXPORT COMPLETED")
    print("="*100)
    print(f"Baseline status: {baseline['baseline_status']}")
    print(f"Collection: {baseline['collection_name']}")
    print(f"Total points: {baseline['total_points']}")
    print(f"Evaluated queries: {baseline['evaluated_queries']}")
    print(f"Answerable queries: {baseline['answerable_queries']}")
    print(
        f"Annotation progress: "
        f"{baseline['annotation_metrics']['annotation_progress']*100:.2f}%"
    )
    print(
        f"Candidate sets equal: "
        f"{baseline['paired_validation']['all_candidate_sets_equal']}"
    )
    print(f"Source report SHA256: {baseline['source_report_sha256']}")
    print(f"Output: {path}")
    if baseline["baseline_status"]=="preliminary":
        print(
            "WARNING: Preliminary baseline. "
            "Do not use as final production-quality evidence."
        )
def main():
    args=parse_args()
    report_path=(
        Path(args.report)
        if args.report
        else get_latest_report()
    )
    report,report_hash=load_report(
        report_path
    )
    validate_report(
        report,
        allow_preliminary=args.allow_preliminary
    )
    baseline=create_baseline(
        report,
        report_hash
    )
    output_path=resolve_output_path(
        report,
        args.output
    )
    save_baseline(
        baseline,
        output_path
    )
    print_summary(
        baseline,
        output_path
    )
if __name__=="__main__":
    main()
