
import argparse
import json
from pathlib import Path
from scripts.run_reranking_benchmark import (
    save_csv_report,
    print_benchmark_summary,
    print_quality_comparison,
    print_latency_comparison,
    print_reranking_improvements,
    print_paired_summary,
    print_out_of_domain_summary,
    validate_full_depth_metrics
)
def parse_args():
    parser=argparse.ArgumentParser(
        description="Recover CSV from an existing reranking JSON report"
    )
    parser.add_argument(
        "--report",
        default=None
    )
    parser.add_argument(
        "--overwrite",
        action="store_true"
    )
    return parser.parse_args()
def get_latest_report():
    directory=Path("data/processed/reports")
    reports=list(
        directory.glob("benchmark_reranking_*.json")
    )
    if not reports:
        raise FileNotFoundError(
            "No reranking benchmark JSON reports found"
        )
    return max(
        reports,
        key=lambda path:path.stat().st_mtime
    )
def validate_report(report):
    if report.get("schema_version")!=1:
        raise ValueError(
            "Unsupported report schema"
        )
    if report.get("benchmark_type")!="reranking_comparative":
        raise ValueError(
            "Invalid benchmark type"
        )
    expected_methods={
        "semantic",
        "bm25",
        "hybrid",
        "reranked"
    }
    if set(report["methods"])!=expected_methods:
        raise ValueError(
            "Missing or unexpected retrieval methods"
        )
    required_latency_fields={
        "mean_ms",
        "median_ms",
        "p95_ms",
        "min_ms",
        "max_ms",
        "sample_count"
    }
    for method in expected_methods:
        latency=report["methods"][method]["latency_metrics"]
        if not required_latency_fields.issubset(latency):
            raise ValueError(
                f"Missing latency fields for {method}"
            )
    paired=report["paired_analysis"]
    if not paired["all_candidate_sets_equal"]:
        raise ValueError(
            "Candidate-set consistency failed"
        )
    if paired["validated_queries"]!=report["total_queries"]:
        raise ValueError(
            "Not all queries were validated"
        )
    validate_full_depth_metrics(report)
def main():
    args=parse_args()
    report_path=(
        Path(args.report)
        if args.report
        else get_latest_report()
    )
    print("="*100)
    print("RERANKING REPORT RECOVERY")
    print("="*100)
    print(f"Source JSON: {report_path}")
    with report_path.open(
        "r",
        encoding="utf-8"
    ) as file:
        report=json.load(file)
    validate_report(report)
    csv_path=report_path.with_suffix(".csv")
    if csv_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"CSV already exists: {csv_path}. "
            "Use --overwrite to replace it."
        )
    save_csv_report(
        report,
        csv_path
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
    print("REPORT RECOVERY COMPLETED")
    print("="*100)
    print(f"Original JSON: {report_path}")
    print(f"Recovered CSV: {csv_path}")
    print("No retrieval or model inference was executed.")
if __name__=="__main__":
    main()