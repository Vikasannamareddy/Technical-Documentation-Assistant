
import argparse
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path
def parse_arguments():
    parser=argparse.ArgumentParser(
        description="Preserve comparative retrieval benchmark baseline"
    )
    parser.add_argument("--report",default=None)
    parser.add_argument("--output",default=None)
    parser.add_argument("--allow-preliminary",action="store_true")
    return parser.parse_args()
def get_latest_report()->Path:
    reports=list(
        Path("data/processed/reports").glob(
            "benchmark_comparative_*.json"
        )
    )
    if not reports:
        raise FileNotFoundError("No comparative benchmark reports found")
    return max(reports,key=lambda path:path.stat().st_mtime)
def load_report(path:Path)->tuple[dict,str]:
    content=path.read_bytes()
    report=json.loads(content.decode("utf-8"))
    report_hash=hashlib.sha256(content).hexdigest()
    return report,report_hash
def validate_report(report:dict,allow_preliminary:bool)->None:
    if report.get("schema_version")!=1:
        raise ValueError("Unsupported report schema")
    if report.get("evaluation_method")!="pooled_human_relevance":
        raise ValueError("Unsupported evaluation method")
    required_methods={"semantic","bm25","hybrid"}
    if not required_methods.issubset(report.get("methods",{})):
        raise ValueError("Required retrieval methods are missing")
    if not report.get("results"):
        raise ValueError("Benchmark results are empty")
    if report.get("evaluated_queries",0)<=0:
        raise ValueError("No eligible answerable queries")
    status=report.get("benchmark_status")
    if status not in {"complete","preliminary"}:
        raise ValueError("Invalid benchmark status")
    annotation=report["annotation_metrics"]
    incomplete=(
        annotation["annotation_progress"]!=1.0
        or not annotation["all_retrieved_documents_judged"]
        or report["excluded_answerable_queries"]!=0
        or report["evaluated_queries"]!=report["answerable_queries"]
    )
    if status=="complete" and incomplete:
        raise ValueError("Inconsistent complete benchmark status")
    if status=="preliminary" and not allow_preliminary:
        raise ValueError(
            "Preliminary benchmark cannot be exported without --allow-preliminary"
        )
def create_baseline(report:dict,report_hash:str)->dict:
    eligible_query_ids=[
        result["query_id"]
        for result in report["results"]
        if result["eligible_for_ranking_metrics"]
    ]
    return {
        "schema_version":1,
        "baseline_type":"comparative_retrieval",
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
        "eligible_query_ids":eligible_query_ids,
        "excluded_answerable_queries":report["excluded_answerable_queries"],
        "annotation_metrics":report["annotation_metrics"],
        "configuration":report["configuration"],
        "methods":report["methods"]
    }
def save_baseline(path:Path,baseline:dict)->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as file:
        json.dump(
            baseline,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )
def main():
    args=parse_arguments()
    report_path=Path(args.report) if args.report else get_latest_report()
    report,report_hash=load_report(report_path)
    validate_report(
        report,
        args.allow_preliminary
    )
    baseline=create_baseline(
        report,
        report_hash
    )
    default_filename=(
        "comparative_v1_preliminary.json"
        if baseline["baseline_status"]=="preliminary"
        else "comparative_v1.json"
    )
    output_path=(
        Path(args.output)
        if args.output
        else Path("data/evaluation/baselines")/default_filename
    )
    save_baseline(
        output_path,
        baseline
    )
    print("="*70)
    print("COMPARATIVE BASELINE EXPORT")
    print("="*70)
    print(f"Source report: {report_path}")
    print(f"Baseline status: {baseline['baseline_status']}")
    print(f"Collection: {baseline['collection_name']}")
    print(f"Total chunks: {baseline['total_points']}")
    print(f"Evaluated queries: {baseline['evaluated_queries']}")
    progress=baseline["annotation_metrics"]["annotation_progress"]
    print(f"Annotation progress: {progress:.2%}")
    print(f"Source report SHA256: {report_hash}")
    print(f"Baseline saved: {output_path}")
    if baseline["baseline_status"]=="preliminary":
        print("WARNING: Baseline contains incomplete relevance judgments")
    print("Baseline export completed successfully")
if __name__=="__main__":
    main()
