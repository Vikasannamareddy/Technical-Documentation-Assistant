import argparse
import json
from pathlib import Path
def parse_arguments():
    parser=argparse.ArgumentParser(
        description="Analyze comparative retrieval benchmark"
    )
    parser.add_argument("--report",default=None)
    parser.add_argument("--k",type=int,default=5)
    return parser.parse_args()
def get_latest_report()->Path:
    directory=Path("data/processed/reports")
    reports=list(
        directory.glob("benchmark_comparative_*.json")
    )
    if not reports:
        raise FileNotFoundError(
            "No comparative benchmark reports found"
        )
    return max(reports,key=lambda path:path.stat().st_mtime)
def load_report(path:Path)->dict:
    with path.open("r",encoding="utf-8") as file:
        report=json.load(file)
    if report.get("schema_version")!=1:
        raise ValueError("Unsupported report schema")
    if report.get("evaluation_method")!="pooled_human_relevance":
        raise ValueError("Unsupported evaluation method")
    if not report.get("results"):
        raise ValueError("Benchmark results are empty")
    return report
def print_annotation_summary(report:dict)->None:
    print("\nANNOTATION SUMMARY")
    print("-"*80)
    print(f"Benchmark status: {report['benchmark_status']}")
    print(f"Total queries: {report['total_queries']}")
    print(f"Evaluated queries: {report['evaluated_queries']}")
    print(f"Excluded answerable queries: {report['excluded_answerable_queries']}")
    annotation=report["annotation_metrics"]
    print(f"Total candidates: {annotation['total_candidates']}")
    print(f"Total annotations: {annotation['total_annotations']}")
    print(f"Annotation progress: {annotation['annotation_progress']:.2%}")
    print("\nEligible answerable queries:")
    for result in report["results"]:
        if result["eligible_for_ranking_metrics"]:
            print(
                f"{result['query_id']}: "
                f"{result['query']} | "
                f"Known relevant: {result['known_relevant_count']}"
            )
def print_method_comparison(report:dict,k:int)->None:
    print(f"\nMETHOD COMPARISON AT K={k}")
    print("-"*80)
    metrics_to_compare=[
        "mean_precision",
        "mean_recall",
        "mrr",
        "mean_ndcg",
        "map",
        "mean_judgment_coverage"
    ]
    for metric in metrics_to_compare:
        values={}
        for method,summary in report["methods"].items():
            metrics=summary["aggregate_metrics"].get(str(k))
            if metrics is not None:
                values[method]=metrics[metric]
        if not values:
            continue
        best_value=max(values.values())
        best_methods=[
            method
            for method,value in values.items()
            if value==best_value
        ]
        print(f"\nMetric: {metric}")
        for method,value in values.items():
            print(f"{method}: {value:.4f}")
        print(f"Best observed: {', '.join(best_methods)}")
def print_relative_improvements(report:dict,k:int)->None:
    print("\nHYBRID VS SEMANTIC")
    print("-"*80)
    semantic=report["methods"]["semantic"]["aggregate_metrics"].get(str(k))
    hybrid=report["methods"]["hybrid"]["aggregate_metrics"].get(str(k))
    if semantic is None or hybrid is None:
        print("No eligible queries for comparison")
        return
    metrics=[
        "mean_precision",
        "mean_recall",
        "mrr",
        "mean_ndcg",
        "map"
    ]
    for metric in metrics:
        baseline=semantic[metric]
        current=hybrid[metric]
        difference=current-baseline
        print(f"\n{metric}")
        print(f"Semantic: {baseline:.4f}")
        print(f"Hybrid: {current:.4f}")
        print(f"Absolute change: {difference:+.4f}")
        if baseline!=0:
            improvement=difference/baseline*100
            print(f"Relative change: {improvement:+.2f}%")
        else:
            print("Relative change: undefined (zero baseline)")
def print_query_analysis(report:dict,k:int)->None:
    print("\nPER-QUERY RANKING ANALYSIS")
    print("-"*80)
    eligible=[
        result
        for result in report["results"]
        if result["eligible_for_ranking_metrics"]
    ]
    if not eligible:
        print("No eligible answerable queries")
        return
    eligible.sort(
        key=lambda result:result["methods"]["hybrid"]["metrics"][str(k)]["ndcg"]
    )
    for result in eligible:
        print(f"\nQuery ID: {result['query_id']}")
        print(f"Query: {result['query']}")
        print(f"Annotation complete: {result['annotation_complete']}")
        print(f"Known relevant: {result['known_relevant_count']}")
        for method,method_result in result["methods"].items():
            metrics=method_result["metrics"][str(k)]
            print(f"\nMethod: {method}")
            print(f"Precision@{k}: {metrics['precision']:.4f}")
            print(f"Recall@{k}: {metrics['recall']:.4f}")
            print(f"nDCG@{k}: {metrics['ndcg']:.4f}")
            print(f"Coverage@{k}: {metrics['judgment_coverage']:.4f}")
            print("Retrieved rankings:")
            for index,(chunk_id,grade,score) in enumerate(
                zip(
                    method_result["retrieved_ids"][:k],
                    method_result["relevance_grades"][:k],
                    method_result["retrieved_scores"][:k]
                ),
                start=1
            ):
                grade_label="UNJUDGED" if grade is None else str(grade)
                print(
                    f"Rank {index}: "
                    f"ID={chunk_id} | "
                    f"Grade={grade_label} | "
                    f"Score={score:.6f}"
                )
        semantic_ndcg=result["methods"]["semantic"]["metrics"][str(k)]["ndcg"]
        hybrid_ndcg=result["methods"]["hybrid"]["metrics"][str(k)]["ndcg"]
        difference=hybrid_ndcg-semantic_ndcg
        print(f"\nHybrid nDCG change: {difference:+.4f}")
        if difference<0:
            print("Observation: Hybrid underperformed semantic")
        elif difference>0:
            print("Observation: Hybrid outperformed semantic")
        else:
            print("Observation: Equal nDCG")
def print_latency_analysis(report:dict)->None:
    print("\nLATENCY ANALYSIS")
    print("-"*80)
    for method,summary in report["methods"].items():
        latency=summary["latency_metrics"]
        print(f"\nMethod: {method}")
        print(f"Mean: {latency['mean_ms']:.3f} ms")
        print(f"Median: {latency['median_ms']:.3f} ms")
        print(f"P95: {latency['p95_ms']:.3f} ms")
        print(f"Maximum: {latency['max_ms']:.3f} ms")
        slowest=sorted(
            report["results"],
            key=lambda result:result["methods"][method]["latency_ms"],
            reverse=True
        )[:5]
        print("Five slowest queries:")
        for result in slowest:
            elapsed=result["methods"][method]["latency_ms"]
            print(
                f"{result['query_id']} | "
                f"{elapsed:.3f} ms | "
                f"{result['query']}"
            )
def print_ood_analysis(report:dict,k:int)->None:
    print("\nOUT-OF-DOMAIN ANALYSIS")
    print("-"*80)
    for method,summary in report["methods"].items():
        metrics=summary["out_of_domain_metrics"].get(str(k))
        if metrics is None:
            continue
        print(f"\nMethod: {method}")
        print(f"Nonempty retrieval rate: {metrics['nonempty_retrieval_rate']:.2%}")
        print(f"Retrieved documents: {metrics['retrieved_count']}")
        print(f"Judged irrelevant: {metrics['irrelevant_count']}")
        print(f"Judged relevant: {metrics['relevant_count']}")
        print(f"Unjudged: {metrics['unjudged_count']}")
        coverage=metrics["judgment_coverage"]
        if coverage is None:
            print("Judgment coverage: N/A")
        else:
            print(f"Judgment coverage: {coverage:.2%}")
        if metrics["unjudged_count"]>0:
            print("Warning: Relevance judgments are incomplete")
def main():
    args=parse_arguments()
    path=Path(args.report) if args.report else get_latest_report()
    report=load_report(path)
    if args.k not in report["k_values"]:
        raise ValueError(
            f"K={args.k} not available in report"
        )
    print("="*80)
    print("COMPARATIVE BENCHMARK FAILURE ANALYSIS")
    print("="*80)
    print(f"Report: {path}")
    print(f"Collection: {report['collection_name']}")
    print_annotation_summary(report)
    print_method_comparison(report,args.k)
    print_relative_improvements(report,args.k)
    print_query_analysis(report,args.k)
    print_latency_analysis(report)
    print_ood_analysis(report,args.k)
    if report["benchmark_status"]=="preliminary":
        print("\nWARNING: Results are preliminary.")
        print("Complete annotations before drawing final conclusions.")
    print("\nBenchmark analysis completed successfully.")
if __name__=="__main__":
    main()