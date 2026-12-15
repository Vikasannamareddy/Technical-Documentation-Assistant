
import argparse
import json
from pathlib import Path
from statistics import mean
def parse_arguments():
    parser=argparse.ArgumentParser(description="Analyze retrieval benchmark results")
    parser.add_argument("--report",default=None)
    parser.add_argument("--k",type=int,default=5)
    return parser.parse_args()
def find_latest_report()->Path:
    report_dir=Path("data/processed/reports")
    reports=list(report_dir.glob("benchmark_semantic_*.json"))
    if not reports:
        raise FileNotFoundError("No semantic benchmark reports found")
    return max(reports,key=lambda path:path.stat().st_mtime)
def load_report(path:Path)->dict:
    with path.open("r",encoding="utf-8") as file:
        report=json.load(file)
    if report.get("schema_version")!=1:
        raise ValueError("Unsupported benchmark schema")
    if report.get("evaluation_method")!="pooled_human_relevance":
        raise ValueError("Unsupported evaluation method")
    return report
def print_section(title:str)->None:
    print("\n"+"="*90)
    print(title)
    print("="*90)
def analyze_query_quality(results:list[dict],k:int)->None:
    print_section(f"QUERY QUALITY ANALYSIS AT K={k}")
    evaluated=[
        result for result in results
        if str(k) in result["metrics"]
    ]
    if not evaluated:
        print("No eligible evaluated queries.")
        return
    ranked=sorted(
        evaluated,
        key=lambda result:result["metrics"][str(k)]["ndcg"]
    )
    print(f"{'Query':<10}{'Precision':<12}{'Recall':<12}{'nDCG':<12}{'Coverage':<12}")
    for result in ranked:
        metrics=result["metrics"][str(k)]
        print(
            f"{result['query_id']:<10}"
            f"{metrics['precision']:<12.4f}"
            f"{metrics['recall']:<12.4f}"
            f"{metrics['ndcg']:<12.4f}"
            f"{metrics['judgment_coverage']:<12.4f}"
        )
    print_section("QUERIES REQUIRING INVESTIGATION")
    failures=[
        result for result in ranked
        if result["metrics"][str(k)]["ndcg"]<0.5
        or result["metrics"][str(k)]["recall"]<0.5
        or result["metrics"][str(k)]["judgment_coverage"]<0.8
    ]
    if not failures:
        print("No queries flagged by diagnostic thresholds.")
    for result in failures:
        metrics=result["metrics"][str(k)]
        reasons=[]
        if metrics["ndcg"]<0.5:
            reasons.append("Low ranking quality")
        if metrics["recall"]<0.5:
            reasons.append("Low pooled recall")
        if metrics["judgment_coverage"]<0.8:
            reasons.append("Incomplete judgment coverage")
        print(f"\n{result['query_id']}: {result['query']}")
        print(f"Reasons: {', '.join(reasons)}")
        for rank,(chunk_id,grade,score) in enumerate(
            zip(
                result["retrieved_ids"][:k],
                result["relevance_grades"][:k],
                result["retrieved_scores"][:k]
            ),
            start=1
        ):
            label="Unjudged" if grade is None else str(grade)
            print(f"Rank {rank} | Grade: {label} | Score: {score:.4f} | Chunk: {chunk_id}")
def analyze_frameworks(results:list[dict],k:int)->None:
    print_section("FRAMEWORK PERFORMANCE")
    for framework in ["python","fastapi"]:
        all_queries=[
            result for result in results
            if result["framework"]==framework
        ]
        evaluated=[
            result for result in all_queries
            if str(k) in result["metrics"]
        ]
        print(f"\nFramework: {framework}")
        print(f"Evaluated queries: {len(evaluated)}/{len(all_queries)}")
        if not evaluated:
            print("Insufficient annotations.")
            continue
        for metric in ["precision","recall","ndcg","average_precision","judgment_coverage"]:
            value=mean(
                result["metrics"][str(k)][metric]
                for result in evaluated
            )
            print(f"Mean {metric}: {value:.4f}")
def analyze_latency(results:list[dict])->None:
    print_section("SLOWEST RETRIEVAL QUERIES")
    slowest=sorted(
        results,
        key=lambda result:result["total_latency_ms"],
        reverse=True
    )[:5]
    for result in slowest:
        print(
            f"{result['query_id']} | "
            f"Total: {result['total_latency_ms']:.2f} ms | "
            f"Embedding: {result['embedding_latency_ms']:.2f} ms | "
            f"Search: {result['search_latency_ms']:.2f} ms"
        )
def analyze_thresholds(report:dict)->None:
    print_section("OUT-OF-DOMAIN THRESHOLD ANALYSIS")
    analysis=report["out_of_domain_metrics"]
    candidates=[]
    for item in analysis["threshold_analysis"]:
        technical=item["technical_acceptance_rate"]
        rejection=item["ood_rejection_rate"]
        if technical is None or rejection is None:
            continue
        balanced_score=(technical+rejection)/2
        candidates.append({
            "threshold":item["threshold"],
            "technical_acceptance":technical,
            "ood_rejection":rejection,
            "balanced_score":balanced_score
        })
    if not candidates:
        print("Insufficient threshold evaluation data.")
        return
    candidates.sort(key=lambda item:item["balanced_score"],reverse=True)
    for item in candidates:
        print(
            f"Threshold: {item['threshold']:.2f} | "
            f"Technical acceptance: {item['technical_acceptance']:.2%} | "
            f"OOD rejection: {item['ood_rejection']:.2%} | "
            f"Balanced score: {item['balanced_score']:.4f}"
        )
    print("\nExploratory threshold with highest balanced score:")
    print(candidates[0])
    print("WARNING: Do not use this as a production threshold without independent validation.")
def main():
    args=parse_arguments()
    if args.k<=0:
        raise ValueError("K must be positive")
    path=Path(args.report) if args.report else find_latest_report()
    report=load_report(path)
    if args.k not in report["k_values"]:
        raise ValueError(f"K={args.k} is unavailable in this report")
    print_section("BENCHMARK ANALYSIS")
    print(f"Report: {path}")
    print(f"Retriever: {report['retriever_name']}")
    print(f"Collection: {report['collection_name']}")
    print(f"Evaluated queries: {report['evaluated_queries']}/{report['answerable_queries']}")
    progress=report["annotation_metrics"]["annotation_progress"]
    print(f"Annotation progress: {progress:.2%}")
    if report["excluded_queries"]>0 or report["annotation_metrics"]["partially_evaluated_queries"]>0:
        print("WARNING: Results are preliminary.")
    analyze_query_quality(report["results"],args.k)
    analyze_frameworks(report["results"],args.k)
    analyze_latency(report["results"])
    analyze_thresholds(report)
    print_section("ANALYSIS COMPLETED")
if __name__=="__main__":
    main()
