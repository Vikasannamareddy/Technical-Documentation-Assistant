import argparse
import json
from pathlib import Path
from statistics import mean
from app.evaluation.paired_retrieval_evaluator import PairedRetrievalEvaluator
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
LATENCY_FIELDS=[
    "mean_ms",
    "median_ms",
    "p95_ms",
    "min_ms",
    "max_ms",
    "sample_count"
]
def parse_args():
    parser=argparse.ArgumentParser(
        description="Analyze four-method comparative reranking benchmark"
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Path to an existing reranking benchmark JSON report"
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Evaluation depth to analyze"
    )
    args=parser.parse_args()
    if args.k<=0:
        parser.error("K must be a positive integer")
    return args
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
    if not path.is_file():
        raise FileNotFoundError(
            f"Report not found: {path}"
        )
    with path.open(
        "r",
        encoding="utf-8"
    ) as file:
        report=json.load(file)
    validate_report(report)
    return report
def validate_report(report):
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
    if set(report["methods"])!=set(METHOD_NAMES):
        raise ValueError(
            "Report must contain all four retrieval methods"
        )
    if not report.get("results"):
        raise ValueError(
            "Benchmark results are missing"
        )
    if not report.get("paired_analysis"):
        raise ValueError(
            "Paired analysis is missing"
        )
    paired=report["paired_analysis"]
    if not paired["all_candidate_sets_equal"]:
        raise ValueError(
            "Candidate-set validation failed"
        )
    if paired["validated_queries"]!=report["total_queries"]:
        raise ValueError(
            "Not all queries passed paired validation"
        )
    for method in METHOD_NAMES:
        latency=report["methods"][method]["latency_metrics"]
        missing_fields=set(LATENCY_FIELDS)-set(latency)
        if missing_fields:
            raise ValueError(
                f"Missing latency fields for {method}: "
                f"{sorted(missing_fields)}"
            )
def print_benchmark_summary(report):
    print("="*110)
    print("RERANKING COMPARATIVE BENCHMARK ANALYSIS")
    print("="*110)
    print(f"Benchmark status: {report['benchmark_status']}")
    print(f"Evaluated at: {report.get('evaluated_at')}")
    print(f"Collection: {report.get('collection_name')}")
    print(f"Collection fingerprint: {report.get('collection_fingerprint')}")
    print(f"Total points: {report.get('total_points')}")
    print(f"Embedding model: {report.get('embedding_model')}")
    print(f"Embedding dimensions: {report.get('embedding_dimensions')}")
    print(f"Evaluation K values: {report['k_values']}")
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
    print(
        f"Complete queries: "
        f"{annotations['complete_queries']}"
    )
    print(
        f"All retrieved documents judged: "
        f"{annotations['all_retrieved_documents_judged']}"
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
def print_reranker_configuration(report):
    print("\n"+"="*110)
    print("RERANKER CONFIGURATION")
    print("="*110)
    configuration=report["configuration"]["reranked"]
    for name,value in configuration.items():
        if isinstance(value,float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")
def get_aggregate_metrics(report,method,k):
    metrics=report["methods"][method]["aggregate_metrics"]
    if metrics is None:
        return None
    result=metrics.get(
        str(k),
        metrics.get(k)
    )
    if result is None:
        raise ValueError(
            f"No aggregate metrics available for {method} at K={k}"
        )
    return result
def print_method_comparison(report,k):
    print("\n"+"="*110)
    print(f"RETRIEVAL QUALITY COMPARISON AT K={k}")
    print("="*110)
    print(
        f"{'Metric':<28}"
        f"{'Semantic':>16}"
        f"{'BM25':>16}"
        f"{'Hybrid':>16}"
        f"{'Reranked':>16}"
    )
    print("-"*110)
    for metric in METRIC_NAMES:
        values=[]
        for method in METHOD_NAMES:
            metrics=get_aggregate_metrics(
                report,
                method,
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
def print_best_methods(report,k):
    print("\n"+"="*110)
    print(f"BEST RETRIEVAL METHODS AT K={k}")
    print("="*110)
    for metric in METRIC_NAMES:
        values={}
        for method in METHOD_NAMES:
            metrics=get_aggregate_metrics(
                report,
                method,
                k
            )
            if metrics is not None:
                values[method]=metrics[metric]
        if not values:
            print(f"{metric:<28} | N/A")
            continue
        best_value=max(values.values())
        best_methods=[
            method
            for method,value in values.items()
            if abs(value-best_value)<=1e-9
        ]
        print(
            f"{metric:<28} | "
            f"Best={', '.join(best_methods)} | "
            f"Value={best_value:.4f}"
        )
def print_metric_improvements(report,k):
    print("\n"+"="*110)
    print(f"HYBRID VS RERANKED IMPROVEMENTS AT K={k}")
    print("="*110)
    hybrid=get_aggregate_metrics(
        report,
        "hybrid",
        k
    )
    reranked=get_aggregate_metrics(
        report,
        "reranked",
        k
    )
    if hybrid is None or reranked is None:
        print("No eligible ranking queries.")
        return
    print(
        f"{'Metric':<28}"
        f"{'Hybrid':>12}"
        f"{'Reranked':>12}"
        f"{'Absolute':>12}"
        f"{'Relative':>12}"
        f"{'Status':>14}"
    )
    print("-"*110)
    for metric in METRIC_NAMES:
        delta=PairedRetrievalEvaluator.calculate_metric_delta(
            hybrid[metric],
            reranked[metric]
        )
        relative=delta["relative_change_percent"]
        absolute=delta["absolute_change"]
        relative_text=(
            f"{relative:+.2f}%"
            if relative is not None
            else "N/A"
        )
        if absolute>1e-9:
            status="IMPROVED"
        elif absolute<-1e-9:
            status="DEGRADED"
        else:
            status="UNCHANGED"
        print(
            f"{metric:<28}"
            f"{delta['before']:>12.4f}"
            f"{delta['after']:>12.4f}"
            f"{absolute:>+12.4f}"
            f"{relative_text:>12}"
            f"{status:>14}"
        )
def print_latency_comparison(report):
    print("\n"+"="*110)
    print("LATENCY COMPARISON")
    print("="*110)
    print(
        f"{'Method':<15}"
        f"{'Mean(ms)':>15}"
        f"{'Median(ms)':>15}"
        f"{'P95(ms)':>15}"
        f"{'Min(ms)':>15}"
        f"{'Max(ms)':>15}"
        f"{'Samples':>10}"
    )
    print("-"*110)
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
    mean_overhead=(
        reranked["mean_ms"]
        -hybrid["mean_ms"]
    )
    p95_overhead=(
        reranked["p95_ms"]
        -hybrid["p95_ms"]
    )
    print(
        f"\nObserved mean latency difference: "
        f"{mean_overhead:.3f} ms"
    )
    print(
        f"Observed P95 latency difference: "
        f"{p95_overhead:.3f} ms"
    )
    if hybrid["mean_ms"]>0:
        multiplier=(
            reranked["mean_ms"]
            /hybrid["mean_ms"]
        )
        relative_overhead=(
            mean_overhead
            /hybrid["mean_ms"]
            *100
        )
        print(
            f"Mean latency multiplier: "
            f"{multiplier:.2f}x"
        )
        print(
            f"Relative mean latency change: "
            f"{relative_overhead:+.2f}%"
        )
    if hybrid["p95_ms"]>0:
        print(
            f"P95 latency multiplier: "
            f"{reranked['p95_ms']/hybrid['p95_ms']:.2f}x"
        )
    fastest_method=min(
        METHOD_NAMES,
        key=lambda method:report["methods"][method]["latency_metrics"]["mean_ms"]
    )
    print(f"Fastest retrieval method: {fastest_method}")
    print(f"Latency scope: {report.get('latency_scope')}")
    print(f"Measured retrieval depth: {max(report['k_values'])}")
def print_rank_movement_analysis(report,k):
    print("\n"+"="*110)
    print(f"RANK MOVEMENT ANALYSIS AT K={k}")
    print("="*110)
    queries=report["paired_analysis"]["queries"]
    if not queries:
        print("No paired queries available.")
        return
    promoted_counts=[]
    removed_counts=[]
    overlaps=[]
    jaccard_scores=[]
    changed_queries=0
    changed_membership_queries=0
    changed_top_one=0
    print(
        f"{'Query ID':<12}"
        f"{'Candidates':>12}"
        f"{'Promoted':>12}"
        f"{'Removed':>12}"
        f"{'Overlap':>12}"
        f"{'Jaccard':>12}"
        f"{'Changed':>12}"
    )
    print("-"*110)
    for entry in queries:
        changes=entry["top_k_changes"][str(k)]
        promoted_counts.append(
            changes["promoted_count"]
        )
        removed_counts.append(
            changes["removed_count"]
        )
        overlaps.append(
            changes["overlap_count"]
        )
        jaccard_scores.append(
            changes["jaccard_similarity"]
        )
        changed=not changes["exact_order_match"]
        changed_queries+=int(changed)
        changed_membership_queries+=int(
            changes["promoted_count"]>0
            or changes["removed_count"]>0
        )
        top_one=entry["top_k_changes"].get("1")
        if top_one is not None:
            changed_top_one+=int(
                not top_one["exact_order_match"]
            )
        print(
            f"{entry['query_id']:<12}"
            f"{entry['candidate_count']:>12}"
            f"{changes['promoted_count']:>12}"
            f"{changes['removed_count']:>12}"
            f"{changes['overlap_count']:>12}"
            f"{changes['jaccard_similarity']:>12.4f}"
            f"{str(changed):>12}"
        )
    print(
        f"\nAverage promoted documents: "
        f"{mean(promoted_counts):.3f}"
    )
    print(
        f"Average removed documents: "
        f"{mean(removed_counts):.3f}"
    )
    print(
        f"Average overlap count: "
        f"{mean(overlaps):.3f}"
    )
    print(
        f"Mean Jaccard similarity: "
        f"{mean(jaccard_scores):.4f}"
    )
    print(
        f"Queries with changed ranking: "
        f"{changed_queries}/{len(queries)}"
    )
    print(
        f"Queries with changed top-K membership: "
        f"{changed_membership_queries}/{len(queries)}"
    )
    if 1 in report["k_values"]:
        print(
            f"Queries with changed top-1 document: "
            f"{changed_top_one}/{len(queries)}"
        )
def print_query_quality_analysis(report,k):
    print("\n"+"="*110)
    print(f"QUERY-LEVEL QUALITY ANALYSIS AT K={k}")
    print("="*110)
    results=[]
    for entry in report["results"]:
        if not entry["eligible_for_ranking_metrics"]:
            continue
        hybrid=entry["methods"]["hybrid"]["metrics"][str(k)]
        reranked=entry["methods"]["reranked"]["metrics"][str(k)]
        results.append({
            "query_id":entry["query_id"],
            "query":entry["query"],
            "annotation_complete":entry["annotation_complete"],
            "hybrid_ndcg":hybrid["ndcg"],
            "reranked_ndcg":reranked["ndcg"],
            "ndcg_delta":reranked["ndcg"]-hybrid["ndcg"],
            "hybrid_recall":hybrid["recall"],
            "reranked_recall":reranked["recall"],
            "hybrid_mrr":hybrid["reciprocal_rank"],
            "reranked_mrr":reranked["reciprocal_rank"]
        })
    if not results:
        print("No eligible queries for quality analysis.")
        return
    results.sort(
        key=lambda item:item["ndcg_delta"]
    )
    improved=0
    degraded=0
    unchanged=0
    for result in results:
        delta=result["ndcg_delta"]
        if delta>1e-9:
            improved+=1
            status="IMPROVED"
        elif delta<-1e-9:
            degraded+=1
            status="DEGRADED"
        else:
            unchanged+=1
            status="UNCHANGED"
        print("\n"+"-"*110)
        print(f"Query ID: {result['query_id']}")
        print(f"Query: {result['query']}")
        print(
            f"Annotation complete: "
            f"{result['annotation_complete']}"
        )
        print(
            f"nDCG: {result['hybrid_ndcg']:.4f} -> "
            f"{result['reranked_ndcg']:.4f}"
        )
        print(
            f"Recall: {result['hybrid_recall']:.4f} -> "
            f"{result['reranked_recall']:.4f}"
        )
        print(
            f"Reciprocal rank: {result['hybrid_mrr']:.4f} -> "
            f"{result['reranked_mrr']:.4f}"
        )
        print(f"nDCG change: {delta:+.4f}")
        print(f"Status: {status}")
    print("\n"+"-"*110)
    print(f"Eligible queries: {len(results)}")
    print(f"Improved queries: {improved}")
    print(f"Degraded queries: {degraded}")
    print(f"Unchanged queries: {unchanged}")
    print(
        f"Mean nDCG change: "
        f"{mean(item['ndcg_delta'] for item in results):+.4f}"
    )
def print_out_of_domain_analysis(report,k):
    print("\n"+"="*110)
    print(f"OUT-OF-DOMAIN RETRIEVAL ANALYSIS AT K={k}")
    print("="*110)
    for method in METHOD_NAMES:
        metrics=report["methods"][method]["out_of_domain_metrics"]
        if metrics is None:
            continue
        result=metrics.get(
            str(k),
            metrics.get(k)
        )
        if result is None:
            continue
        print(f"\nMethod: {method}")
        for name,value in result.items():
            if isinstance(value,float):
                print(f"  {name}: {value:.4f}")
            else:
                print(f"  {name}: {value}")
    print(
        "\nNon-empty retrieval for out-of-domain queries "
        "does not establish answerability."
    )
    print(
        "Unjudged documents must not be interpreted "
        "as confirmed irrelevant documents."
    )
def validate_full_depth_metrics(report):
    print("\n"+"="*110)
    print("FULL-DEPTH METRIC CONSISTENCY")
    print("="*110)
    max_k=max(report["k_values"])
    candidate_depth=report["configuration"]["reranked"]["candidate_top_k"]
    if max_k!=candidate_depth:
        print(
            "Validation skipped because evaluation depth "
            "does not match reranking candidate depth."
        )
        return
    hybrid=get_aggregate_metrics(
        report,
        "hybrid",
        max_k
    )
    reranked=get_aggregate_metrics(
        report,
        "reranked",
        max_k
    )
    if hybrid is None or reranked is None:
        print(
            "Validation skipped because no eligible "
            "ranking queries are available."
        )
        return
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
                f"Unexpected full-depth metric difference: {metric}"
            )
        print(
            f"{metric:<28} | "
            f"Hybrid={hybrid[metric]:.4f} | "
            f"Reranked={reranked[metric]:.4f} | "
            f"PASSED"
        )
    print(
        f"\nFull-depth metric consistency passed at K={max_k}."
    )
def print_quality_latency_tradeoff(report,k):
    print("\n"+"="*110)
    print(f"QUALITY VS LATENCY TRADE-OFF AT K={k}")
    print("="*110)
    hybrid=get_aggregate_metrics(
        report,
        "hybrid",
        k
    )
    reranked=get_aggregate_metrics(
        report,
        "reranked",
        k
    )
    if hybrid is None or reranked is None:
        print("No eligible queries for trade-off analysis.")
        return
    hybrid_latency=report["methods"]["hybrid"]["latency_metrics"]["mean_ms"]
    reranked_latency=report["methods"]["reranked"]["latency_metrics"]["mean_ms"]
    ndcg_delta=(
        reranked["mean_ndcg"]
        -hybrid["mean_ndcg"]
    )
    recall_delta=(
        reranked["mean_recall"]
        -hybrid["mean_recall"]
    )
    latency_delta=(
        reranked_latency
        -hybrid_latency
    )
    print(
        f"Hybrid nDCG@{k}: "
        f"{hybrid['mean_ndcg']:.4f}"
    )
    print(
        f"Reranked nDCG@{k}: "
        f"{reranked['mean_ndcg']:.4f}"
    )
    print(f"Absolute nDCG change: {ndcg_delta:+.4f}")
    print(f"Absolute recall change: {recall_delta:+.4f}")
    print(f"Hybrid mean latency: {hybrid_latency:.3f} ms")
    print(f"Reranked mean latency: {reranked_latency:.3f} ms")
    print(f"Mean latency difference: {latency_delta:+.3f} ms")
    if ndcg_delta>1e-9 and latency_delta>0:
        print(
            "\nObservation: Reranking improves nDCG "
            "but introduces additional latency."
        )
    elif ndcg_delta<-1e-9 and latency_delta>0:
        print(
            "\nObservation: Reranking reduces nDCG "
            "and increases latency."
        )
    elif ndcg_delta>1e-9 and latency_delta<=0:
        print(
            "\nObservation: Reranking improves nDCG "
            "without increasing observed mean latency."
        )
    elif ndcg_delta<-1e-9:
        print(
            "\nObservation: Reranking reduces nDCG."
        )
    else:
        print(
            "\nObservation: Reranking does not materially "
            "change measured nDCG."
        )
    if report["benchmark_status"]!="complete":
        print(
            "Decision deferred: Complete relevance annotations "
            "before selecting a production retrieval strategy."
        )
    else:
        print(
            "Review ranking quality, latency requirements "
            "and downstream answer quality before deployment."
        )
def print_evaluation_warnings(report):
    print("\n"+"="*110)
    print("EVALUATION LIMITATIONS")
    print("="*110)
    if report["benchmark_status"]!="complete":
        print("WARNING: Preliminary benchmark.")
        print(
            "Incomplete relevance judgments limit "
            "the reliability of quality comparisons."
        )
        print(
            f"Evaluated answerable queries: "
            f"{report['evaluated_queries']}/"
            f"{report['answerable_queries']}"
        )
        print(
            "Unjudged documents receive zero gain "
            "under the current evaluation policy."
        )
        print(
            "Do not treat preliminary metric changes "
            "as final production-quality improvements."
        )
    else:
        print(
            "Benchmark satisfies the current "
            "annotation completeness requirements."
        )
    print(
        "Recall is measured against known relevant documents "
        "in the annotated candidate pool."
    )
    print(
        "Latency measurements correspond to the maximum "
        "evaluation depth, not independently to each K."
    )
    print(
        "Hybrid and reranked retrieval were executed independently."
    )
    print(
        "Candidate-set equality validates membership, "
        "not the correctness of relevance judgments."
    )
    print(
        "Observed P95 latency is based on a limited query sample."
    )
def main():
    args=parse_args()
    report_path=(
        Path(args.report)
        if args.report
        else get_latest_report()
    )
    report=load_report(report_path)
    if args.k not in report["k_values"]:
        raise ValueError(
            f"K={args.k} is not available in the report. "
            f"Available values: {report['k_values']}"
        )
    print(f"Report: {report_path}")
    print_benchmark_summary(report)
    print_reranker_configuration(report)
    print_method_comparison(
        report,
        args.k
    )
    print_best_methods(
        report,
        args.k
    )
    print_metric_improvements(
        report,
        args.k
    )
    print_latency_comparison(report)
    print_rank_movement_analysis(
        report,
        args.k
    )
    print_query_quality_analysis(
        report,
        args.k
    )
    print_out_of_domain_analysis(
        report,
        args.k
    )
    validate_full_depth_metrics(report)
    print_quality_latency_tradeoff(
        report,
        args.k
    )
    print_evaluation_warnings(report)
    print("\n"+"="*110)
    print("BENCHMARK ANALYSIS COMPLETED SUCCESSFULLY")
    print("="*110)
    print("No retrieval or model inference was executed.")
if __name__=="__main__":
    main()
