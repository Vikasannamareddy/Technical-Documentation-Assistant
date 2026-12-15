import json
import os
import logging
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
from app.core.config import get_settings
from app.embeddings.embedder import LocalEmbedder
from app.vector_store.qdrant_store import QdrantVectorStore
from app.evaluation.dataset import get_evaluation_queries
from app.evaluation.retrieval_evaluator import RetrievalEvaluator
def evaluate_collection(collection_name,queries,query_vectors):
    os.environ["QDRANT_COLLECTION_NAME"]=collection_name
    get_settings.cache_clear()
    store=QdrantVectorStore()
    try:
        store.validate_collection()
        if store.count_points()==0:
            raise ValueError(f"Collection is empty: {collection_name}")
        store.search(query_vector=query_vectors[queries[0].query_id],top_k=5)
        evaluator=RetrievalEvaluator(store)
        print("="*75)
        print(f"EVALUATING COLLECTION: {collection_name}")
        print("="*75)
        return evaluator.evaluate(queries,query_vectors)
    finally:
        store.close()
        get_settings.cache_clear()
def print_comparison(baseline,expanded):
    print("="*90)
    print("RETRIEVAL QUALITY COMPARISON")
    print("="*90)
    print(f"{'Metric':<30}{'Baseline':>15}{'Expanded':>15}{'Change':>15}")
    print("-"*90)
    metrics=[
        ("Stored points",baseline.total_points,expanded.total_points),
        ("Hit Rate@1 (%)",baseline.hit_rate_at_1*100,expanded.hit_rate_at_1*100),
        ("Hit Rate@3 (%)",baseline.hit_rate_at_3*100,expanded.hit_rate_at_3*100),
        ("Hit Rate@5 (%)",baseline.hit_rate_at_5*100,expanded.hit_rate_at_5*100),
        ("MRR@5",baseline.mrr_at_5,expanded.mrr_at_5),
        ("Precision@5 (%)",baseline.precision_at_5*100,expanded.precision_at_5*100),
        ("Average top score",baseline.average_top_score,expanded.average_top_score),
        ("Average OOD score",baseline.average_ood_score,expanded.average_ood_score),
        ("Average latency (ms)",baseline.average_latency*1000,expanded.average_latency*1000),
        ("P95 latency (ms)",baseline.p95_latency*1000,expanded.p95_latency*1000)
    ]
    for name,old,new in metrics:
        print(f"{name:<30}{old:>15.4f}{new:>15.4f}{new-old:>+15.4f}")
    print("="*90)
def print_query_comparison(baseline,expanded):
    print("="*90)
    print("QUERY-WISE COMPARISON")
    print("="*90)
    for old,new in zip(baseline.results,expanded.results,strict=True):
        print(f"{old.query_id}: {old.query}")
        old_rank=next((i for i,value in enumerate(old.relevance,start=1) if value),None)
        new_rank=next((i for i,value in enumerate(new.relevance,start=1) if value),None)
        print(f"Baseline first relevant rank: {old_rank}")
        print(f"Expanded first relevant rank: {new_rank}")
        print(f"Baseline top score: {old.scores[0] if old.scores else 'N/A'}")
        print(f"Expanded top score: {new.scores[0] if new.scores else 'N/A'}")
        print(f"Expanded top source: {new.sources[0] if new.sources else 'N/A'}")
        print("-"*90)
def print_threshold_analysis(result):
    answerable=[item for item in result.results if item.answerable]
    ood=[item for item in result.results if not item.answerable]
    print("="*90)
    print(f"THRESHOLD ANALYSIS: {result.collection_name}")
    print("="*90)
    print(f"{'Threshold':<15}{'Answerable accepted':>25}{'Relevant retained':>25}{'OOD rejected':>20}")
    for threshold in [0.2,0.3,0.4,0.5,0.6,0.7]:
        accepted=sum(bool(item.scores) and item.scores[0]>=threshold for item in answerable)
        retained=sum(any(relevant and score>=threshold for relevant,score in zip(item.relevance,item.scores)) for item in answerable)
        rejected=sum(not item.scores or item.scores[0]<threshold for item in ood)
        print(f"{threshold:<15.2f}{accepted:>19}/{len(answerable):<5}{retained:>19}/{len(answerable):<5}{rejected:>14}/{len(ood):<5}")
def save_report(baseline,expanded,embedding_latency):
    directory=Path("data/processed/reports")
    directory.mkdir(parents=True,exist_ok=True)
    timestamp=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    path=directory/f"retrieval_evaluation_{timestamp}.json"
    report={
        "evaluated_at":datetime.now(timezone.utc).isoformat(),
        "evaluation_method":"keyword_group_heuristic",
        "top_k":5,
        "query_embedding_latency":embedding_latency,
        "baseline":asdict(baseline),
        "expanded":asdict(expanded)
    }
    temporary_path=path.with_suffix(".tmp")
    with temporary_path.open("w",encoding="utf-8") as file:
        json.dump(report,file,indent=4,ensure_ascii=False)
    temporary_path.replace(path)
    return path
def main():
    logging.basicConfig(level=logging.WARNING)
    queries=get_evaluation_queries()
    print("="*75)
    print("RETRIEVAL EVALUATION")
    print("="*75)
    print(f"Total questions: {len(queries)}")
    print(f"Answerable questions: {sum(query.answerable for query in queries)}")
    print(f"Out-of-domain questions: {sum(not query.answerable for query in queries)}")
    embedder=LocalEmbedder()
    start_time=perf_counter()
    embeddings=embedder.embed_texts([query.query for query in queries])
    embedding_latency=perf_counter()-start_time
    query_vectors={query.query_id:vector for query,vector in zip(queries,embeddings,strict=True)}
    print(f"Query embedding latency: {embedding_latency:.3f}s")
    original_collection=os.environ.get("QDRANT_COLLECTION_NAME")
    try:
        baseline=evaluate_collection("technical_documentation",queries,query_vectors)
        expanded=evaluate_collection("technical_documentation_v2",queries,query_vectors)
        print_comparison(baseline,expanded)
        print_query_comparison(baseline,expanded)
        print_threshold_analysis(baseline)
        print_threshold_analysis(expanded)
        path=save_report(baseline,expanded,embedding_latency)
        print(f"Evaluation report saved to: {path}")
    finally:
        if original_collection is None:
            os.environ.pop("QDRANT_COLLECTION_NAME",None)
        else:
            os.environ["QDRANT_COLLECTION_NAME"]=original_collection
        get_settings.cache_clear()
if __name__=="__main__":
    main()
