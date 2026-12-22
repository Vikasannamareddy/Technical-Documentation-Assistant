import json
from datetime import datetime,timezone
from pathlib import Path
from app.embeddings.embedder import LocalEmbedder
from app.vector_store.qdrant_store import QdrantVectorStore
from app.retrieval.semantic_retriever import SemanticRetriever
from app.retrieval.relevance_gate import best_semantic_score
from app.evaluation.candidate_pool import get_collection_fingerprint
CALIBRATION_QUERIES=[
    ("How do you define a function in Python?",True),
    ("How does a Python for loop work?",True),
    ("How do Python dictionaries store key value pairs?",True),
    ("How does inheritance work in Python classes?",True),
    ("How do you create your first FastAPI endpoint?",True),
    ("How do path parameters work in FastAPI?",True),
    ("How do you return HTTP errors in FastAPI?",True),
    ("How do you configure CORS in FastAPI?",True),
    ("How do I cook chicken biryani?",False),
    ("What causes earthquakes?",False),
    ("How do I grow mango trees?",False),
    ("How do I prepare chocolate cake?",False),
    ("How do I repair a bicycle tire?",False),
    ("How do you define routes in Ruby on Rails?",False),
    ("How do you configure Spring Boot controllers?",False)
]
VALIDATION_QUERIES=[
    ("How do you create a list comprehension in Python?",True),
    ("How do you handle exceptions using try and except in Python?",True),
    ("How does defaultdict work in Python collections?",True),
    ("How do you define optional query parameters in FastAPI?",True),
    ("How do you validate a JSON request body using Pydantic?",True),
    ("How do you execute background tasks in FastAPI?",True),
    ("What are the rules of cricket?",False),
    ("How do plants perform photosynthesis?",False),
    ("How do I bake bread at home?",False),
    ("How do I configure dependency injection in Angular?",False),
    ("How do I create an Android application using Kotlin?",False),
    ("How do I calculate the area of a triangle?",False)
]
def collect_scores(retriever,queries,split):
    results=[]
    for query,in_scope in queries:
        documents=retriever.retrieve(
            query=query,
            top_k=1,
            source=None
        )
        score=best_semantic_score(documents)
        results.append({
            "split":split,
            "query":query,
            "in_scope":in_scope,
            "score":score,
            "top_document_preview":(
                documents[0].page_content[:300]
                if documents else None
            )
        })
        score_text=(
            f"{score:.6f}"
            if score is not None
            else "None"
        )
        print(
            f"{split:12} | {str(in_scope):5} | "
            f"{score_text:10} | {query}"
        )
    return results
def choose_threshold(results,margin=0.02):
    positive_results=[
        result
        for result in results
        if result["in_scope"]
    ]
    if not positive_results:
        raise ValueError(
            "Calibration requires in-scope queries"
        )
    if any(
        result["score"] is None
        for result in positive_results
    ):
        raise ValueError(
            "An in-scope calibration query returned no documents"
        )
    minimum_score=min(
        result["score"]
        for result in positive_results
    )
    return max(-1.0,minimum_score-margin)
def evaluate_threshold(results,threshold):
    tp=0
    tn=0
    fp=0
    fn=0
    for result in results:
        accepted=(
            result["score"] is not None
            and result["score"]>=threshold
        )
        result["accepted"]=accepted
        if result["in_scope"] and accepted:
            tp+=1
        elif not result["in_scope"] and not accepted:
            tn+=1
        elif not result["in_scope"] and accepted:
            fp+=1
        else:
            fn+=1
    return {
        "total_queries":len(results),
        "true_positives":tp,
        "true_negatives":tn,
        "false_positives":fp,
        "false_negatives":fn,
        "in_scope_retention":(
            tp/(tp+fn)
            if tp+fn else 0.0
        ),
        "out_of_domain_rejection":(
            tn/(tn+fp)
            if tn+fp else 0.0
        ),
        "accuracy":(
            (tp+tn)/len(results)
            if results else 0.0
        )
    }
def main():
    print("="*90)
    print("SEMANTIC RELEVANCE GATE CALIBRATION")
    print("="*90)
    vector_store=QdrantVectorStore()
    try:
        vector_store.validate_collection()
        fingerprint=get_collection_fingerprint(
            vector_store
        )
        print(f"Collection: {vector_store.collection_name}")
        print(f"Points: {vector_store.count_points()}")
        print(f"Fingerprint: {fingerprint}")
        embedder=LocalEmbedder()
        retriever=SemanticRetriever(
            embedder=embedder,
            vector_store=vector_store
        )
        calibration=collect_scores(
            retriever,
            CALIBRATION_QUERIES,
            "calibration"
        )
        threshold=choose_threshold(calibration)
        calibration_metrics=evaluate_threshold(
            calibration,
            threshold
        )
        validation=collect_scores(
            retriever,
            VALIDATION_QUERIES,
            "validation"
        )
        validation_metrics=evaluate_threshold(
            validation,
            threshold
        )
        recommended_for_trial=(
            calibration_metrics["true_negatives"]>0
            and validation_metrics["false_negatives"]==0
            and validation_metrics["true_negatives"]>0
        )
        print("="*90)
        print(f"Candidate threshold: {threshold:.8f}")
        print("CALIBRATION METRICS")
        print(json.dumps(calibration_metrics,indent=2))
        print("HELD-OUT VALIDATION METRICS")
        print(json.dumps(validation_metrics,indent=2))
        print(f"Recommended for trial: {recommended_for_trial}")
        report={
            "collection_name":vector_store.collection_name,
            "collection_fingerprint":fingerprint,
            "threshold":threshold,
            "recommended_for_trial":recommended_for_trial,
            "calibration_metrics":calibration_metrics,
            "validation_metrics":validation_metrics,
            "calibration_results":calibration,
            "validation_results":validation
        }
        report_directory=Path(
            "data/processed/reports"
        )
        report_directory.mkdir(
            parents=True,
            exist_ok=True
        )
        timestamp=datetime.now(timezone.utc).strftime(
            "%Y%m%d_%H%M%S_%f"
        )
        report_path=report_directory/(
            f"relevance_gate_{timestamp}.json"
        )
        with report_path.open("w",encoding="utf-8") as file:
            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False
            )
        print(f"Report saved: {report_path}")
        if recommended_for_trial:
            print(
                f"Trial configuration: RELEVANCE_GATE_MIN_SCORE={threshold!r}"
            )
        else:
            print(
                "Keep the gate disabled and investigate the errors."
            )
    finally:
        vector_store.close()
if __name__=="__main__":
    main()