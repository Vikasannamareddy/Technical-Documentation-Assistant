
import json
from pathlib import Path
from collections import Counter
from app.evaluation.annotation_store import AnnotationStore
def main():
    candidate_path=Path("data/evaluation/candidates.json")
    if not candidate_path.exists():
        raise FileNotFoundError("Generate candidates first")
    with candidate_path.open("r",encoding="utf-8") as file:
        payload=json.load(file)
    store=AnnotationStore(
        collection_name=payload["collection_name"],
        collection_fingerprint=payload["collection_fingerprint"]
    )
    ground_truth=store.load()
    annotations={query.query_id:query for query in ground_truth}
    total_candidates=0
    total_annotated=0
    completed_queries=0
    grade_counts=Counter()
    queries_without_relevant=[]
    print("="*75)
    print("ANNOTATION PROGRESS REPORT")
    print("="*75)
    for query in payload["queries"]:
        query_id=query["query_id"]
        candidate_ids={candidate["chunk_id"] for candidate in query["candidates"]}
        annotation=annotations.get(query_id)
        relevance_map=annotation.get_relevance_map() if annotation else {}
        reviewed_ids=candidate_ids.intersection(relevance_map)
        candidate_count=len(candidate_ids)
        reviewed_count=len(reviewed_ids)
        relevant_count=sum(relevance_map[chunk_id]>=2 for chunk_id in reviewed_ids)
        total_candidates+=candidate_count
        total_annotated+=reviewed_count
        for chunk_id in reviewed_ids:
            grade_counts[relevance_map[chunk_id]]+=1
        progress=reviewed_count/candidate_count*100 if candidate_count else 0
        if candidate_count>0 and reviewed_count==candidate_count:
            completed_queries+=1
            if query["answerable"] and relevant_count==0:
                queries_without_relevant.append(query_id)
        print(f"{query_id} | Reviewed: {reviewed_count}/{candidate_count} | Relevant: {relevant_count} | Progress: {progress:.1f}%")
    print("="*75)
    print("OVERALL PROGRESS")
    print("="*75)
    progress=total_annotated/total_candidates*100 if total_candidates else 0
    print(f"Total queries: {len(payload['queries'])}")
    print(f"Completed queries: {completed_queries}")
    print(f"Total candidates: {total_candidates}")
    print(f"Annotated candidates: {total_annotated}")
    print(f"Remaining candidates: {total_candidates-total_annotated}")
    print(f"Annotation progress: {progress:.2f}%")
    print("="*75)
    print("RELEVANCE DISTRIBUTION")
    print("="*75)
    for grade in range(4):
        count=grade_counts[grade]
        percentage=count/total_annotated*100 if total_annotated else 0
        print(f"Grade {grade}: {count} | {percentage:.2f}%")
    print("="*75)
    print("ANSWERABLE QUERIES WITHOUT RELEVANT CANDIDATES")
    print("="*75)
    if queries_without_relevant:
        for query_id in queries_without_relevant:
            print(query_id)
        print("Consider expanding the candidate pool for these queries.")
    else:
        print("None among fully reviewed answerable queries.")
if __name__=="__main__":
    main()
