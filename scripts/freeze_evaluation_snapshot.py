
import argparse
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path
from app.evaluation.annotation_store import AnnotationStore
from app.evaluation.dataset import get_evaluation_queries
def calculate_file_hash(path:Path)->str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
def parse_arguments():
    parser=argparse.ArgumentParser(description="Freeze evaluation dataset snapshot")
    parser.add_argument("--candidates",default="data/evaluation/candidates.json")
    parser.add_argument("--ground-truth",default="data/evaluation/ground_truth.json")
    parser.add_argument("--output",default="data/evaluation/snapshots/semantic_v1.json")
    parser.add_argument("--allow-partial",action="store_true")
    return parser.parse_args()
def main():
    args=parse_arguments()
    candidate_path=Path(args.candidates)
    ground_truth_path=Path(args.ground_truth)
    output_path=Path(args.output)
    if not candidate_path.is_file():
        raise FileNotFoundError("Candidate file does not exist")
    if not ground_truth_path.is_file():
        raise FileNotFoundError("Ground truth file does not exist")
    if output_path.exists():
        raise FileExistsError(f"Snapshot already exists: {output_path}")
    candidate_hash=calculate_file_hash(candidate_path)
    ground_truth_hash=calculate_file_hash(ground_truth_path)
    candidates=json.loads(candidate_path.read_text(encoding="utf-8"))
    if candidates.get("schema_version")!=1:
        raise ValueError("Unsupported candidate schema")
    collection_name=candidates["collection_name"]
    fingerprint=candidates["collection_fingerprint"]
    if not fingerprint:
        raise ValueError("Missing collection fingerprint")
    store=AnnotationStore(
        path=str(ground_truth_path),
        collection_name=collection_name,
        collection_fingerprint=fingerprint
    )
    ground_truth=store.load()
    annotations={item.query_id:item for item in ground_truth}
    expected_queries={item.query_id:item for item in get_evaluation_queries()}
    candidate_query_ids=[item["query_id"] for item in candidates["queries"]]
    if len(candidate_query_ids)!=len(set(candidate_query_ids)):
        raise ValueError("Duplicate candidate query IDs")
    if set(candidate_query_ids)!=set(expected_queries):
        raise ValueError("Candidate dataset mismatch")
    if not set(annotations).issubset(expected_queries):
        raise ValueError("Unknown annotation query IDs")
    total_candidates=0
    total_annotated=0
    complete_queries=0
    eligible_queries=0
    manifest_queries=[]
    for query in candidates["queries"]:
        query_id=query["query_id"]
        expected=expected_queries[query_id]
        if query["query"]!=expected.query or query["answerable"]!=expected.answerable:
            raise ValueError(f"Candidate query mismatch: {query_id}")
        chunk_ids=[item["chunk_id"] for item in query["candidates"]]
        candidate_ids=set(chunk_ids)
        if len(chunk_ids)!=len(candidate_ids):
            raise ValueError(f"Duplicate candidate chunks: {query_id}")
        annotation=annotations.get(query_id)
        if annotation is not None:
            if annotation.query!=expected.query or annotation.answerable!=expected.answerable:
                raise ValueError(f"Annotation query mismatch: {query_id}")
        relevance_map=annotation.get_relevance_map() if annotation else {}
        if not set(relevance_map).issubset(candidate_ids):
            raise ValueError(f"Annotation outside candidate pool: {query_id}")
        annotated_ids=candidate_ids.intersection(relevance_map)
        complete=bool(candidate_ids) and candidate_ids.issubset(relevance_map)
        known_relevant=sum(grade>=2 for grade in relevance_map.values())
        total_candidates+=len(candidate_ids)
        total_annotated+=len(annotated_ids)
        complete_queries+=int(complete)
        if query["answerable"] and complete and known_relevant>0:
            eligible_queries+=1
        manifest_queries.append({
            "query_id":query_id,
            "query":query["query"],
            "answerable":query["answerable"],
            "candidate_ids":sorted(candidate_ids),
            "relevance_map":relevance_map,
            "annotation_complete":complete,
            "known_relevant_count":known_relevant
        })
    if total_candidates==0:
        raise ValueError("Candidate pool is empty")
    progress=total_annotated/total_candidates
    answerable_queries=sum(item.answerable for item in expected_queries.values())
    complete_snapshot=(
        total_annotated==total_candidates
        and complete_queries==len(expected_queries)
        and eligible_queries==answerable_queries
    )
    if not complete_snapshot and not args.allow_partial:
        raise ValueError("Evaluation snapshot is incomplete. Finish annotations or use --allow-partial")
    if calculate_file_hash(candidate_path)!=candidate_hash:
        raise RuntimeError("Candidate file changed during snapshot creation")
    if calculate_file_hash(ground_truth_path)!=ground_truth_hash:
        raise RuntimeError("Ground truth file changed during snapshot creation")
    snapshot={
        "schema_version":1,
        "created_at":datetime.now(timezone.utc).isoformat(),
        "snapshot_status":"complete" if complete_snapshot else "preliminary",
        "collection_name":collection_name,
        "collection_fingerprint":fingerprint,
        "embedding_model":candidates["embedding_model"],
        "candidate_file_sha256":candidate_hash,
        "ground_truth_file_sha256":ground_truth_hash,
        "semantic_top_k":candidates["semantic_top_k"],
        "topic_top_k":candidates["topic_top_k"],
        "total_queries":len(manifest_queries),
        "total_candidates":total_candidates,
        "total_annotated":total_annotated,
        "annotation_progress":progress,
        "complete_queries":complete_queries,
        "eligible_answerable_queries":eligible_queries,
        "binary_relevance_threshold":2,
        "queries":manifest_queries
    }
    output_path.parent.mkdir(parents=True,exist_ok=True)
    temporary_path=output_path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(snapshot,indent=4,ensure_ascii=False),
        encoding="utf-8"
    )
    temporary_path.replace(output_path)
    print("="*75)
    print("EVALUATION SNAPSHOT CREATED")
    print("="*75)
    print(f"Status: {snapshot['snapshot_status']}")
    print(f"Collection: {collection_name}")
    print(f"Total queries: {len(manifest_queries)}")
    print(f"Total candidates: {total_candidates}")
    print(f"Annotated candidates: {total_annotated}")
    print(f"Annotation progress: {progress:.2%}")
    print(f"Eligible answerable queries: {eligible_queries}/{answerable_queries}")
    print(f"Snapshot: {output_path}")
if __name__=="__main__":
    main()
