import os
import json
import argparse
from pathlib import Path
from datetime import datetime,timezone
from time import perf_counter
from app.core.config import get_settings
from app.vector_store.qdrant_store import QdrantVectorStore
from app.retrieval.bm25_retriever import BM25Retriever
from app.evaluation.pool_merger import merge_retrieval_candidates
from app.evaluation.candidate_pool import get_collection_fingerprint
from app.evaluation.annotation_store import AnnotationStore
from app.evaluation.dataset import get_evaluation_queries
def validate_pool(pool,collection_name,fingerprint):
    if pool.get("schema_version")!=1:
        raise ValueError("Unsupported candidate pool schema")
    if pool.get("collection_name")!=collection_name:
        raise ValueError("Candidate pool collection mismatch")
    if pool.get("collection_fingerprint")!=fingerprint:
        raise ValueError("Candidate pool fingerprint mismatch")
    expected_queries={
        query.query_id:query
        for query in get_evaluation_queries()
    }
    seen_query_ids=set()
    for entry in pool["queries"]:
        query_id=entry["query_id"]
        if query_id in seen_query_ids:
            raise ValueError(f"Duplicate query ID: {query_id}")
        seen_query_ids.add(query_id)
        if query_id not in expected_queries:
            raise ValueError(f"Unknown query ID: {query_id}")
        expected=expected_queries[query_id]
        if entry["query"]!=expected.query:
            raise ValueError(f"Query text mismatch: {query_id}")
        if entry["answerable"]!=expected.answerable:
            raise ValueError(f"Answerability mismatch: {query_id}")
        candidate_ids=[
            candidate["chunk_id"]
            for candidate in entry["candidates"]
        ]
        if len(candidate_ids)!=len(set(candidate_ids)):
            raise ValueError(f"Duplicate candidates: {query_id}")
    if seen_query_ids!=set(expected_queries):
        raise ValueError("Candidate pool query set mismatch")
def validate_existing_annotations(pool,annotations):
    pool_queries={
        entry["query_id"]:entry
        for entry in pool["queries"]
    }
    for annotation in annotations:
        entry=pool_queries.get(annotation.query_id)
        if entry is None:
            raise ValueError(f"Annotation query missing: {annotation.query_id}")
        if annotation.query!=entry["query"]:
            raise ValueError(f"Annotation query mismatch: {annotation.query_id}")
        if annotation.answerable!=entry["answerable"]:
            raise ValueError(f"Annotation answerability mismatch: {annotation.query_id}")
        candidate_ids={
            candidate["chunk_id"]
            for candidate in entry["candidates"]
        }
        annotation_ids=set(annotation.get_relevance_map())
        if not annotation_ids.issubset(candidate_ids):
            raise ValueError(f"Annotated candidates missing: {annotation.query_id}")
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--candidates",default="data/evaluation/candidates.json")
    parser.add_argument("--ground-truth",default="data/evaluation/ground_truth.json")
    parser.add_argument("--top-k",type=int,default=5)
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    if args.top_k<=0:
        raise ValueError("top-k must be positive")
    candidate_path=Path(args.candidates)
    if not candidate_path.exists():
        raise FileNotFoundError(candidate_path)
    original_bytes=candidate_path.read_bytes()
    pool=json.loads(original_bytes)
    ground_truth_path=Path(args.ground_truth)
    original_ground_truth=ground_truth_path.read_bytes() if ground_truth_path.exists() else None
    previous_collection=os.environ.get("QDRANT_COLLECTION_NAME")
    os.environ["QDRANT_COLLECTION_NAME"]="technical_documentation_v2"
    get_settings.cache_clear()
    vector_store=None
    try:
        start_time=perf_counter()
        vector_store=QdrantVectorStore()
        retriever=BM25Retriever(vector_store)
        retriever.initialize()
        fingerprint=retriever.collection_fingerprint
        validate_pool(
            pool,
            vector_store.collection_name,
            fingerprint
        )
        annotation_store=AnnotationStore(
            path=args.ground_truth,
            collection_name=vector_store.collection_name,
            collection_fingerprint=fingerprint
        )
        annotations=annotation_store.load()
        validate_existing_annotations(pool,annotations)
        old_total=sum(
            len(entry["candidates"])
            for entry in pool["queries"]
        )
        old_annotation_count=sum(
            len(annotation.judgments)
            for annotation in annotations
        )
        added_total=0
        print("="*80)
        print("BM25 CANDIDATE POOL EXPANSION")
        print("="*80)
        for entry in pool["queries"]:
            results=retriever.retrieve(
                entry["query"],
                top_k=args.top_k
            )
            old_count=len(entry["candidates"])
            merged,added_count=merge_retrieval_candidates(
                existing_candidates=entry["candidates"],
                retrieved_documents=results,
                retrieval_method="bm25"
            )
            entry["candidates"]=merged
            added_total+=added_count
            print(
                f"{entry['query_id']} | "
                f"Previous: {old_count} | "
                f"BM25: {len(results)} | "
                f"New: {added_count} | "
                f"Total: {len(merged)}"
            )
        new_total=sum(
            len(entry["candidates"])
            for entry in pool["queries"]
        )
        if new_total!=old_total+added_total:
            raise RuntimeError("Candidate count consistency failure")
        validate_existing_annotations(pool,annotations)
        if get_collection_fingerprint(vector_store)!=fingerprint:
            raise RuntimeError("Collection changed during candidate expansion")
        if candidate_path.read_bytes()!=original_bytes:
            raise RuntimeError("Candidate file changed during expansion")
        current_ground_truth=ground_truth_path.read_bytes() if ground_truth_path.exists() else None
        if current_ground_truth!=original_ground_truth:
            raise RuntimeError("Ground truth changed during expansion")
        pool["total_candidates"]=new_total
        pool["bm25_top_k"]=args.top_k
        pool["bm25_configuration"]={
            "k1":retriever.index.k1,
            "b":retriever.index.b,
            "expand_identifiers":retriever.index.tokenizer.expand_identifiers
        }
        pool["updated_at"]=datetime.now(timezone.utc).isoformat()
        if not args.dry_run:
            temporary_path=candidate_path.with_suffix(".json.tmp")
            temporary_path.write_text(
                json.dumps(pool,indent=2,ensure_ascii=False),
                encoding="utf-8"
            )
            temporary_path.replace(candidate_path)
        elapsed=perf_counter()-start_time
        print("\n"+"="*80)
        print("EXPANSION SUMMARY")
        print("="*80)
        print(f"Queries: {len(pool['queries'])}")
        print(f"Previous candidates: {old_total}")
        print(f"New BM25 candidates: {added_total}")
        print(f"Total candidates: {new_total}")
        print(f"Preserved annotations: {old_annotation_count}")
        print(f"Remaining annotations: {new_total-old_annotation_count}")
        print(f"Execution time: {elapsed:.4f} seconds")
        if args.dry_run:
            print("Dry run completed. No files modified.")
        else:
            print(f"Updated candidate pool: {candidate_path}")
            print("Existing ground truth preserved.")
    finally:
        if vector_store is not None:
            vector_store.close()
        if previous_collection is None:
            os.environ.pop("QDRANT_COLLECTION_NAME",None)
        else:
            os.environ["QDRANT_COLLECTION_NAME"]=previous_collection
        get_settings.cache_clear()
if __name__=="__main__":
    main()
