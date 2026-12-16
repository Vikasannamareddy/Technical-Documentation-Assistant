import argparse
import json
import os
from pathlib import Path
from datetime import datetime,timezone
from time import perf_counter
from app.core.config import get_settings
from app.embeddings.embedder import LocalEmbedder
from app.vector_store.qdrant_store import QdrantVectorStore
from app.retrieval.semantic_retriever import SemanticRetriever
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.evaluation.candidate_pool import get_collection_fingerprint
from app.evaluation.pool_merger import merge_retrieval_candidates
from scripts.expand_bm25_candidates import validate_pool,validate_existing_annotations
from app.evaluation.annotation_store import AnnotationStore
def parse_arguments():
    parser=argparse.ArgumentParser(
        description="Expand shared retrieval evaluation candidate pool"
    )
    parser.add_argument(
        "--candidates",
        default="data/evaluation/candidates.json"
    )
    parser.add_argument(
        "--ground-truth",
        default="data/evaluation/ground_truth.json"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10
    )
    parser.add_argument(
        "--dry-run",
        action="store_true"
    )
    return parser.parse_args()
def atomic_write_json(path:Path,data:dict)->None:
    temporary_path=path.with_suffix(path.suffix+".tmp")
    try:
        with temporary_path.open("w",encoding="utf-8") as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2,
                allow_nan=False
            )
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
def count_candidates(pool:dict)->int:
    return sum(
        len(query["candidates"])
        for query in pool["queries"]
    )
def expand_pool(pool:dict,semantic_retriever,bm25_retriever,hybrid_retriever,top_k:int)->dict:
    statistics={
        "semantic":0,
        "bm25":0,
        "hybrid":0
    }
    total_queries=len(pool["queries"])
    for index,query_entry in enumerate(pool["queries"],start=1):
        query=query_entry["query"]
        query_id=query_entry["query_id"]
        candidates=query_entry["candidates"]
        original_count=len(candidates)
        semantic_documents=semantic_retriever.retrieve(
            query=query,
            top_k=top_k
        )
        candidates,semantic_added=merge_retrieval_candidates(
            existing_candidates=candidates,
            retrieved_documents=semantic_documents,
            retrieval_method="semantic"
        )
        bm25_documents=bm25_retriever.retrieve(
            query=query,
            top_k=top_k
        )
        candidates,bm25_added=merge_retrieval_candidates(
            existing_candidates=candidates,
            retrieved_documents=bm25_documents,
            retrieval_method="bm25"
        )
        hybrid_result=hybrid_retriever.retrieve_with_diagnostics(
            query=query,
            top_k=top_k
        )
        if hybrid_result.diagnostics.fallback_used:
            raise RuntimeError(
                "Fallback must not occur during candidate generation"
            )
        candidates,hybrid_added=merge_retrieval_candidates(
            existing_candidates=candidates,
            retrieved_documents=hybrid_result.documents,
            retrieval_method="hybrid"
        )
        query_entry["candidates"]=candidates
        statistics["semantic"]+=semantic_added
        statistics["bm25"]+=bm25_added
        statistics["hybrid"]+=hybrid_added
        print(f"\n[{index}/{total_queries}] {query_id}")
        print(f"Query: {query}")
        print(f"Previous candidates: {original_count}")
        print(f"New semantic candidates: {semantic_added}")
        print(f"New BM25 candidates: {bm25_added}")
        print(f"New hybrid candidates: {hybrid_added}")
        print(f"Total candidates: {len(candidates)}")
        print(f"Hybrid latency: {hybrid_result.diagnostics.total_latency_ms:.3f} ms")
    return statistics
def main():
    args=parse_arguments()
    if args.top_k<=0:
        raise ValueError("Top K must be positive")
    candidate_path=Path(args.candidates)
    ground_truth_path=Path(args.ground_truth)
    if not candidate_path.is_file():
        raise FileNotFoundError(candidate_path)
    if not ground_truth_path.is_file():
        raise FileNotFoundError(ground_truth_path)
    original_candidate_bytes=candidate_path.read_bytes()
    original_ground_truth_bytes=ground_truth_path.read_bytes()
    pool=json.loads(original_candidate_bytes.decode("utf-8"))
    original_count=count_candidates(pool)
    previous_collection=os.environ.get("QDRANT_COLLECTION_NAME")
    os.environ["QDRANT_COLLECTION_NAME"]="technical_documentation_v2"
    get_settings.cache_clear()
    vector_store=None
    start=perf_counter()
    try:
        print("="*80)
        print("SHARED EVALUATION CANDIDATE POOL EXPANSION")
        print("="*80)
        vector_store=QdrantVectorStore()
        vector_store.validate_collection()
        fingerprint=get_collection_fingerprint(vector_store)
        validate_pool(
            pool,
            vector_store.collection_name,
            fingerprint
        )
        annotation_store=AnnotationStore(
            path=str(ground_truth_path),
            collection_name=vector_store.collection_name,
            collection_fingerprint=fingerprint
        )
        annotations=annotation_store.load()
        validate_existing_annotations(pool,annotations)
        annotation_count=sum(
            len(query.judgments)
            for query in annotations
        )
        print(f"Collection: {vector_store.collection_name}")
        print(f"Total points: {vector_store.count_points()}")
        print(f"Corpus fingerprint: {fingerprint}")
        print(f"Existing candidates: {original_count}")
        print(f"Existing annotations: {annotation_count}")
        print(f"Top K: {args.top_k}")
        print(f"Dry run: {args.dry_run}")
        print("\nInitializing embedding model...")
        embedder=LocalEmbedder()
        semantic_retriever=SemanticRetriever(
            embedder=embedder,
            vector_store=vector_store
        )
        print("\nInitializing BM25...")
        bm25_retriever=BM25Retriever(
            vector_store=vector_store
        )
        bm25_retriever.initialize()
        hybrid_retriever=HybridRetriever.from_settings(
            semantic_retriever=semantic_retriever,
            bm25_retriever=bm25_retriever,
            semantic_top_k=args.top_k,
            bm25_top_k=args.top_k,
            default_top_k=args.top_k,
            semantic_weight=0.5,
            bm25_weight=0.5,
            rrf_k=60,
            enable_fallback=False
        )
        print("\nWarming up retrieval engines...")
        hybrid_retriever.retrieve("Python functions")
        statistics=expand_pool(
            pool=pool,
            semantic_retriever=semantic_retriever,
            bm25_retriever=bm25_retriever,
            hybrid_retriever=hybrid_retriever,
            top_k=args.top_k
        )
        final_count=count_candidates(pool)
        added_count=sum(statistics.values())
        if final_count!=original_count+added_count:
            raise RuntimeError("Candidate count mismatch")
        validate_pool(
            pool,
            vector_store.collection_name,
            fingerprint
        )
        validate_existing_annotations(pool,annotations)
        if get_collection_fingerprint(vector_store)!=fingerprint:
            raise RuntimeError("Corpus changed during candidate expansion")
        if candidate_path.read_bytes()!=original_candidate_bytes:
            raise RuntimeError("Candidate file changed during expansion")
        if ground_truth_path.read_bytes()!=original_ground_truth_bytes:
            raise RuntimeError("Ground truth changed during expansion")
        pool["total_candidates"]=final_count
        pool["semantic_top_k"]=args.top_k
        pool["bm25_top_k"]=args.top_k
        pool["hybrid_top_k"]=args.top_k
        pool["hybrid_configuration"]={
            "semantic_top_k":args.top_k,
            "bm25_top_k":args.top_k,
            "semantic_weight":0.5,
            "bm25_weight":0.5,
            "rrf_k":60,
            "fallback_enabled":False
        }
        pool["updated_at"]=datetime.now(timezone.utc).isoformat()
        print("\n"+"="*80)
        print("CANDIDATE EXPANSION SUMMARY")
        print("="*80)
        print(f"Total queries: {len(pool['queries'])}")
        print(f"Previous candidates: {original_count}")
        print(f"New semantic candidates: {statistics['semantic']}")
        print(f"New BM25 candidates: {statistics['bm25']}")
        print(f"New hybrid candidates: {statistics['hybrid']}")
        print(f"Total new candidates: {added_count}")
        print(f"Final candidates: {final_count}")
        print(f"Preserved annotations: {annotation_count}")
        print(f"Remaining annotations: {final_count-annotation_count}")
        print(f"Elapsed time: {perf_counter()-start:.3f} seconds")
        if args.dry_run:
            print("\nDry run completed. No evaluation files modified.")
        else:
            atomic_write_json(candidate_path,pool)
            print(f"\nExpanded candidate pool saved to: {candidate_path}")
        print("Ground truth preserved successfully.")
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
