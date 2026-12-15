import argparse
import json
import os
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
from app.core.config import get_settings
from app.embeddings.embedder import LocalEmbedder
from app.vector_store.qdrant_store import QdrantVectorStore
from app.evaluation.dataset import get_evaluation_queries
from app.evaluation.candidate_pool import CandidatePool,get_collection_fingerprint
def parse_arguments():
    parser=argparse.ArgumentParser(description="Generate retrieval annotation candidates")
    parser.add_argument("--semantic-top-k",type=int,default=10)
    parser.add_argument("--topic-top-k",type=int,default=5)
    parser.add_argument("--output",default="data/evaluation/candidates.json")
    parser.add_argument("--overwrite",action="store_true")
    return parser.parse_args()
def main():
    args=parse_arguments()
    if args.semantic_top_k<=0 or args.topic_top_k<=0:
        raise ValueError("Candidate limits must be greater than zero")
    output_path=Path(args.output)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError("Candidate file already exists. Use --overwrite only when intentionally rebuilding the pool.")
    start_time=perf_counter()
    original_collection=os.environ.get("QDRANT_COLLECTION_NAME")
    os.environ["QDRANT_COLLECTION_NAME"]="technical_documentation_v2"
    get_settings.cache_clear()
    store=None
    try:
        embedder=LocalEmbedder()
        store=QdrantVectorStore()
        store.validate_collection()
        if store.count_points()==0:
            raise ValueError("Collection is empty")
        fingerprint=get_collection_fingerprint(store)
        queries=get_evaluation_queries()
        embeddings=embedder.embed_texts([query.query for query in queries])
        pool=CandidatePool(embedder,store)
        results=[]
        total_candidates=0
        print("="*75)
        print("CANDIDATE POOL GENERATION")
        print("="*75)
        print(f"Collection: {store.collection_name}")
        print(f"Collection points: {store.count_points()}")
        print(f"Evaluation queries: {len(queries)}")
        print(f"Collection fingerprint: {fingerprint}")
        for query,embedding in zip(queries,embeddings,strict=True):
            result=pool.generate(
                query=query,
                query_vector=embedding,
                semantic_top_k=args.semantic_top_k,
                topic_top_k=args.topic_top_k
            )
            results.append(result)
            total_candidates+=len(result.candidates)
            print(f"{query.query_id} | Candidates: {len(result.candidates)} | {query.query}")
        if get_collection_fingerprint(store)!=fingerprint:
            raise RuntimeError("Collection changed during candidate generation")
        payload={
            "schema_version":1,
            "collection_name":store.collection_name,
            "collection_fingerprint":fingerprint,
            "embedding_model":embedder.model_name,
            "generated_at":datetime.now(timezone.utc).isoformat(),
            "semantic_top_k":args.semantic_top_k,
            "topic_top_k":args.topic_top_k,
            "total_queries":len(results),
            "total_candidates":total_candidates,
            "queries":[asdict(result) for result in results]
        }
        output_path.parent.mkdir(parents=True,exist_ok=True)
        temporary_path=output_path.with_suffix(".tmp")
        with temporary_path.open("w",encoding="utf-8") as file:
            json.dump(payload,file,indent=4,ensure_ascii=False)
        temporary_path.replace(output_path)
        print("="*75)
        print("GENERATION SUMMARY")
        print("="*75)
        print(f"Total queries: {len(results)}")
        print(f"Total candidates: {total_candidates}")
        print(f"Average candidates per query: {total_candidates/len(results):.2f}")
        print(f"Execution time: {perf_counter()-start_time:.3f}s")
        print(f"Output file: {output_path}")
    finally:
        if store is not None:
            store.close()
        if original_collection is None:
            os.environ.pop("QDRANT_COLLECTION_NAME",None)
        else:
            os.environ["QDRANT_COLLECTION_NAME"]=original_collection
        get_settings.cache_clear()
if __name__=="__main__":
    main()