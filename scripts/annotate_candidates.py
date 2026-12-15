import argparse
import json
import random
from pathlib import Path
from app.evaluation.ground_truth import QueryGroundTruth,RelevanceJudgment
from app.evaluation.annotation_store import AnnotationStore
def parse_arguments():
    parser=argparse.ArgumentParser(description="Annotate retrieval candidates")
    parser.add_argument("--candidates",default="data/evaluation/candidates.json")
    parser.add_argument("--output",default="data/evaluation/ground_truth.json")
    parser.add_argument("--query-id",default=None)
    parser.add_argument("--limit",type=int,default=None)
    parser.add_argument("--review",action="store_true")
    return parser.parse_args()
def load_candidates(path:str)->dict:
    candidate_path=Path(path)
    if not candidate_path.exists():
        raise FileNotFoundError("Candidate file not found. Generate candidates first.")
    with candidate_path.open("r",encoding="utf-8") as file:
        payload=json.load(file)
    if payload.get("schema_version")!=1:
        raise ValueError("Unsupported candidate schema")
    if not payload.get("collection_fingerprint"):
        raise ValueError("Candidate fingerprint is missing")
    return payload
def display_candidate(query:dict,candidate:dict,current:int,total:int,existing:int|None)->None:
    print("\n"+"="*75)
    print(f"QUERY: {query['query_id']}")
    print(query["query"])
    print(f"Candidate: {current}/{total}")
    print(f"Source: {candidate['source']}")
    print(f"Chunk ID: {candidate['chunk_id']}")
    if existing is not None:
        print(f"Existing relevance grade: {existing}")
    print("-"*75)
    print(candidate["page_content"])
    print("-"*75)
    print("0 - Irrelevant")
    print("1 - Partially relevant")
    print("2 - Relevant")
    print("3 - Highly relevant")
    print("s - Skip")
    print("q - Save and quit")
def get_grade()->str:
    while True:
        choice=input("Enter relevance grade: ").strip().lower()
        if choice in {"0","1","2","3","s","q"}:
            return choice
        print("Invalid choice. Enter 0, 1, 2, 3, s or q.")
def main():
    args=parse_arguments()
    if args.limit is not None and args.limit<=0:
        raise ValueError("Limit must be greater than zero")
    payload=load_candidates(args.candidates)
    store=AnnotationStore(
        path=args.output,
        collection_name=payload["collection_name"],
        collection_fingerprint=payload["collection_fingerprint"]
    )
    ground_truth=store.load()
    existing_queries={query.query_id:query for query in ground_truth}
    queries=payload["queries"]
    if args.query_id:
        queries=[query for query in queries if query["query_id"].lower()==args.query_id.lower()]
    if not queries:
        raise ValueError("No matching evaluation queries found")
    completed=0
    try:
        for query in queries:
            query_id=query["query_id"]
            annotation=existing_queries.get(query_id)
            if annotation is None:
                annotation=QueryGroundTruth(
                    query_id=query_id,
                    query=query["query"],
                    answerable=query["answerable"]
                )
                ground_truth.append(annotation)
                existing_queries[query_id]=annotation
            elif annotation.query!=query["query"] or annotation.answerable!=query["answerable"]:
                raise ValueError(f"Evaluation query changed: {query_id}")
            candidates=list(query["candidates"])
            random.Random(query_id).shuffle(candidates)
            for index,candidate in enumerate(candidates,start=1):
                existing=annotation.get_relevance(candidate["chunk_id"])
                if existing is not None and not args.review:
                    continue
                display_candidate(query,candidate,index,len(candidates),existing)
                choice=get_grade()
                if choice=="q":
                    print("Annotations saved. Exiting.")
                    return
                if choice=="s":
                    continue
                notes=input("Optional notes: ").strip()
                judgment=RelevanceJudgment(
                    query_id=query_id,
                    chunk_id=candidate["chunk_id"],
                    relevance=int(choice),
                    source=candidate["source"],
                    notes=notes
                )
                annotation.add_judgment(judgment)
                store.save(ground_truth)
                completed+=1
                print(f"Judgment saved | Session total: {completed}")
                if args.limit is not None and completed>=args.limit:
                    print("Session annotation limit reached.")
                    return
    except (KeyboardInterrupt,EOFError):
        print("\nAnnotation session interrupted. Previously saved judgments are preserved.")
    finally:
        print(f"Judgments saved during this session: {completed}")
        print(f"Annotation file: {args.output}")
if __name__=="__main__":
    main()