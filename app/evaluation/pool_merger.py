from copy import deepcopy
from math import isfinite
from app.retrieval.retrieved_document import RetrievedDocument
def merge_retrieval_candidates(existing_candidates:list[dict],retrieved_documents:list[RetrievedDocument],retrieval_method:str)->tuple[list[dict],int]:
    if not isinstance(retrieval_method,str) or not retrieval_method.strip():
        raise ValueError("Retrieval method must be a non-empty string")
    candidate_map={}
    for candidate in existing_candidates:
        chunk_id=candidate["chunk_id"]
        if chunk_id in candidate_map:
            raise ValueError(f"Duplicate existing candidate: {chunk_id}")
        candidate_map[chunk_id]=deepcopy(candidate)
    added_count=0
    seen_retrieved_ids=set()
    for rank,document in enumerate(retrieved_documents,start=1):
        chunk_id=document.chunk_id
        if not isinstance(chunk_id,str) or not chunk_id.strip():
            raise ValueError("Retrieved document has an invalid chunk ID")
        if chunk_id in seen_retrieved_ids:
            raise ValueError(f"Duplicate retrieved document: {chunk_id}")
        seen_retrieved_ids.add(chunk_id)
        if not isfinite(document.score):
            raise ValueError(f"Invalid retrieval score: {chunk_id}")
        if chunk_id in candidate_map:
            candidate=candidate_map[chunk_id]
            if candidate["page_content"]!=document.page_content:
                raise ValueError(f"Candidate content mismatch: {chunk_id}")
            methods=candidate.setdefault("retrieval_methods",[])
            if retrieval_method not in methods:
                methods.append(retrieval_method)
        else:
            candidate={
                "chunk_id":chunk_id,
                "page_content":document.page_content,
                "source":document.metadata.get("source",""),
                "framework":document.metadata.get("framework",""),
                "topic":document.metadata.get("topic",""),
                "score":float(document.score),
                "retrieval_methods":[retrieval_method]
            }
            candidate_map[chunk_id]=candidate
            added_count+=1
        candidate.setdefault("retrieval_scores",{})[retrieval_method]=float(document.score)
        candidate.setdefault("retrieval_ranks",{})[retrieval_method]=rank
    return list(candidate_map.values()),added_count
