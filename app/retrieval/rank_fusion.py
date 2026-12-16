from copy import deepcopy
from math import isfinite
from heapq import nsmallest
from app.retrieval.retrieved_document import RetrievedDocument
class RankFusion:
    def __init__(self,k:int=60):
        if type(k) is not int or k<=0:
            raise ValueError("RRF constant must be a positive integer")
        self.k=k
    def _validate_top_k(self,top_k:int|None)->None:
        if top_k is not None:
            if type(top_k) is not int or top_k<=0:
                raise ValueError("Top K must be a positive integer")
    def _validate_rankings(self,rankings:dict[str,list[RetrievedDocument]])->None:
        if not isinstance(rankings,dict):
            raise TypeError("Rankings must be a dictionary")
        for method,documents in rankings.items():
            if not isinstance(method,str) or not method.strip():
                raise ValueError("Retrieval method must be a non-empty string")
            if not isinstance(documents,list):
                raise TypeError("Each ranking must be a list")
    def _resolve_weights(self,rankings:dict[str,list[RetrievedDocument]],weights:dict[str,float]|None)->dict[str,float]:
        if weights is None:
            return {method:1.0 for method in rankings}
        if not isinstance(weights,dict):
            raise TypeError("Weights must be a dictionary")
        if set(weights)!=set(rankings):
            raise ValueError("Weights must match retrieval methods")
        resolved_weights={}
        for method,weight in weights.items():
            if isinstance(weight,bool) or not isinstance(weight,(int,float)):
                raise ValueError("Retrieval weights must be numeric")
            if not isfinite(weight) or weight<0:
                raise ValueError("Retrieval weights must be finite and non-negative")
            resolved_weights[method]=float(weight)
        if resolved_weights and not any(resolved_weights.values()):
            raise ValueError("At least one retrieval weight must be positive")
        return resolved_weights
    def _validate_document(self,document:RetrievedDocument)->None:
        if not isinstance(document,RetrievedDocument):
            raise TypeError("Ranking must contain RetrievedDocument objects")
        if not isinstance(document.chunk_id,str) or not document.chunk_id.strip():
            raise ValueError("Chunk ID must be a non-empty string")
        if not isinstance(document.page_content,str) or not document.page_content.strip():
            raise ValueError("Page content must be a non-empty string")
        if isinstance(document.score,bool) or not isinstance(document.score,(int,float)):
            raise ValueError("Document score must be numeric")
        if not isfinite(document.score):
            raise ValueError("Document score must be finite")
        if not isinstance(document.metadata,dict):
            raise TypeError("Document metadata must be a dictionary")
    def calculate_contribution(self,rank:int,weight:float=1.0)->float:
        if type(rank) is not int or rank<=0:
            raise ValueError("Rank must be a positive integer")
        if isinstance(weight,bool) or not isinstance(weight,(int,float)):
            raise ValueError("Weight must be numeric")
        if not isfinite(weight) or weight<0:
            raise ValueError("Weight must be finite and non-negative")
        return float(weight/(self.k+rank))
    def _validate_consistency(self,existing:RetrievedDocument,current:RetrievedDocument)->None:
        if existing.page_content!=current.page_content:
            raise ValueError(f"Content mismatch for chunk: {current.chunk_id}")
        for field in ("source","framework","topic"):
            if field in existing.metadata and field in current.metadata:
                if existing.metadata[field]!=current.metadata[field]:
                    raise ValueError(f"Metadata mismatch for chunk: {current.chunk_id}, field: {field}")
    def fuse(self,rankings:dict[str,list[RetrievedDocument]],top_k:int|None=None,weights:dict[str,float]|None=None)->list[RetrievedDocument]:
        self._validate_top_k(top_k)
        self._validate_rankings(rankings)
        resolved_weights=self._resolve_weights(rankings,weights)
        document_map={}
        for method in sorted(rankings):
            documents=rankings[method]
            weight=resolved_weights[method]
            if weight==0:
                continue
            seen_ids=set()
            for rank,document in enumerate(documents,start=1):
                self._validate_document(document)
                chunk_id=document.chunk_id
                if chunk_id in seen_ids:
                    raise ValueError(f"Duplicate chunk in {method} ranking: {chunk_id}")
                seen_ids.add(chunk_id)
                contribution=self.calculate_contribution(
                    rank=rank,
                    weight=weight
                )
                if chunk_id not in document_map:
                    document_map[chunk_id]={
                        "document":deepcopy(document),
                        "score":0.0,
                        "ranks":{},
                        "scores":{},
                        "contributions":{}
                    }
                entry=document_map[chunk_id]
                self._validate_consistency(
                    entry["document"],
                    document
                )
                for key,value in document.metadata.items():
                    if key not in entry["document"].metadata:
                        entry["document"].metadata[key]=deepcopy(value)
                entry["score"]+=contribution
                if not isfinite(entry["score"]):
                    raise ValueError("Fusion score must be finite")
                entry["ranks"][method]=rank
                entry["scores"][method]=float(document.score)
                entry["contributions"][method]=contribution
        ranking_key=lambda item:(-item[1]["score"],item[0])
        if top_k is None:
            ranked_documents=sorted(
                document_map.items(),
                key=ranking_key
            )
        else:
            ranked_documents=nsmallest(
                top_k,
                document_map.items(),
                key=ranking_key
            )
        results=[]
        for fusion_rank,(chunk_id,entry) in enumerate(ranked_documents,start=1):
            original_document=entry["document"]
            metadata=deepcopy(original_document.metadata)
            metadata.update({
                "retrieval_method":"rrf",
                "retrieval_methods":list(entry["ranks"]),
                "retrieval_ranks":entry["ranks"].copy(),
                "retrieval_scores":entry["scores"].copy(),
                "fusion_contributions":entry["contributions"].copy(),
                "fusion_weights":resolved_weights.copy(),
                "fusion_score":entry["score"],
                "fusion_rank":fusion_rank,
                "rrf_k":self.k
            })
            results.append(
                RetrievedDocument(
                    chunk_id=chunk_id,
                    page_content=original_document.page_content,
                    score=float(entry["score"]),
                    metadata=metadata
                )
            )
        return results
