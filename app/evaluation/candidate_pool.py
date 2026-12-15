import hashlib
import json
from dataclasses import dataclass,field
from qdrant_client import models
from app.evaluation.dataset import EvaluationQuery
from app.embeddings.embedder import LocalEmbedder
from app.vector_store.qdrant_store import QdrantVectorStore
@dataclass
class Candidate:
    chunk_id:str
    page_content:str
    source:str
    framework:str
    topic:str
    score:float
    retrieval_methods:list[str]=field(default_factory=list)
@dataclass
class QueryCandidates:
    query_id:str
    query:str
    answerable:bool
    candidates:list[Candidate]=field(default_factory=list)
def get_collection_fingerprint(store:QdrantVectorStore)->str:
    records=[]
    offset=None
    while True:
        points,next_offset=store.client.scroll(
            collection_name=store.collection_name,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )
        for point in points:
            payload=point.payload or {}
            record={
                "chunk_id":str(point.id),
                "page_content":payload.get("page_content",""),
                "source":payload.get("source",""),
                "framework":payload.get("framework",""),
                "topic":payload.get("topic",""),
                "embedding_model":payload.get("embedding_model","")
            }
            serialized=json.dumps(record,sort_keys=True,ensure_ascii=False)
            records.append(hashlib.sha256(serialized.encode("utf-8")).hexdigest())
        if next_offset is None:
            break
        offset=next_offset
    combined="".join(sorted(records))
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()
class CandidatePool:
    def __init__(self,embedder:LocalEmbedder,vector_store:QdrantVectorStore):
        self.embedder=embedder
        self.vector_store=vector_store
        if embedder.dimensions!=vector_store.dimensions:
            raise ValueError("Embedding dimension mismatch")
        if embedder.model_name!=vector_store.embedding_model:
            raise ValueError("Embedding model mismatch")
    def _merge_candidate(self,pool:dict,candidate:Candidate)->None:
        existing=pool.get(candidate.chunk_id)
        if existing is None:
            pool[candidate.chunk_id]=candidate
            return
        for method in candidate.retrieval_methods:
            if method not in existing.retrieval_methods:
                existing.retrieval_methods.append(method)
        existing.score=max(existing.score,candidate.score)
    def _semantic_candidates(self,query_vector:list[float],top_k:int)->list[Candidate]:
        documents=self.vector_store.search(
            query_vector=query_vector,
            top_k=top_k
        )
        return [
            Candidate(
                chunk_id=document.chunk_id,
                page_content=document.page_content,
                source=document.metadata.get("source",""),
                framework=document.metadata.get("framework",""),
                topic=document.metadata.get("topic",""),
                score=document.score,
                retrieval_methods=["semantic"]
            )
            for document in documents
        ]
    def _topic_candidates(self,query:EvaluationQuery,query_vector:list[float],top_k:int)->list[Candidate]:
        query_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="framework",
                    match=models.MatchValue(value=query.framework)
                ),
                models.FieldCondition(
                    key="topic",
                    match=models.MatchValue(value=query.expected_topic)
                )
            ]
        )
        response=self.vector_store.client.query_points(
            collection_name=self.vector_store.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
            with_vectors=False
        )
        candidates=[]
        for point in response.points:
            payload=point.payload or {}
            content=payload.get("page_content","")
            if not isinstance(content,str) or not content.strip():
                continue
            candidates.append(
                Candidate(
                    chunk_id=str(point.id),
                    page_content=content,
                    source=payload.get("source",""),
                    framework=payload.get("framework",""),
                    topic=payload.get("topic",""),
                    score=float(point.score),
                    retrieval_methods=["topic_filtered"]
                )
            )
        return candidates
    def generate(self,query:EvaluationQuery,query_vector:list[float],semantic_top_k:int=10,topic_top_k:int=5)->QueryCandidates:
        if semantic_top_k<=0 or topic_top_k<=0:
            raise ValueError("Candidate limits must be greater than zero")
        pool={}
        semantic_candidates=self._semantic_candidates(query_vector,semantic_top_k)
        for candidate in semantic_candidates:
            self._merge_candidate(pool,candidate)
        if query.answerable and query.expected_topic:
            topic_candidates=self._topic_candidates(query,query_vector,topic_top_k)
            for candidate in topic_candidates:
                self._merge_candidate(pool,candidate)
        candidates=sorted(pool.values(),key=lambda item:(-item.score,item.chunk_id))
        return QueryCandidates(
            query_id=query.query_id,
            query=query.query,
            answerable=query.answerable,
            candidates=candidates
        )