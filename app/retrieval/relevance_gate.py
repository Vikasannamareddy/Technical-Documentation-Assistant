import logging
import math
from typing import Any,Iterable
from app.core.observability import record_relevance_decision
logger=logging.getLogger(__name__)
def best_semantic_score(
    documents:Iterable[Any]
)->float|None:
    scores=[]
    for document in documents:
        score=float(document.score)
        if not math.isfinite(score):
            raise ValueError(
                "Semantic score must be finite"
            )
        scores.append(score)
    return max(scores) if scores else None
class SemanticRelevanceGate:
    def __init__(
        self,
        semantic_retriever,
        hybrid_retriever,
        min_score:float
    ):
        if not callable(
            getattr(semantic_retriever,"retrieve",None)
        ):
            raise TypeError(
                "Invalid semantic retriever"
            )
        if not callable(
            getattr(hybrid_retriever,"retrieve",None)
        ):
            raise TypeError(
                "Invalid hybrid retriever"
            )
        if not math.isfinite(min_score) or not -1<=min_score<=1:
            raise ValueError(
                "Minimum score must be between -1 and 1"
            )
        self.semantic_retriever=semantic_retriever
        self.hybrid_retriever=hybrid_retriever
        self.min_score=min_score
    def retrieve(
        self,
        query:str,
        top_k:int|None=None,
        source:str|None=None
    ):
        semantic_documents=self.semantic_retriever.retrieve(
            query=query,
            top_k=1,
            source=source
        )
        score=best_semantic_score(
            semantic_documents
        )
        accepted=(
            score is not None
            and score>=self.min_score
        )
        record_relevance_decision(accepted)
        logger.info(
            "Relevance gate | score=%s | threshold=%.6f | accepted=%s",
            score,
            self.min_score,
            accepted
        )
        if not accepted:
            return []
        parameters={
            "query":query,
            "source":source
        }
        if top_k is not None:
            parameters["top_k"]=top_k
        return self.hybrid_retriever.retrieve(
            **parameters
        )