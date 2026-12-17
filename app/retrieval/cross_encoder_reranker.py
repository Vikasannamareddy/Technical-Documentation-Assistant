from copy import deepcopy
from math import isfinite
from time import perf_counter
import numpy as np
from torch.nn import Identity
from sentence_transformers import CrossEncoder
from app.core.config import get_settings
from app.retrieval.retrieved_document import RetrievedDocument
from app.retrieval.reranking_result import (
    RerankingDiagnostics,
    RerankingResult
)
from app.retrieval.reranking_exceptions import (
    RerankerInitializationError,
    RerankerInferenceError,
    InvalidRerankingScoresError
)
class CrossEncoderReranker:
    def __init__(
        self,
        model=None,
        model_name:str|None=None,
        device:str|None=None,
        batch_size:int|None=None,
        max_length:int|None=None,
        default_top_k:int|None=None
    ):
        settings=get_settings()
        self.model_name=(
            settings.RERANKER_MODEL
            if model_name is None
            else model_name
        )
        self.device=(
            settings.RERANKER_DEVICE
            if device is None
            else device
        )
        self.batch_size=(
            settings.RERANKER_BATCH_SIZE
            if batch_size is None
            else batch_size
        )
        self.max_length=(
            settings.RERANKER_MAX_LENGTH
            if max_length is None
            else max_length
        )
        self.default_top_k=(
            settings.RERANKER_TOP_K
            if default_top_k is None
            else default_top_k
        )
        self._validate_configuration()
        start=perf_counter()
        if model is None:
            self.model=self._initialize_model()
        else:
            self.model=model
        self._validate_model()
        self.initialization_latency_ms=(
            perf_counter()-start
        )*1000
    @staticmethod
    def _validate_positive_integer(value,name:str)->None:
        if type(value) is not int or value<=0:
            raise ValueError(
                f"{name} must be a positive integer"
            )
    def _validate_configuration(self)->None:
        if not isinstance(self.model_name,str) or not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if not isinstance(self.device,str) or not self.device.strip():
            raise ValueError("device must be a non-empty string")
        self._validate_positive_integer(
            self.batch_size,
            "batch_size"
        )
        self._validate_positive_integer(
            self.max_length,
            "max_length"
        )
        self._validate_positive_integer(
            self.default_top_k,
            "default_top_k"
        )
        if self.max_length<8:
            raise ValueError("max_length must be at least 8")
    def _initialize_model(self):
        try:
            return CrossEncoder(
                model_name_or_path=self.model_name,
                device=self.device,
                max_length=self.max_length
            )
        except (OSError,RuntimeError,ValueError) as exc:
            raise RerankerInitializationError(
                f"Failed to initialize reranker: {self.model_name}"
            ) from exc
    def _validate_model(self)->None:
        if not callable(getattr(self.model,"predict",None)):
            raise TypeError("Model must provide a predict method")
        tokenizer=getattr(self.model,"tokenizer",None)
        if not callable(tokenizer):
            raise TypeError("Model must provide a callable tokenizer")
        actual_max_length=getattr(
            self.model,
            "max_length",
            None
        )
        if actual_max_length!=self.max_length:
            raise ValueError(
                "Model maximum length does not match reranker configuration"
            )
        model_config=getattr(
            getattr(self.model,"model",None),
            "config",
            None
        )
        position_limit=getattr(
            model_config,
            "max_position_embeddings",
            None
        )
        if type(position_limit) is int and self.max_length>position_limit:
            raise ValueError(
                f"max_length exceeds model position limit: {position_limit}"
            )
    @staticmethod
    def _validate_query(query:str)->str:
        if not isinstance(query,str):
            raise TypeError("Query must be a string")
        query=query.strip()
        if not query:
            raise ValueError("Query cannot be empty")
        return query
    @staticmethod
    def _validate_documents(
        documents:list[RetrievedDocument]
    )->None:
        if not isinstance(documents,list):
            raise TypeError("Documents must be a list")
        seen_ids=set()
        for document in documents:
            if not isinstance(document,RetrievedDocument):
                raise TypeError(
                    "Every document must be a RetrievedDocument"
                )
            if not isinstance(document.chunk_id,str) or not document.chunk_id.strip():
                raise ValueError("Document chunk_id cannot be empty")
            if document.chunk_id in seen_ids:
                raise ValueError(
                    f"Duplicate chunk_id: {document.chunk_id}"
                )
            seen_ids.add(document.chunk_id)
            if not isinstance(document.page_content,str) or not document.page_content.strip():
                raise ValueError(
                    f"Empty document content: {document.chunk_id}"
                )
            if isinstance(document.score,bool) or not isinstance(
                document.score,
                (int,float,np.integer,np.floating)
            ):
                raise TypeError("Document score must be numeric")
            if not isfinite(document.score):
                raise ValueError(
                    f"Invalid retrieval score: {document.chunk_id}"
                )
            if not isinstance(document.metadata,dict):
                raise TypeError("Document metadata must be a dictionary")
    def _resolve_top_k(self,top_k:int|None)->int:
        resolved_top_k=(
            self.default_top_k
            if top_k is None
            else top_k
        )
        self._validate_positive_integer(
            resolved_top_k,
            "top_k"
        )
        return resolved_top_k
    @staticmethod
    def _build_pairs(
        query:str,
        documents:list[RetrievedDocument]
    )->list[tuple[str,str]]:
        return [
            (query,document.page_content)
            for document in documents
        ]
    def _inspect_token_lengths(
        self,
        pairs:list[tuple[str,str]]
    )->list[int]:
        if not pairs:
            return []
        try:
            encoded=self.model.tokenizer(
                [pair[0] for pair in pairs],
                [pair[1] for pair in pairs],
                add_special_tokens=True,
                padding=False,
                truncation=False,
                verbose=False
            )
            lengths=[
                len(input_ids)
                for input_ids in encoded["input_ids"]
            ]
        except (RuntimeError,ValueError) as exc:
            raise RerankerInferenceError(
                "Failed to inspect query-document token lengths"
            ) from exc
        if len(lengths)!=len(pairs):
            raise RerankerInferenceError(
                "Tokenizer output count mismatch"
            )
        return lengths
    @staticmethod
    def _validate_scores(
        predictions,
        expected_count:int
    )->list[float]:
        try:
            scores=np.asarray(predictions)
        except (TypeError,ValueError) as exc:
            raise InvalidRerankingScoresError(
                "Unable to convert model predictions"
            ) from exc
        if scores.ndim==2 and scores.shape[1]==1:
            scores=scores.reshape(-1)
        if scores.ndim!=1:
            raise InvalidRerankingScoresError(
                f"Unexpected prediction shape: {scores.shape}"
            )
        if len(scores)!=expected_count:
            raise InvalidRerankingScoresError(
                f"Expected {expected_count} scores, received {len(scores)}"
            )
        if scores.dtype.kind not in {"i","u","f"}:
            raise InvalidRerankingScoresError(
                "Model predictions must contain real numeric scores"
            )
        scores=scores.astype(np.float64)
        if not np.all(np.isfinite(scores)):
            raise InvalidRerankingScoresError(
                "Model returned non-finite relevance scores"
            )
        return scores.tolist()
    def _predict_scores(
        self,
        pairs:list[tuple[str,str]]
    )->list[float]:
        if not pairs:
            return []
        try:
            predictions=self.model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
                activation_fn=Identity(),
                convert_to_numpy=True
            )
        except (RuntimeError,OSError,ValueError) as exc:
            raise RerankerInferenceError(
                "Cross-encoder inference failed"
            ) from exc
        return self._validate_scores(
            predictions,
            len(pairs)
        )
    def _rank_documents(
        self,
        documents:list[RetrievedDocument],
        scores:list[float],
        token_lengths:list[int],
        top_k:int
    )->list[RetrievedDocument]:
        ranked_indices=sorted(
            range(len(documents)),
            key=lambda index:(
                -scores[index],
                index,
                documents[index].chunk_id
            )
        )
        ranked_documents=[]
        for rank,index in enumerate(
            ranked_indices[:top_k],
            start=1
        ):
            original=documents[index]
            metadata=deepcopy(original.metadata)
            metadata.update({
                "pre_rerank_score":float(original.score),
                "pre_rerank_rank":index+1,
                "pre_rerank_method":original.metadata.get(
                    "retrieval_method",
                    "unknown"
                ),
                "reranking_score":scores[index],
                "reranking_rank":rank,
                "reranking_model":self.model_name,
                "reranking_score_type":"raw_logit",
                "reranking_pair_tokens":token_lengths[index],
                "reranking_truncated":(
                    token_lengths[index]>self.max_length
                ),
                "retrieval_method":"cross_encoder"
            })
            ranked_documents.append(
                RetrievedDocument(
                    chunk_id=original.chunk_id,
                    page_content=original.page_content,
                    score=scores[index],
                    metadata=metadata
                )
            )
        return ranked_documents
    def rerank_with_diagnostics(
        self,
        query:str,
        documents:list[RetrievedDocument],
        top_k:int|None=None
    )->RerankingResult:
        total_start=perf_counter()
        query=self._validate_query(query)
        self._validate_documents(documents)
        resolved_top_k=self._resolve_top_k(top_k)
        pairs=self._build_pairs(
            query,
            documents
        )
        token_start=perf_counter()
        token_lengths=self._inspect_token_lengths(pairs)
        token_latency=(
            perf_counter()-token_start
        )*1000
        inference_start=perf_counter()
        scores=self._predict_scores(pairs)
        inference_latency=(
            perf_counter()-inference_start
        )*1000
        sorting_start=perf_counter()
        ranked_documents=self._rank_documents(
            documents,
            scores,
            token_lengths,
            resolved_top_k
        )
        sorting_latency=(
            perf_counter()-sorting_start
        )*1000
        total_latency=(
            perf_counter()-total_start
        )*1000
        diagnostics=RerankingDiagnostics(
            model_name=self.model_name,
            device=str(
                getattr(self.model,"device",self.device)
            ),
            batch_size=self.batch_size,
            max_length=self.max_length,
            candidate_count=len(documents),
            final_count=len(ranked_documents),
            requested_top_k=resolved_top_k,
            token_inspection_latency_ms=token_latency,
            inference_latency_ms=inference_latency,
            sorting_latency_ms=sorting_latency,
            total_latency_ms=total_latency,
            truncated_pair_count=sum(
                length>self.max_length
                for length in token_lengths
            ),
            max_pair_tokens=max(
                token_lengths,
                default=0
            ),
            min_score=min(scores) if scores else None,
            max_score=max(scores) if scores else None,
            mean_score=sum(scores)/len(scores) if scores else None
        )
        return RerankingResult(
            query=query,
            documents=ranked_documents,
            diagnostics=diagnostics
        )
    def rerank(
        self,
        query:str,
        documents:list[RetrievedDocument],
        top_k:int|None=None
    )->list[RetrievedDocument]:
        result=self.rerank_with_diagnostics(
            query=query,
            documents=documents,
            top_k=top_k
        )
        return result.documents
