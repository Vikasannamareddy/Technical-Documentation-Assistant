import hashlib
import re
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from time import perf_counter
from typing import Protocol
from app.core.config import get_settings
from app.context.context_models import FilteredDocument
class DocumentLike(Protocol):
    chunk_id:str
    page_content:str
    score:float
    metadata:dict
@dataclass(frozen=True)
class RankedDocument:
    document:DocumentLike
    retrieval_rank:int
@dataclass(frozen=True)
class DocumentFilterResult:
    documents:tuple[RankedDocument,...]
    filtered_documents:tuple[FilteredDocument,...]
    input_document_count:int
    latency_ms:float
    @property
    def accepted_count(self)->int:
        return len(self.documents)
    @property
    def filtered_count(self)->int:
        return len(self.filtered_documents)
    def count_by_reason(self,reason:str)->int:
        return sum(
            document.reason==reason
            for document in self.filtered_documents
        )
class DocumentFilter:
    TOKEN_PATTERN=re.compile(r"\w+|[^\w\s]")
    CODE_PATTERN=re.compile(
    r"```|"
    r"(?m:^\s*(?:>>>|\.\.\.|@|def\s|class\s|"
    r"async\s+def\s|import\s|from\s|return\s|"
    r"if\s|elif\s|else:|for\s|while\s|"
    r"try:|except\b|finally:|with\s))|"
    r"(?m:^(?: {4,}|[ \t]*\t[ \t]*)\S)|"
    r"(?m:^\s*\w+\s*=(?!=))"
    )
    def __init__(
        self,
        enable_deduplication:bool|None=None,
        enable_near_duplicate_filter:bool|None=None,
        similarity_threshold:float|None=None,
        min_document_chars:int|None=None,
        shingle_size:int=3,
        min_shingles:int=20
    ):
        settings=get_settings()
        self.enable_deduplication=(
            settings.CONTEXT_ENABLE_DEDUPLICATION
            if enable_deduplication is None
            else enable_deduplication
        )
        self.enable_near_duplicate_filter=(
            settings.CONTEXT_ENABLE_NEAR_DUPLICATE_FILTER
            if enable_near_duplicate_filter is None
            else enable_near_duplicate_filter
        )
        self.similarity_threshold=(
            settings.CONTEXT_DUPLICATE_SIMILARITY_THRESHOLD
            if similarity_threshold is None
            else similarity_threshold
        )
        self.min_document_chars=(
            settings.CONTEXT_MIN_DOCUMENT_CHARS
            if min_document_chars is None
            else min_document_chars
        )
        self.shingle_size=shingle_size
        self.min_shingles=min_shingles
        self._validate_configuration()
    def _validate_configuration(self):
        if type(self.enable_deduplication) is not bool:
            raise ValueError(
                "enable_deduplication must be a boolean"
            )
        if type(self.enable_near_duplicate_filter) is not bool:
            raise ValueError(
                "enable_near_duplicate_filter must be a boolean"
            )
        if (
            isinstance(self.similarity_threshold,bool)
            or not isinstance(self.similarity_threshold,Real)
            or not isfinite(self.similarity_threshold)
            or not 0<self.similarity_threshold<=1
        ):
            raise ValueError(
                "similarity_threshold must be between 0 and 1"
            )
        if (
            type(self.min_document_chars) is not int
            or self.min_document_chars<0
        ):
            raise ValueError(
                "min_document_chars must be a non-negative integer"
            )
        if (
            type(self.shingle_size) is not int
            or self.shingle_size<=0
        ):
            raise ValueError(
                "shingle_size must be a positive integer"
            )
        if (
            type(self.min_shingles) is not int
            or self.min_shingles<=0
        ):
            raise ValueError(
                "min_shingles must be a positive integer"
            )
    @staticmethod
    def normalize_content(content:str)->str:
        return (
            content
            .replace("\r\n","\n")
            .replace("\r","\n")
            .strip("\n")
        )
    @classmethod
    def calculate_content_hash(cls,content:str)->str:
        normalized=cls.normalize_content(content)
        return hashlib.sha256(
            normalized.encode("utf-8")
        ).hexdigest()
    def create_shingles(self,content:str)->set[tuple[str,...]]:
        normalized=self.normalize_content(content)
        tokens=self.TOKEN_PATTERN.findall(normalized)
        if len(tokens)<self.shingle_size:
            return set()
        return {
            tuple(tokens[index:index+self.shingle_size])
            for index in range(
                len(tokens)-self.shingle_size+1
            )
        }
    @staticmethod
    def calculate_jaccard_similarity(
        first:set,
        second:set
    )->float:
        union=first|second
        if not union:
            return 0.0
        intersection=first&second
        return len(intersection)/len(union)
    @classmethod
    def contains_code(cls,content:str)->bool:
        return bool(
            cls.CODE_PATTERN.search(content)
        )
    @staticmethod
    def _validate_document(document)->bool:
        chunk_id=getattr(document,"chunk_id",None)
        content=getattr(document,"page_content",None)
        score=getattr(document,"score",None)
        metadata=getattr(document,"metadata",None)
        if (
            not isinstance(chunk_id,str)
            or not chunk_id.strip()
        ):
            return False
        if (
            not isinstance(content,str)
            or not content.strip()
        ):
            return False
        if (
            isinstance(score,bool)
            or not isinstance(score,Real)
            or not isfinite(score)
        ):
            return False
        if not isinstance(metadata,dict):
            return False
        source=metadata.get("source")
        if (
            not isinstance(source,str)
            or not source.strip()
        ):
            return False
        return True
    @staticmethod
    def _get_chunk_id(document,rank:int)->str:
        chunk_id=getattr(document,"chunk_id",None)
        if isinstance(chunk_id,str) and chunk_id.strip():
            return chunk_id
        return f"invalid-document-{rank}"
    def filter_documents(
        self,
        documents:list[DocumentLike]
    )->DocumentFilterResult:
        start=perf_counter()
        if not isinstance(documents,list):
            raise TypeError(
                "documents must be a list"
            )
        accepted=[]
        filtered=[]
        seen_ids={}
        seen_hashes={}
        near_duplicate_candidates=[]
        for rank,document in enumerate(documents,start=1):
            chunk_id=self._get_chunk_id(document,rank)
            if not self._validate_document(document):
                filtered.append(
                    FilteredDocument(
                        chunk_id=chunk_id,
                        retrieval_rank=rank,
                        reason="invalid_document"
                    )
                )
                continue
            content=document.page_content
            if len(content.strip())<self.min_document_chars:
                filtered.append(
                    FilteredDocument(
                        chunk_id=chunk_id,
                        retrieval_rank=rank,
                        reason="short_document"
                    )
                )
                continue
            if chunk_id in seen_ids:
                filtered.append(
                    FilteredDocument(
                        chunk_id=chunk_id,
                        retrieval_rank=rank,
                        reason="duplicate_chunk_id",
                        duplicate_of=seen_ids[chunk_id]
                    )
                )
                continue
            content_hash=None
            if self.enable_deduplication:
                content_hash=self.calculate_content_hash(
                    content
                )
                if content_hash in seen_hashes:
                    filtered.append(
                        FilteredDocument(
                            chunk_id=chunk_id,
                            retrieval_rank=rank,
                            reason="exact_duplicate",
                            duplicate_of=seen_hashes[content_hash]
                        )
                    )
                    continue
            shingles=None
            duplicate_of=None
            source=document.metadata["source"]
            if (
                self.enable_near_duplicate_filter
                and not self.contains_code(content)
            ):
                shingles=self.create_shingles(content)
                if len(shingles)>=self.min_shingles:
                    for candidate in near_duplicate_candidates:
                        if candidate["source"]!=source:
                            continue
                        similarity=self.calculate_jaccard_similarity(
                            shingles,
                            candidate["shingles"]
                        )
                        if similarity>=self.similarity_threshold:
                            duplicate_of=candidate["chunk_id"]
                            break
            if duplicate_of is not None:
                filtered.append(
                    FilteredDocument(
                        chunk_id=chunk_id,
                        retrieval_rank=rank,
                        reason="near_duplicate",
                        duplicate_of=duplicate_of
                    )
                )
                continue
            accepted.append(
                RankedDocument(
                    document=deepcopy(document),
                    retrieval_rank=rank
                )
            )
            seen_ids[chunk_id]=chunk_id
            if content_hash is not None:
                seen_hashes[content_hash]=chunk_id
            if (
                shingles is not None
                and len(shingles)>=self.min_shingles
            ):
                near_duplicate_candidates.append({
                    "chunk_id":chunk_id,
                    "source":source,
                    "shingles":shingles
                })
        return DocumentFilterResult(
            documents=tuple(accepted),
            filtered_documents=tuple(filtered),
            input_document_count=len(documents),
            latency_ms=(perf_counter()-start)*1000
        )
