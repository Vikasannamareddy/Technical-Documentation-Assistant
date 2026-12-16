
import math
from collections import Counter,defaultdict
from copy import deepcopy
from heapq import nsmallest
from time import perf_counter
from app.retrieval.tokenizer import TechnicalTokenizer
from app.retrieval.bm25_document import BM25Document
from app.retrieval.retrieved_document import RetrievedDocument
class BM25Index:
    def __init__(self,tokenizer:TechnicalTokenizer|None=None,k1:float=1.2,b:float=0.75):
        if not math.isfinite(k1) or k1<=0:
            raise ValueError("k1 must be finite and greater than zero")
        if not math.isfinite(b) or not 0<=b<=1:
            raise ValueError("b must be between zero and one")
        self.tokenizer=tokenizer if tokenizer is not None else TechnicalTokenizer()
        self.k1=k1
        self.b=b
        self.documents:dict[str,BM25Document]={}
        self.inverted_index:dict[str,dict[str,int]]={}
        self.document_lengths:dict[str,int]={}
        self.document_frequencies:dict[str,int]={}
        self.idf_scores:dict[str,float]={}
        self.average_document_length=0.0
        self.total_documents=0
        self.total_tokens=0
        self.build_latency=0.0
        self.is_built=False
    def build(self,documents:list[BM25Document])->None:
        if not isinstance(documents,list):
            raise TypeError("Documents must be a list")
        if not documents:
            raise ValueError("Cannot build BM25 index with no documents")
        start_time=perf_counter()
        document_map={}
        inverted_index=defaultdict(dict)
        document_lengths={}
        total_tokens=0
        for document in documents:
            if not isinstance(document,BM25Document):
                raise TypeError("All documents must be BM25Document instances")
            chunk_id=document.chunk_id
            if chunk_id in document_map:
                raise ValueError(f"Duplicate chunk ID: {chunk_id}")
            tokens=self.tokenizer.tokenize(document.page_content)
            if not tokens:
                raise ValueError(f"Document has no searchable tokens: {chunk_id}")
            term_frequencies=Counter(tokens)
            document_map[chunk_id]=deepcopy(document)
            document_lengths[chunk_id]=len(tokens)
            total_tokens+=len(tokens)
            for term,frequency in term_frequencies.items():
                inverted_index[term][chunk_id]=frequency
        total_documents=len(document_map)
        average_document_length=total_tokens/total_documents
        document_frequencies={
            term:len(postings)
            for term,postings in inverted_index.items()
        }
        idf_scores={
            term:self._calculate_idf(total_documents,frequency)
            for term,frequency in document_frequencies.items()
        }
        self.documents=document_map
        self.inverted_index=dict(inverted_index)
        self.document_lengths=document_lengths
        self.document_frequencies=document_frequencies
        self.idf_scores=idf_scores
        self.total_documents=total_documents
        self.total_tokens=total_tokens
        self.average_document_length=average_document_length
        self.build_latency=perf_counter()-start_time
        self.is_built=True
    @staticmethod
    def _calculate_idf(total_documents:int,document_frequency:int)->float:
        return math.log1p(
            (total_documents-document_frequency+0.5)/
            (document_frequency+0.5)
        )
    def _ensure_built(self)->None:
        if not self.is_built:
            raise RuntimeError("BM25 index has not been built")
    def get_term_frequency(self,term:str,chunk_id:str)->int:
        self._ensure_built()
        return self.inverted_index.get(term.lower(),{}).get(chunk_id,0)
    def get_document_frequency(self,term:str)->int:
        self._ensure_built()
        return self.document_frequencies.get(term.lower(),0)
    def get_idf(self,term:str)->float:
        self._ensure_built()
        return self.idf_scores.get(term.lower(),0.0)
    def _term_score(self,term:str,frequency:int,document_length:int)->float:
        length_factor=1-self.b+self.b*(
            document_length/self.average_document_length
        )
        numerator=frequency*(self.k1+1)
        denominator=frequency+self.k1*length_factor
        return self.idf_scores[term]*numerator/denominator
    def _matches_filters(self,document:BM25Document,source:str|None,framework:str|None,topic:str|None)->bool:
        filters={
            "source":source,
            "framework":framework,
            "topic":topic
        }
        return all(
            value is None or document.metadata.get(key)==value
            for key,value in filters.items()
        )
    def search(self,query:str,top_k:int=5,source:str|None=None,framework:str|None=None,topic:str|None=None)->list[RetrievedDocument]:
        self._ensure_built()
        if not isinstance(query,str):
            raise TypeError("Query must be a string")
        if not query.strip():
            raise ValueError("Query must not be empty")
        if type(top_k) is not int or top_k<=0:
            raise ValueError("top_k must be a positive integer")
        for name,value in {"source":source,"framework":framework,"topic":topic}.items():
            if value is not None and (
                not isinstance(value,str) or not value.strip()
            ):
                raise ValueError(f"{name} must be a non-empty string")
        query_tokens=list(dict.fromkeys(self.tokenizer.tokenize(query)))
        if not query_tokens:
            return []
        scores=defaultdict(float)
        for term in query_tokens:
            postings=self.inverted_index.get(term,{})
            for chunk_id,frequency in postings.items():
                document=self.documents[chunk_id]
                if not self._matches_filters(document,source,framework,topic):
                    continue
                scores[chunk_id]+=self._term_score(
                    term,
                    frequency,
                    self.document_lengths[chunk_id]
                )
        ranked_documents=nsmallest(
            top_k,
            scores.items(),
            key=lambda item:(-item[1],item[0])
        )
        results=[]
        for chunk_id,score in ranked_documents:
            document=self.documents[chunk_id]
            metadata=deepcopy(document.metadata)
            metadata["retrieval_method"]="bm25"
            results.append(
                RetrievedDocument(
                    chunk_id=chunk_id,
                    page_content=document.page_content,
                    score=float(score),
                    metadata=metadata
                )
            )
        return results
    def get_statistics(self)->dict:
        self._ensure_built()
        return {
            "total_documents":self.total_documents,
            "total_tokens":self.total_tokens,
            "vocabulary_size":len(self.inverted_index),
            "total_postings":sum(
                len(postings)
                for postings in self.inverted_index.values()
            ),
            "average_document_length":self.average_document_length,
            "minimum_document_length":min(self.document_lengths.values()),
            "maximum_document_length":max(self.document_lengths.values()),
            "k1":self.k1,
            "b":self.b,
            "build_latency_seconds":self.build_latency
        }
