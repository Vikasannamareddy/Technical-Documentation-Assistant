from time import perf_counter
from app.core.config import get_settings
from app.core.logging import get_logger
from app.retrieval.tokenizer import TechnicalTokenizer
from app.retrieval.bm25_index import BM25Index
from app.retrieval.corpus_loader import QdrantCorpusLoader
from app.retrieval.retrieved_document import RetrievedDocument
from app.vector_store.qdrant_store import QdrantVectorStore
from app.evaluation.candidate_pool import get_collection_fingerprint
logger=get_logger(__name__)
class BM25Retriever:
    def __init__(self,vector_store:QdrantVectorStore,index:BM25Index|None=None):
        settings=get_settings()
        self.vector_store=vector_store
        self.default_top_k=settings.BM25_TOP_K
        if type(self.default_top_k) is not int or self.default_top_k<=0:
            raise ValueError("BM25_TOP_K must be a positive integer")
        self.index=index if index is not None else BM25Index(
            tokenizer=TechnicalTokenizer(
                expand_identifiers=settings.BM25_EXPAND_IDENTIFIERS
            ),
            k1=settings.BM25_K1,
            b=settings.BM25_B
        )
        self.corpus_loader=QdrantCorpusLoader(vector_store)
        self.collection_fingerprint=None
        self.initialization_latency=0.0
        self.is_initialized=False
    def initialize(self,force_rebuild:bool=False)->None:
        if self.is_initialized and not force_rebuild:
            logger.info("BM25 retriever is already initialized")
            return
        start_time=perf_counter()
        logger.info("Initializing BM25 retriever")
        fingerprint_before=get_collection_fingerprint(self.vector_store)
        documents=self.corpus_loader.load_documents()
        new_index=BM25Index(
            tokenizer=self.index.tokenizer,
            k1=self.index.k1,
            b=self.index.b
        )
        new_index.build(documents)
        fingerprint_after=get_collection_fingerprint(self.vector_store)
        if fingerprint_before!=fingerprint_after:
            raise RuntimeError(
                "Qdrant corpus changed during BM25 initialization"
            )
        self.index=new_index
        self.collection_fingerprint=fingerprint_after
        self.initialization_latency=perf_counter()-start_time
        self.is_initialized=True
        logger.info(
            f"BM25 retriever initialized with "
            f"{self.index.total_documents} documents in "
            f"{self.initialization_latency:.4f} seconds"
        )
    def retrieve(self,query:str,top_k:int|None=None,source:str|None=None,framework:str|None=None,topic:str|None=None)->list[RetrievedDocument]:
        if not self.is_initialized:
            raise RuntimeError(
                "BM25 retriever is not initialized. "
                "Call initialize() first."
            )
        resolved_top_k=self.default_top_k if top_k is None else top_k
        start_time=perf_counter()
        results=self.index.search(
            query=query,
            top_k=resolved_top_k,
            source=source,
            framework=framework,
            topic=topic
        )
        latency_ms=(perf_counter()-start_time)*1000
        logger.debug(
            f"BM25 retrieval completed: "
            f"results={len(results)}, "
            f"latency={latency_ms:.4f} ms"
        )
        return results
    def is_stale(self)->bool:
        if not self.is_initialized:
            return True
        current_fingerprint=get_collection_fingerprint(
            self.vector_store
        )
        return current_fingerprint!=self.collection_fingerprint
    def refresh(self)->bool:
        if not self.is_stale():
            logger.info("BM25 index is up to date")
            return False
        self.initialize(force_rebuild=True)
        return True
    def get_statistics(self)->dict:
        if not self.is_initialized:
            raise RuntimeError("BM25 retriever is not initialized")
        statistics=self.index.get_statistics()
        statistics.update({
            "collection_name":self.vector_store.collection_name,
            "collection_fingerprint":self.collection_fingerprint,
            "corpus_load_latency_seconds":self.corpus_loader.last_load_latency,
            "corpus_load_batches":self.corpus_loader.last_batch_count,
            "initialization_latency_seconds":self.initialization_latency,
            "default_top_k":self.default_top_k,
            "retrieval_method":"bm25"
        })
        return statistics
