import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack,asynccontextmanager
from typing import Any,Callable
from app.embeddings.embedder import LocalEmbedder
from app.vector_store.qdrant_store import QdrantVectorStore
from app.retrieval.semantic_retriever import SemanticRetriever
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.relevance_gate import SemanticRelevanceGate
from app.context.context_pipeline import ContextPipeline
from app.context.prompt_builder import PromptBuilder
from app.generation.groq_client import GroqLLMClient
from app.generation.answer_generator import AnswerGenerator
from app.services.rag_service import RAGService
from contextvars import copy_context
from app.core.config import get_settings
logger=logging.getLogger(__name__)
class ManagedRAGService:
    def __init__(
        self,
        service:Any,
        executor:ThreadPoolExecutor
    ):
        self._service=service
        self._executor=executor
    def ask(self,*args,**kwargs):
        context=copy_context()
        future=self._executor.submit(
            context.run,
            self._service.ask,
            *args,
            **kwargs
        )
        return future.result()
def build_rag_service(resources:ExitStack):
    settings=get_settings()
    logger.info("Initializing embedding model")
    embedder=LocalEmbedder()
    logger.info("Connecting to Qdrant")
    vector_store=QdrantVectorStore()
    resources.callback(vector_store.close)
    vector_store.validate_collection()
    point_count=vector_store.count_points()
    if point_count<=0:
        raise RuntimeError(
            "Qdrant collection contains no documents"
        )
    logger.info(
        "Qdrant collection: %s",
        vector_store.collection_name
    )
    logger.info(
        "Qdrant document count: %s",
        point_count
    )
    logger.info("Initializing semantic retriever")
    semantic=SemanticRetriever(
        embedder=embedder,
        vector_store=vector_store
    )
    logger.info("Initializing BM25 retriever")
    bm25=BM25Retriever(
        vector_store=vector_store
    )
    bm25.initialize()
    logger.info("Initializing hybrid retriever")
    hybrid=HybridRetriever.from_settings(
        semantic_retriever=semantic,
        bm25_retriever=bm25
    )
    selected_retriever=hybrid
    if settings.RELEVANCE_GATE_ENABLED:
        if settings.RELEVANCE_GATE_MIN_SCORE is None:
            raise RuntimeError(
                "Relevance gate requires a calibrated minimum score"
            )
        logger.info(
            "Initializing semantic relevance gate | threshold=%.6f",
            settings.RELEVANCE_GATE_MIN_SCORE
        )
        selected_retriever=SemanticRelevanceGate(
            semantic_retriever=semantic,
            hybrid_retriever=hybrid,
            min_score=settings.RELEVANCE_GATE_MIN_SCORE
        )
        logger.info("Semantic relevance gate enabled")
    else:
        logger.info(
            "Semantic relevance gate disabled; using hybrid retrieval"
        )
    logger.info("Initializing prompt builder")
    prompt_builder=PromptBuilder()
    logger.info("Initializing context pipeline")
    pipeline=ContextPipeline(
        retriever=selected_retriever,
        prompt_builder=prompt_builder,
        default_top_k=10,
        max_top_k=50
    )
    logger.info("Initializing Groq client")
    llm_client=GroqLLMClient()
    resources.callback(llm_client.close)
    logger.info("Initializing answer generator")
    generator=AnswerGenerator(
        llm_client=llm_client
    )
    logger.info("Initializing RAG service")
    service=RAGService(
        context_pipeline=pipeline,
        answer_generator=generator
    )
    logger.info("Warming up retrieval and context pipeline")
    pipeline.run(
        query="Python functions"
    )
    logger.info("RAG service initialization completed")
    return service
@asynccontextmanager
async def rag_service_lifespan(
    builder:Callable[[ExitStack],Any]|None=None
):
    if builder is None:
        builder=build_rag_service
    executor=ThreadPoolExecutor(
        max_workers=1,
        thread_name_prefix="rag-worker"
    )
    resources=ExitStack()
    loop=asyncio.get_running_loop()
    try:
        service=await loop.run_in_executor(
            executor,
            builder,
            resources
        )
        if service is None or not callable(
            getattr(service,"ask",None)
        ):
            raise RuntimeError(
                "Builder must return a valid RAG service"
            )
        managed_service=ManagedRAGService(
            service=service,
            executor=executor
        )
        yield managed_service
    finally:
        try:
            logger.info("Closing RAG resources")
            await loop.run_in_executor(
                executor,
                resources.close
            )
        finally:
            executor.shutdown(
                wait=True,
                cancel_futures=True
            )
            logger.info("RAG worker shutdown completed")