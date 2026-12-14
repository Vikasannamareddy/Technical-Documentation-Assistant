import logging
from time import perf_counter
from app.core.config import get_settings
from app.embeddings.embedder import LocalEmbedder
from app.vector_store.qdrant_store import (
    QdrantVectorStore
)
from app.retrieval.retrieved_document import (
    RetrievedDocument
)
logger = logging.getLogger(__name__)
class RetrievalError(Exception):
    """Raised when document retrieval fails."""

class SemanticRetriever:
    def __init__(
        self,
        embedder: LocalEmbedder,
        vector_store: QdrantVectorStore
    ):
        settings = get_settings()
        self.embedder = embedder
        self.vector_store = vector_store
        self.default_top_k = (
            settings.RETRIEVAL_TOP_K
        )
        if (
            self.embedder.dimensions
            != self.vector_store.dimensions
        ):
            raise RetrievalError(
                "Embedding dimension mismatch"
            )
        if (
            self.embedder.model_name
            != self.vector_store.embedding_model
        ):
            raise RetrievalError(
                "Embedding model mismatch"
            )

        # Validate existing collection once during startup.
        self.vector_store.validate_collection()
    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        source: str | None = None
    ) -> list[RetrievedDocument]:
        """Retrieve relevant documents for a user query."""
        if not isinstance(query, str):
            raise ValueError(
                "Query must be a string"
            )
        query = query.strip()
        if not query:
            raise ValueError(
                "Query cannot be empty"
            )
        effective_top_k = (
            self.default_top_k
            if top_k is None
            else top_k
        )
        if effective_top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero"
            )
        start_time = perf_counter()

        try:
            embedding_start = perf_counter()
            query_vector = self.embedder.embed_text(
                query
            )
            embedding_latency = (
                perf_counter() - embedding_start
            )
            search_start = perf_counter()
            results = self.vector_store.search(
                query_vector=query_vector,
                top_k=effective_top_k,
                score_threshold=score_threshold,
                source=source
            )
            search_latency = (
                perf_counter() - search_start
            )
        except ValueError:
            raise
        except Exception as exc:
            logger.error(
                "Semantic retrieval failed: %s",
                type(exc).__name__
            )
            raise RetrievalError(
                "Failed to retrieve relevant documents"
            ) from exc
        total_latency = (
            perf_counter() - start_time
        )
        logger.info(
            "Retrieval completed | "
            "Results: %d | "
            "Embedding latency: %.3fs | "
            "Search latency: %.3fs | "
            "Total latency: %.3fs",
            len(results),
            embedding_latency,
            search_latency,
            total_latency
        )
        return results
