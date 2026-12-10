import logging
import math
from time import perf_counter
from sentence_transformers import SentenceTransformer
from app.core.config import get_settings
logger = logging.getLogger(__name__)
class EmbeddingError(Exception):
    """Raised when embedding generation fails."""
class LocalEmbedder:
    def __init__(self, model=None):
        settings = get_settings()
        self.model_name = settings.EMBEDDING_MODEL
        self.dimensions = settings.EMBEDDING_DIMENSIONS
        self.batch_size = settings.EMBEDDING_BATCH_SIZE
        self.device = settings.EMBEDDING_DEVICE
        start_time = perf_counter()
        try:
            self.model = (
                model
                if model is not None
                else SentenceTransformer(
                    self.model_name,
                    device=self.device
                )
            )
        except Exception as exc:
            logger.error(
                "Failed to load embedding model: %s",
                type(exc).__name__
            )
            raise EmbeddingError(
                "Failed to initialize embedding model"
            ) from exc
        actual_dimensions = (
            self.model.get_embedding_dimension()
        )
        if actual_dimensions != self.dimensions:
            raise EmbeddingError(
                f"Expected {self.dimensions} dimensions, "
                f"but model returned {actual_dimensions}"
            )
        elapsed_time = perf_counter() - start_time
        logger.info(
            "Embedding model loaded | Model: %s | "
            "Device: %s | Dimensions: %d | "
            "Load time: %.3f seconds",
            self.model_name,
            self.device,
            self.dimensions,
            elapsed_time
        )
    def count_tokens(
    self,
    text: str,
    add_special_tokens: bool = False
    ) -> int:

        encoded = self.model.tokenizer(
            text,
            add_special_tokens=add_special_tokens,
            truncation=False,
            return_attention_mask=False,
            verbose=False
        )

        return len(encoded["input_ids"])


    def get_max_sequence_length(self) -> int:

        return self.model.max_seq_length

    def embed_text(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def embed_texts(
        self,
        texts: list[str]
    ) -> list[list[float]]:
        if not texts:

            return []
        # Validate input texts
        max_tokens = self.get_max_sequence_length()

        for index, text in enumerate(texts):

            if not isinstance(text, str) or not text.strip():

                raise ValueError(
                    f"Invalid or empty text at index {index}"
                )

            token_count = self.count_tokens(
                text,
                add_special_tokens=True
            )

            if token_count > max_tokens:
                raise ValueError(
                    f"Text at index {index} contains "
                    f"{token_count} tokens, exceeding "
                    f"the model limit of {max_tokens}"
                )
        
        start_time = perf_counter()
        try:
            embeddings = self.model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False
            )
            embeddings = embeddings.tolist()
        except Exception as exc:
            logger.error(
                "Embedding generation failed: %s",
                type(exc).__name__
            )
            raise EmbeddingError(
                "Failed to generate embeddings"
            ) from exc
        # Validate embedding count
        if len(embeddings) != len(texts):
            raise EmbeddingError(
                "Embedding count does not match input count"
            )
        # Validate each embedding
        for embedding in embeddings:
            if len(embedding) != self.dimensions:
                raise EmbeddingError(
                    "Unexpected embedding dimensions"
                )
            if not all(
                math.isfinite(value)
                for value in embedding
            ):
                raise EmbeddingError(
                    "Embedding contains invalid values"
                )
        elapsed_time = perf_counter() - start_time
        logger.info(
            "Generated %d embeddings | "
            "Dimensions: %d | "
            "Latency: %.3f seconds",
            len(embeddings),
            self.dimensions,
            elapsed_time
        )
        return embeddings