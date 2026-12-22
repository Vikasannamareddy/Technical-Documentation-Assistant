from typing import Literal
from functools import lru_cache
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
class Settings(BaseSettings):
    # Application settings
    APP_NAME: str = "Technical Documentation Assistant"
    APP_ENV: str = "development"
    DEBUG: bool = True

    # Groq LLM settings
    GROQ_API_KEY: SecretStr
    GROQ_CHAT_MODEL: str = "openai/gpt-oss-20b"

    GROQ_TIMEOUT: float = Field(default=30.0, gt=0)
    GROQ_MAX_RETRIES: int = Field(default=3, ge=0)

    # Local embedding settings
    EMBEDDING_MODEL: str = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    EMBEDDING_DIMENSIONS: int = Field(
        default=384,
        gt=0
    )
    EMBEDDING_BATCH_SIZE: int = Field(
        default=8,
        gt=0
    )
    EMBEDDING_DEVICE: str = "cpu"

   
    # Qdrant configuration
    QDRANT_MODE: Literal["local", "server"] = "local"
    QDRANT_PATH: str = "data/qdrant"
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: SecretStr | None = None
    QDRANT_COLLECTION_NAME: str = "technical_documentation"
    QDRANT_TIMEOUT: float = Field(
        default=30.0,
        gt=0
    )
    QDRANT_BATCH_SIZE: int = Field(
        default=64,
        gt=0
    )

    # Chunking settings
    CHUNK_SIZE: int = Field(default=1000, gt=0)
    CHUNK_OVERLAP: int = Field(default=150,ge=0)
    CHUNK_SIZE_TOKENS: int = Field(default=240, gt=0)
    CHUNK_OVERLAP_TOKENS: int = Field(default=40, ge=0)

    BM25_K1:float=1.2
    BM25_B:float=0.75
    BM25_TOP_K:int=5
    BM25_SCROLL_BATCH_SIZE:int=100
    BM25_EXPAND_IDENTIFIERS:bool=True

    HYBRID_SEMANTIC_TOP_K:int=10
    HYBRID_BM25_TOP_K:int=10
    HYBRID_TOP_K:int=5
    HYBRID_SEMANTIC_WEIGHT:float=0.5
    HYBRID_BM25_WEIGHT:float=0.5
    HYBRID_RRF_K:int=60
    HYBRID_ENABLE_FALLBACK:bool=False

    RERANKER_ENABLED:bool=False
    RERANKER_MODEL:str="cross-encoder/ms-marco-MiniLM-L6-v2"
    RERANKER_DEVICE:str="cpu"
    RERANKER_BATCH_SIZE:int=8
    RERANKER_MAX_LENGTH:int=512
    RERANKER_CANDIDATE_TOP_K:int=10
    RERANKER_TOP_K:int=5
    RERANKER_ENABLE_FALLBACK:bool=False

    CONTEXT_MAX_DOCUMENTS:int=5
    CONTEXT_MAX_TOKENS:int=2000
    CONTEXT_ENABLE_DEDUPLICATION:bool=True
    CONTEXT_ENABLE_NEAR_DUPLICATE_FILTER:bool=True
    CONTEXT_DUPLICATE_SIMILARITY_THRESHOLD:float=0.90
    CONTEXT_MIN_DOCUMENT_CHARS:int=30
    CONTEXT_MAX_QUERY_CHARS:int=4000
    LLM_MAX_OUTPUT_TOKENS:int=1024
    LLM_TOKEN_SAFETY_MARGIN:int=256
    LLM_TOKEN_ENCODING:str="o200k_harmony"
    LLM_CONTEXT_WINDOW:int=8192
    LLM_MESSAGE_OVERHEAD_TOKENS:int=8
    LLM_REPLY_OVERHEAD_TOKENS:int=8

    GROQ_TEMPERATURE:float=0.1
    GENERATION_REQUIRE_CITATIONS:bool=True
    GENERATION_MAX_REPAIR_ATTEMPTS:int=1

    RELEVANCE_GATE_ENABLED:bool=False
    RELEVANCE_GATE_MIN_SCORE:float|None=None
    # Retrieval settings
    RETRIEVAL_TOP_K: int = Field(default=5, gt=0)
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )
    @model_validator(mode="after")
    def validate_chunk_settings(self):
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            raise ValueError(
                "CHUNK_OVERLAP must be smaller "
                "than CHUNK_SIZE"
            )
        if self.CHUNK_OVERLAP_TOKENS >= self.CHUNK_SIZE_TOKENS:
            raise ValueError(
                "CHUNK_OVERLAP_TOKENS must be smaller "
                "than CHUNK_SIZE_TOKENS"
            )
        return self

@lru_cache
def get_settings() -> Settings:
    return Settings()