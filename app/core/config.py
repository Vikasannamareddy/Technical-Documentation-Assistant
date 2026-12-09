
from functools import lru_cache
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
class Settings(BaseSettings):
    # Application settings
    APP_NAME: str = "Technical Documentation Assistant"
    APP_ENV: str = "development"
    DEBUG: bool = True
    # OpenAI settings
    OPENAI_API_KEY: SecretStr
    OPENAI_CHAT_MODEL: str = "gpt-4o-mini"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
    # Qdrant settings
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: SecretStr | None = None
    QDRANT_COLLECTION_NAME: str = "technical_documentation"
    # Chunking settings
    CHUNK_SIZE: int = Field(default=1000, gt=0)
    CHUNK_OVERLAP: int = Field(default=150, ge=0)
    # Retrieval settings
    RETRIEVAL_TOP_K: int = Field(default=5, gt=0)
    # Environment configuration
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
                "CHUNK_OVERLAP must be smaller than CHUNK_SIZE"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
