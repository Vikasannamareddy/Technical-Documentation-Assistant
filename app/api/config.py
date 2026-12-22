from typing import Self
from pydantic import Field,model_validator
from pydantic_settings import BaseSettings,SettingsConfigDict
from app.api.schemas import (
    MAX_QUERY_CHARS,
    MAX_TOP_K,
    MAX_SOURCE_CHARS
)
class APISettings(BaseSettings):
    model_config=SettingsConfigDict(
        env_prefix="API_",
        env_file=".env.api",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        frozen=True
    )
    max_query_chars:int=Field(
        default=MAX_QUERY_CHARS,
        ge=1,
        le=MAX_QUERY_CHARS
    )
    max_top_k:int=Field(
        default=MAX_TOP_K,
        ge=1,
        le=MAX_TOP_K
    )
    default_top_k:int=Field(
        default=10,
        ge=1,
        le=MAX_TOP_K
    )
    max_source_chars:int=Field(
        default=MAX_SOURCE_CHARS,
        ge=1,
        le=MAX_SOURCE_CHARS
    )
    cache_enabled:bool=False
    cache_max_entries:int=Field(
        default=256,
        ge=1,
        le=10000
    )
    cache_ttl_seconds:int=Field(
        default=900,
        ge=1,
        le=86400
    )
    cache_namespace:str=Field(
        default="technical_documentation_v2",
        min_length=1,
        max_length=256
    )
    @model_validator(mode="after")
    def validate_top_k_configuration(self)->Self:
        if self.default_top_k>self.max_top_k:
            raise ValueError(
                "API_DEFAULT_TOP_K cannot exceed API_MAX_TOP_K"
            )
        return self