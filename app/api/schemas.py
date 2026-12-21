from typing import Annotated,Literal
from pydantic import BaseModel,ConfigDict,Field,field_validator
from app.generation.generation_models import RAGResponse
from app.api.response_metadata import ResponseMetadata
from app.api.input_validation import (
    validate_query_characters,
    validate_source_characters
)
MAX_QUERY_CHARS=4000
MAX_TOP_K=50
MAX_SOURCE_CHARS=2048
NonNegativeInt=Annotated[int,Field(ge=0)]
LatencyMs=Annotated[float,Field(ge=0,allow_inf_nan=False)]
class QueryRequest(BaseModel):
    model_config=ConfigDict(
        strict=True,
        extra="forbid",
        str_strip_whitespace=True
    )
    query:str=Field(
        min_length=1,
        max_length=MAX_QUERY_CHARS,
        description="Technical documentation question"
    )
    top_k:int|None=Field(
        default=None,
        ge=1,
        le=MAX_TOP_K,
        description="Number of documents to retrieve"
    )
    source:str|None=Field(
        default=None,
        min_length=1,
        max_length=MAX_SOURCE_CHARS,
        description="Optional exact document source filter"
    )
    @field_validator("query",mode="before")
    @classmethod
    def validate_query(cls,value:object)->object:
        if isinstance(value,str):
            return validate_query_characters(value)
        return value
    @field_validator("source",mode="before")
    @classmethod
    def validate_source(cls,value:object)->object:
        if isinstance(value,str):
            return validate_source_characters(value)
        return value
class APIResponseModel(BaseModel):
    model_config=ConfigDict(
        from_attributes=True,
        allow_inf_nan=False
    )
class CitationResponse(APIResponseModel):
    citation_id:str
    chunk_id:str
    source:str
    title:str
    framework:str
    topic:str
class TokenUsageResponse(APIResponseModel):
    prompt_tokens:NonNegativeInt|None
    completion_tokens:NonNegativeInt|None
    total_tokens:NonNegativeInt|None
class ContextDiagnosticsResponse(APIResponseModel):
    requested_top_k:NonNegativeInt
    retrieved_document_count:NonNegativeInt
    selected_document_count:NonNegativeInt
    filtered_document_count:NonNegativeInt
    unique_source_count:NonNegativeInt
    context_token_count:NonNegativeInt
    estimated_input_tokens:NonNegativeInt
    retrieval_latency_ms:LatencyMs
    prompt_building_latency_ms:LatencyMs
class GenerationDiagnosticsResponse(APIResponseModel):
    model:str|None
    api_called:bool
    finish_reason:str|None
    usage:TokenUsageResponse
    llm_latency_ms:LatencyMs
    citation_validation_latency_ms:LatencyMs
    generation_attempts:NonNegativeInt
    repair_attempts:NonNegativeInt
    repair_succeeded:bool
class QueryDiagnosticsResponse(APIResponseModel):
    total_latency_ms:LatencyMs
    context:ContextDiagnosticsResponse
    generation:GenerationDiagnosticsResponse
class QueryResponse(APIResponseModel):
    query:str
    answer:str
    status:Literal["answered","insufficient_evidence"]
    citations:list[CitationResponse]
    diagnostics:QueryDiagnosticsResponse
    metadata:ResponseMetadata|None=None
    @classmethod
    def from_rag_response(
        cls,
        result:RAGResponse,
        metadata:ResponseMetadata|None=None
    )->"QueryResponse":
        citations=[
            CitationResponse.model_validate(citation)
            for citation in result.citations
        ]
        context=ContextDiagnosticsResponse.model_validate(
            result.context_diagnostics
        )
        generation=GenerationDiagnosticsResponse.model_validate(
            result.answer_result.diagnostics
        )
        diagnostics=QueryDiagnosticsResponse(
            total_latency_ms=result.total_latency_ms,
            context=context,
            generation=generation
        )
        return cls(
            query=result.query,
            answer=result.answer,
            status=result.status,
            citations=citations,
            diagnostics=diagnostics,
            metadata=metadata
        )