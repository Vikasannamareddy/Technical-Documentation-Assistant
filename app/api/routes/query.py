import logging
from typing import Annotated,Any
from fastapi import APIRouter,Depends,HTTPException,status
from app.api.config import APISettings
from fastapi import Request
from app.api.response_metadata import ResponseMetadata
from app.api.exceptions import AnswerGenerationAPIError
from app.api.error_models import ErrorResponse
from app.api.exceptions import OperationalLimitAPIError
from app.api.dependencies import (
    get_rag_service,
    get_api_settings
)
from app.api.schemas import QueryRequest,QueryResponse
from app.generation.exceptions import GenerationError
logger=logging.getLogger(__name__)
router=APIRouter(
    prefix="/api/v1",
    tags=["Query"]
)
RAGServiceDependency=Annotated[
    Any,
    Depends(get_rag_service)
]
APISettingsDependency=Annotated[
    APISettings,
    Depends(get_api_settings)
]
def validate_operational_limits(
    request:QueryRequest,
    settings:APISettings
)->int:
    if len(request.query)>settings.max_query_chars:
        raise OperationalLimitAPIError(
            field="query",
            limit=settings.max_query_chars
        )
    if request.source is not None:
        if len(request.source)>settings.max_source_chars:
            raise OperationalLimitAPIError(
                field="source",
                limit=settings.max_source_chars
            )
    effective_top_k=(
        request.top_k
        if request.top_k is not None
        else settings.default_top_k
    )
    if effective_top_k>settings.max_top_k:
        raise OperationalLimitAPIError(
            field="top_k",
            limit=settings.max_top_k
        )
    return effective_top_k
@router.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a technical documentation question",
    description=(
        "Retrieve relevant documentation and generate "
        "an answer with citations. Deployment settings "
        "may impose stricter request limits."
    ),
    responses={
    422:{
        "model":ErrorResponse,
        "description":"Invalid request"
    },
    500:{
        "model":ErrorResponse,
        "description":"Internal server error"
    },
    502:{
        "model":ErrorResponse,
        "description":"Answer generation failed"
    },
    503:{
        "model":ErrorResponse,
        "description":"RAG service unavailable"
    }
}
)
def query(
    request:QueryRequest,
    service:RAGServiceDependency,
    settings:APISettingsDependency,
    http_request:Request
)->QueryResponse:
    effective_top_k=validate_operational_limits(
        request=request,
        settings=settings
    )
    logger.info(
        "Received technical documentation query | top_k=%d",
        effective_top_k
    )
    try:
        result=service.ask(
            query=request.query,
            top_k=effective_top_k,
            source=request.source
        )
    except GenerationError as exc:
        logger.warning(
            "Answer generation failed | error_type=%s",
            type(exc).__name__
        )
        raise AnswerGenerationAPIError() from exc
    metadata=ResponseMetadata.create(
    request_id=http_request.state.request_id,
    api_version=http_request.app.version
    )
    response=QueryResponse.from_rag_response(
        result=result,
        metadata=metadata
    )
    logger.info(
        "Query completed | Status: %s | Citations: %d | RAG latency: %.3f ms",
        response.status,
        len(response.citations),
        response.diagnostics.total_latency_ms
    )
    return response