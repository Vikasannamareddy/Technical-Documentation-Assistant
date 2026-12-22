import logging
from typing import Annotated,Any
from fastapi import APIRouter,Depends,HTTPException,status
from app.api.config import APISettings
from fastapi import Request
from app.api.response_metadata import ResponseMetadata
from app.api.exceptions import AnswerGenerationAPIError
from app.api.error_models import ErrorResponse
from app.api.exceptions import OperationalLimitAPIError
from fastapi import Response
from app.api.query_cache import generate_cache_key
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
    http_request:Request,
    http_response:Response
)->QueryResponse:
    effective_top_k=validate_operational_limits(
        request,
        settings
    )
    cache=http_request.app.state.query_cache
    metrics=http_request.app.state.metrics
    cache_status="BYPASS"
    cache_key=None
    result_response=None
    if settings.cache_enabled:
        cache_key=generate_cache_key(
            query=request.query,
            top_k=effective_top_k,
            source=request.source,
            namespace=settings.cache_namespace
        )
        result_response=cache.get(cache_key)
        cache_status=(
            "HIT"
            if result_response is not None
            else "MISS"
        )
    metrics.observe_cache(cache_status)
    if result_response is None:
        metrics.pipeline_executions.inc()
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
        result_response=QueryResponse.from_rag_response(
            result=result
        )
        if (
            cache_key is not None
            and result_response.status=="answered"
            and result_response.citations
        ):
            cache.put(
                cache_key,
                result_response
            )
    metadata=ResponseMetadata.create(
        request_id=http_request.state.request_id,
        api_version=http_request.app.version
    )
    final_response=result_response.model_copy(
        update={"metadata":metadata}
    )
    http_response.headers["X-Cache"]=cache_status
    logger.info(
        "Query completed | request_id=%s | cache=%s | status=%s | citations=%d",
        http_request.state.request_id,
        cache_status,
        final_response.status,
        len(final_response.citations)
    )
    metrics.record_query(
    response=final_response,
    cache_status=cache_status
    )
    return final_response