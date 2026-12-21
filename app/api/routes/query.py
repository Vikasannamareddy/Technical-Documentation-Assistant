import logging
from typing import Annotated,Any
from fastapi import APIRouter,Depends,HTTPException,status
from app.api.config import APISettings
from fastapi import Request
from app.api.response_metadata import ResponseMetadata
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
        raise HTTPException(
            status_code=422,
            detail=(
                f"Query exceeds the configured maximum of "
                f"{settings.max_query_chars} characters"
            )
        )
    if (
        request.source is not None
        and len(request.source)>settings.max_source_chars
    ):
        raise HTTPException(
            status_code=422,
            detail=(
                f"Source exceeds the configured maximum of "
                f"{settings.max_source_chars} characters"
            )
        )
    effective_top_k=(
        request.top_k
        if request.top_k is not None
        else settings.default_top_k
    )
    if effective_top_k>settings.max_top_k:
        raise HTTPException(
            status_code=422,
            detail=(
                f"top_k exceeds the configured maximum of "
                f"{settings.max_top_k}"
            )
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
        502:{
            "description":"Answer generation failed"
        },
        503:{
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
            "Answer generation failed: %s",
            type(exc).__name__
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Answer generation failed"
        ) from exc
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