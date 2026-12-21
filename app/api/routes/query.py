import logging
from typing import Annotated,Any
from fastapi import APIRouter,Depends,HTTPException,status
from app.api.dependencies import get_rag_service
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
@router.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a technical documentation question",
    description=(
        "Retrieve relevant technical documentation and "
        "generate an answer with citations using the RAG pipeline."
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
    service:RAGServiceDependency
)->QueryResponse:
    logger.info("Received technical documentation query")
    try:
        result=service.ask(
            query=request.query,
            top_k=request.top_k,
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
    response=QueryResponse.from_rag_response(
        result
    )
    logger.info(
        "Query completed | Status: %s | Citations: %d | RAG latency: %.3f ms",
        response.status,
        len(response.citations),
        response.diagnostics.total_latency_ms
    )
    return response