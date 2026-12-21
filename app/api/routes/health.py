from typing import Annotated,Any
from fastapi import APIRouter,Depends
from app.api.dependencies import get_rag_service
router=APIRouter(
    tags=["System"]
)
@router.get("/health")
async def health()->dict[str,str]:
    return {
        "status":"healthy"
    }
@router.get(
    "/ready",
    responses={
        503:{"description":"RAG service unavailable"}
    }
)
async def readiness(
    service:Annotated[Any,Depends(get_rag_service)]
)->dict[str,str]:
    return {
        "status":"ready"
    }