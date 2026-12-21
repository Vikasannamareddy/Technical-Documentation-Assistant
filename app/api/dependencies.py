from typing import Any
from fastapi import HTTPException,Request,status
async def get_rag_service(request:Request)->Any:
    service=getattr(
        request.app.state,
        "rag_service",
        None
    )
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG service is not ready"
        )
    return service