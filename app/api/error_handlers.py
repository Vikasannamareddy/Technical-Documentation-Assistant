import logging
from uuid import uuid4
from http import HTTPStatus
from fastapi import FastAPI,Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from app.api.exceptions import APIError
from app.api.error_models import ErrorResponse,ValidationIssue
from app.api.response_metadata import ResponseMetadata
from app.api.middleware.request_id import REQUEST_ID_HEADER
from app.api.middleware.process_time import (
    PROCESS_TIME_HEADER,
    format_process_time
)
logger=logging.getLogger(__name__)
HTTP_ERROR_MAPPING={
    400:("BAD_REQUEST","Invalid request"),
    401:("UNAUTHORIZED","Authentication required"),
    403:("FORBIDDEN","Access denied"),
    404:("NOT_FOUND","Not Found"),
    405:("METHOD_NOT_ALLOWED","Method Not Allowed"),
    409:("CONFLICT","Request conflict"),
    413:("PAYLOAD_TOO_LARGE","Request payload is too large"),
    422:("VALIDATION_ERROR","Request validation failed"),
    429:("RATE_LIMIT_EXCEEDED","Too many requests"),
    500:("INTERNAL_SERVER_ERROR","Internal Server Error"),
    502:("ANSWER_GENERATION_FAILED","Answer generation failed"),
    503:("SERVICE_UNAVAILABLE","RAG service is not ready"),
    504:("UPSTREAM_TIMEOUT","External service timed out")
}
VALIDATION_MESSAGES={
    "missing":"Required field is missing",
    "string_type":"Must be a string",
    "int_type":"Must be an integer",
    "string_too_short":"Input is too short",
    "string_too_long":"Input exceeds the maximum length",
    "greater_than_equal":"Input is below the minimum value",
    "less_than_equal":"Input exceeds the maximum value",
    "extra_forbidden":"Unexpected field",
    "json_invalid":"Malformed JSON request",
    "value_error":"Invalid field value"
}
SAFE_LOCATION_FIELDS=frozenset({
    "body",
    "query",
    "path",
    "header",
    "cookie",
    "top_k",
    "source"
})
FORWARDED_ERROR_HEADERS=frozenset({
    "allow",
    "www-authenticate",
    "retry-after"
})
def resolve_http_error(status_code:int)->tuple[str,str]:
    if status_code in HTTP_ERROR_MAPPING:
        return HTTP_ERROR_MAPPING[status_code]
    try:
        message=HTTPStatus(status_code).phrase
    except ValueError:
        message="Request failed"
    return "HTTP_ERROR",message
def sanitize_validation_issue(error:dict)->ValidationIssue:
    location=[]
    for part in error.get("loc",()):
        if isinstance(part,int):
            location.append(part)
        elif isinstance(part,str) and part in SAFE_LOCATION_FIELDS:
            location.append(part)
        else:
            location.append("<field>")
    error_type=error.get("type","validation_error")
    message=VALIDATION_MESSAGES.get(
        error_type,
        "Invalid request input"
    )
    return ValidationIssue(
        loc=location,
        msg=message,
        type=error_type
    )
def build_error_response(
    request:Request,
    status_code:int,
    error_code:str,
    detail:str|list[ValidationIssue],
    extra_headers:dict[str,str]|None=None,
    include_fallback_timing:bool=False
)->JSONResponse:
    request_id=getattr(
        request.state,
        "request_id",
        None
    )
    if request_id is None:
        request_id=str(uuid4())
        request.state.request_id=request_id
    metadata=ResponseMetadata.create(
        request_id=request_id,
        api_version=request.app.version
    )
    error_response=ErrorResponse(
        error_code=error_code,
        detail=detail,
        metadata=metadata
    )
    headers={
        name:value
        for name,value in (extra_headers or {}).items()
        if name.lower() in FORWARDED_ERROR_HEADERS
    }
    headers[REQUEST_ID_HEADER]=request_id
    if include_fallback_timing:
        started_at=getattr(
            request.state,
            "process_started_at",
            None
        )
        if started_at is not None:
            headers[PROCESS_TIME_HEADER]=format_process_time(
                started_at
            )
    return JSONResponse(
        status_code=status_code,
        content=error_response.model_dump(mode="json"),
        headers=headers
    )
async def api_exception_handler(
    request:Request,
    exc:APIError
)->JSONResponse:
    logger.warning(
        "API error | request_id=%s | error_code=%s",
        getattr(request.state,"request_id","unknown"),
        exc.error_code
    )
    return build_error_response(
        request=request,
        status_code=exc.status_code,
        error_code=exc.error_code,
        detail=exc.public_message
    )
async def http_exception_handler(
    request:Request,
    exc:StarletteHTTPException
)->JSONResponse:
    error_code,message=resolve_http_error(
        exc.status_code
    )
    return build_error_response(
        request=request,
        status_code=exc.status_code,
        error_code=error_code,
        detail=message,
        extra_headers=exc.headers
    )
async def validation_exception_handler(
    request:Request,
    exc:RequestValidationError
)->JSONResponse:
    issues=[
        sanitize_validation_issue(error)
        for error in exc.errors()
    ]
    return build_error_response(
        request=request,
        status_code=422,
        error_code="VALIDATION_ERROR",
        detail=issues
    )
async def unexpected_exception_handler(
    request:Request,
    exc:Exception
)->JSONResponse:
    logger.error(
    "Unexpected API error | request_id=%s | error_type=%s",
    getattr(request.state,"request_id","unknown"),
    type(exc).__name__,
    extra={
        "request_id":getattr(
            request.state,
            "request_id",
            None
        )
    })
    return build_error_response(
        request=request,
        status_code=500,
        error_code="INTERNAL_SERVER_ERROR",
        detail="Internal Server Error",
        include_fallback_timing=True
    )
def register_exception_handlers(application:FastAPI)->None:
    application.add_exception_handler(
        APIError,
        api_exception_handler
    )
    application.add_exception_handler(
        StarletteHTTPException,
        http_exception_handler
    )
    application.add_exception_handler(
        RequestValidationError,
        validation_exception_handler
    )
    application.add_exception_handler(
        Exception,
        unexpected_exception_handler
    )