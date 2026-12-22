import logging
from uuid import uuid4
from fastapi import Request
from fastapi.responses import PlainTextResponse
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp,Scope,Receive,Send,Message
from app.core.observability import request_id_context
from app.api.middleware.process_time import (
    PROCESS_TIME_HEADER,
    format_process_time
)
logger=logging.getLogger(__name__)
REQUEST_ID_HEADER="X-Request-ID"
class RequestIDMiddleware:
    def __init__(self,app:ASGIApp):
        self.app=app
    async def __call__(
        self,
        scope:Scope,
        receive:Receive,
        send:Send
    )->None:
        if scope["type"]!="http":
            await self.app(
                scope,
                receive,
                send
            )
            return
        request_id=str(uuid4())
        state=scope.setdefault("state",{})
        state["request_id"]=request_id
        context_token=request_id_context.set(
            request_id
        )
        async def send_with_request_id(
            message:Message
        )->None:
            if message["type"]=="http.response.start":
                headers=MutableHeaders(
                    scope=message
                )
                headers[REQUEST_ID_HEADER]=request_id
                logger.info(
                    "HTTP response | request_id=%s | status_code=%d",
                    request_id,
                    message["status"]
                )
            await send(message)
        try:
            logger.info(
                "HTTP request started | request_id=%s | method=%s",
                request_id,
                scope["method"]
            )
            await self.app(
                scope,
                receive,
                send_with_request_id
            )
        finally:
            request_id_context.reset(
                context_token
            )
async def internal_server_error(
    request:Request,
    exc:Exception
)->PlainTextResponse:
    request_id=getattr(
        request.state,
        "request_id",
        None
    )
    if request_id is None:
        request_id=str(uuid4())
    headers={
        REQUEST_ID_HEADER:request_id
    }
    started_at=getattr(
        request.state,
        "process_started_at",
        None
    )
    if started_at is not None:
        headers[PROCESS_TIME_HEADER]=format_process_time(
            started_at
        )
    logger.error(
        "Unhandled application error | request_id=%s | error_type=%s | process_time_ms=%s",
        request_id,
        type(exc).__name__,
        headers.get(PROCESS_TIME_HEADER,"unavailable")
    )
    return PlainTextResponse(
        content="Internal Server Error",
        status_code=500,
        headers=headers
    )