import logging
from time import perf_counter
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp,Scope,Receive,Send,Message
logger=logging.getLogger(__name__)
PROCESS_TIME_HEADER="X-Process-Time-MS"
def calculate_process_time_ms(
    started_at:float
)->float:
    return (
        perf_counter()-started_at
    )*1000
def format_process_time(
    started_at:float
)->str:
    return f"{calculate_process_time_ms(started_at):.3f}"
class ProcessTimeMiddleware:
    def __init__(
        self,
        app:ASGIApp
    ):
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
        started_at=perf_counter()
        state=scope.setdefault(
            "state",
            {}
        )
        state["process_started_at"]=started_at
        async def send_with_process_time(
            message:Message
        )->None:
            if message["type"]=="http.response.start":
                process_time=format_process_time(
                    started_at
                )
                headers=MutableHeaders(
                    scope=message
                )
                headers[PROCESS_TIME_HEADER]=process_time
                logger.info(
                    "HTTP processing time | request_id=%s | status_code=%d | process_time_ms=%s",
                    state.get("request_id","unknown"),
                    message["status"],
                    process_time
                )
            await send(message)
        await self.app(
            scope,
            receive,
            send_with_process_time
        )