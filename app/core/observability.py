import json
import logging
import sys
from contextvars import ContextVar
from datetime import datetime,timezone
from typing import Callable
request_id_context:ContextVar[str|None]=ContextVar(
    "request_id",
    default=None
)
relevance_observer:ContextVar[Callable[[bool],None]|None]=ContextVar(
    "relevance_observer",
    default=None
)
def record_relevance_decision(accepted:bool)->None:
    observer=relevance_observer.get()
    if observer is not None:
        observer(accepted)
class JSONFormatter(logging.Formatter):
    def format(self,record:logging.LogRecord)->str:
        request_id=(
            getattr(record,"request_id",None)
            or request_id_context.get()
        )
        payload={
            "timestamp":datetime.fromtimestamp(
                record.created,
                timezone.utc
            ).isoformat(),
            "level":record.levelname,
            "logger":record.name,
            "message":record.getMessage(),
            "request_id":request_id
        }
        return json.dumps(
            payload,
            ensure_ascii=True
        )
def configure_json_logging(
    level:int=logging.INFO
)->None:
    handler=logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    for logger_name in (
        "app.api",
        "app.retrieval.relevance_gate"
    ):
        logger=logging.getLogger(logger_name)
        logger.handlers=[handler]
        logger.setLevel(level)
        logger.propagate=False