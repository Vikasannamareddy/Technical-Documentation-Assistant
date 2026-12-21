import logging
from contextlib import asynccontextmanager
from typing import Any,AsyncContextManager,Callable
from fastapi import FastAPI
from app.api.config import APISettings
from app.api.middleware.request_id import (
    RequestIDMiddleware,
    internal_server_error
)
from app.api.middleware.process_time import ProcessTimeMiddleware
from app.api.routes.health import router as health_router
from app.api.routes.query import router as query_router
logger=logging.getLogger(__name__)
ServiceFactory=Callable[[],AsyncContextManager[Any]]
APP_NAME="Technical Documentation Assistant"
APP_VERSION="1.0.0"
def create_app(
    service_factory:ServiceFactory|None=None,
    api_settings:APISettings|None=None
)->FastAPI:
    settings=(
        api_settings
        if api_settings is not None
        else APISettings()
    )
    @asynccontextmanager
    async def lifespan(application:FastAPI):
        logger.info("Application startup started")
        application.state.rag_service=None
        try:
            if service_factory is None:
                logger.warning(
                    "RAG service factory is not configured"
                )
                yield
                return
            async with service_factory() as service:
                if service is None or not callable(
                    getattr(service,"ask",None)
                ):
                    raise RuntimeError(
                        "Service factory must provide a valid RAG service"
                    )
                application.state.rag_service=service
                logger.info(
                    "RAG service initialized successfully"
                )
                try:
                    yield
                finally:
                    application.state.rag_service=None
        finally:
            application.state.rag_service=None
            logger.info("Application lifespan ended")
    application=FastAPI(
        title=APP_NAME,
        version=APP_VERSION,
        description=(
            "Retrieval-Augmented Generation API for "
            "Python and FastAPI technical documentation."
        ),
        lifespan=lifespan
    )
    application.state.rag_service=None
    application.state.api_settings=settings
    application.add_middleware(
        RequestIDMiddleware
    )
    application.add_middleware(
        ProcessTimeMiddleware
    )
    application.add_exception_handler(
        Exception,
        internal_server_error
    )
    @application.get(
        "/",
        tags=["System"]
    )
    async def root()->dict[str,str]:
        return {
            "name":APP_NAME,
            "version":APP_VERSION,
            "documentation":"/docs"
        }
    application.include_router(
        health_router
    )
    application.include_router(
        query_router
    )
    return application