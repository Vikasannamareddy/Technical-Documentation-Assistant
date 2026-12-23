import logging
from contextlib import asynccontextmanager
from typing import Any,AsyncContextManager,Callable
from fastapi import FastAPI,Depends
from app.api.config import APISettings
from app.api.middleware.request_id import RequestIDMiddleware
from app.api.middleware.process_time import ProcessTimeMiddleware
from app.api.error_handlers import register_exception_handlers
from app.api.query_cache import TTLCache
from app.api.metrics import APIMetrics,MetricsMiddleware
from app.api.metrics import router as metrics_router
from app.api.routes.health import router as health_router
from app.api.routes.query import router as query_router
from app.api.security import (
    QuerySecurity,
    enforce_query_security
)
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
        application.state.query_cache.clear()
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
            application.state.query_cache.clear()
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
    application.state.query_cache=TTLCache(
        max_entries=settings.cache_max_entries,
        ttl_seconds=settings.cache_ttl_seconds
    )
    application.state.metrics=APIMetrics()
    application.state.query_security=QuerySecurity.from_environment()
    application.add_middleware(
        RequestIDMiddleware
    )
    application.add_middleware(
        ProcessTimeMiddleware
    )
    application.add_middleware(
        MetricsMiddleware,
        metrics=application.state.metrics
    )
    register_exception_handlers(application)
    @application.get("/",tags=["System"])
    async def root()->dict[str,str]:
        return {
            "name":APP_NAME,
            "version":APP_VERSION,
            "documentation":"/docs"
        }
    application.include_router(health_router)
    application.include_router(
        query_router,
        dependencies=[
            Depends(enforce_query_security)
        ]
    )
    application.include_router(metrics_router)
    return application