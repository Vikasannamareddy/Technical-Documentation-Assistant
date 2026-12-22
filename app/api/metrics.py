from time import perf_counter
from fastapi import APIRouter,Request,Response
from prometheus_client import (
    CollectorRegistry,
    Counter,
    Histogram,
    CONTENT_TYPE_LATEST,
    generate_latest
)
from starlette.types import ASGIApp,Scope,Receive,Send,Message
from app.core.observability import relevance_observer
KNOWN_ROUTES=frozenset({
    "/",
    "/health",
    "/ready",
    "/api/v1/query",
    "/docs",
    "/redoc",
    "/openapi.json"
})
KNOWN_METHODS=frozenset({
    "GET",
    "POST",
    "PUT",
    "PATCH",
    "DELETE",
    "HEAD",
    "OPTIONS"
})
LATENCY_BUCKETS=(
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0
)
class APIMetrics:
    def __init__(self):
        self.registry=CollectorRegistry()
        self.http_requests=Counter(
            "rag_http_requests_total",
            "Total HTTP responses",
            ["method","route","status"],
            registry=self.registry
        )
        self.http_latency=Histogram(
            "rag_http_request_duration_seconds",
            "HTTP processing time until response start",
            ["method","route"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry
        )
        self.cache_lookups=Counter(
            "rag_cache_lookups_total",
            "Cache lookup outcomes",
            ["status"],
            registry=self.registry
        )
        self.pipeline_executions=Counter(
            "rag_pipeline_executions_total",
            "RAG pipeline execution attempts",
            registry=self.registry
        )
        self.query_responses=Counter(
            "rag_query_responses_total",
            "Successful HTTP query response outcomes",
            ["status"],
            registry=self.registry
        )
        self.retrieval_latency=Histogram(
            "rag_retrieval_duration_seconds",
            "Retrieval latency for non-cached completed queries",
            buckets=LATENCY_BUCKETS,
            registry=self.registry
        )
        self.llm_latency=Histogram(
            "rag_llm_duration_seconds",
            "Reported LLM latency for completed non-cached queries",
            buckets=LATENCY_BUCKETS,
            registry=self.registry
        )
        self.llm_completed_requests=Counter(
            "rag_llm_completed_requests_total",
            "Completed queries that called the LLM",
            registry=self.registry
        )
        self.llm_attempts=Counter(
            "rag_llm_reported_attempts_total",
            "Reported generation attempts from completed queries",
            registry=self.registry
        )
        self.llm_tokens=Counter(
            "rag_llm_reported_tokens_total",
            "Reported token consumption from completed queries",
            ["kind"],
            registry=self.registry
        )
        self.relevance_decisions=Counter(
            "rag_relevance_decisions_total",
            "Semantic relevance gate decisions",
            ["decision"],
            registry=self.registry
        )
    def observe_http(
        self,
        method:str,
        path:str,
        status:int,
        latency_seconds:float
    )->None:
        route=path if path in KNOWN_ROUTES else "other"
        normalized_method=(
            method if method in KNOWN_METHODS else "OTHER"
        )
        self.http_requests.labels(
            method=normalized_method,
            route=route,
            status=str(status)
        ).inc()
        self.http_latency.labels(
            method=normalized_method,
            route=route
        ).observe(latency_seconds)
    def observe_cache(self,status:str)->None:
        self.cache_lookups.labels(
            status=status.upper()
        ).inc()
    def record_relevance(self,accepted:bool)->None:
        decision="accepted" if accepted else "rejected"
        self.relevance_decisions.labels(
            decision=decision
        ).inc()
    def record_query(
        self,
        response,
        cache_status:str
    )->None:
        self.query_responses.labels(
            status=response.status
        ).inc()
        if cache_status=="HIT":
            return
        context=response.diagnostics.context
        generation=response.diagnostics.generation
        self.retrieval_latency.observe(
            context.retrieval_latency_ms/1000
        )
        if not generation.api_called:
            return
        self.llm_completed_requests.inc()
        self.llm_latency.observe(
            generation.llm_latency_ms/1000
        )
        self.llm_attempts.inc(
            generation.generation_attempts
        )
        usage=generation.usage
        token_counts={
            "prompt":usage.prompt_tokens,
            "completion":usage.completion_tokens,
            "total":usage.total_tokens
        }
        for kind,value in token_counts.items():
            if value is not None:
                self.llm_tokens.labels(
                    kind=kind
                ).inc(value)
class MetricsMiddleware:
    def __init__(
        self,
        app:ASGIApp,
        metrics:APIMetrics
    ):
        self.app=app
        self.metrics=metrics
    async def __call__(
        self,
        scope:Scope,
        receive:Receive,
        send:Send
    )->None:
        if (
            scope["type"]!="http"
            or scope.get("path")=="/metrics"
        ):
            await self.app(
                scope,
                receive,
                send
            )
            return
        started_at=perf_counter()
        recorded=False
        observer_token=relevance_observer.set(
            self.metrics.record_relevance
        )
        def observe(status:int)->None:
            nonlocal recorded
            if recorded:
                return
            self.metrics.observe_http(
                method=scope["method"],
                path=scope["path"],
                status=status,
                latency_seconds=perf_counter()-started_at
            )
            recorded=True
        async def send_with_metrics(
            message:Message
        )->None:
            if message["type"]=="http.response.start":
                observe(message["status"])
            await send(message)
        try:
            await self.app(
                scope,
                receive,
                send_with_metrics
            )
        except Exception:
            if not recorded:
                observe(500)
            raise
        finally:
            relevance_observer.reset(observer_token)
router=APIRouter(tags=["Monitoring"])
@router.get("/metrics",include_in_schema=False)
async def metrics_endpoint(request:Request)->Response:
    metrics=request.app.state.metrics
    return Response(
        content=generate_latest(metrics.registry),
        headers={
            "Content-Type":CONTENT_TYPE_LATEST
        }
    )