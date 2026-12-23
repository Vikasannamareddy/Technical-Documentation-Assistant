import json
import math
from dataclasses import asdict
from frontend.api_client import QueryResult
def as_dict(value):
    return value if isinstance(value,dict) else {}
def valid_number(value):
    if isinstance(value,bool):
        return None
    if not isinstance(value,(int,float)):
        return None
    if not math.isfinite(value) or value<0:
        return None
    return value
def extract_metrics(result:QueryResult,elapsed_ms=None):
    diagnostics=as_dict(result.diagnostics)
    context=as_dict(
        diagnostics.get("context")
        or diagnostics.get("context_diagnostics")
    )
    generation=as_dict(
        diagnostics.get("generation")
        or diagnostics.get("generation_diagnostics")
    )
    usage=as_dict(
        generation.get("usage")
        or diagnostics.get("usage")
    )
    metadata=as_dict(result.metadata)
    return {
        "status":result.status,
        "cache_status":result.cache_status.upper(),
        "citation_count":len(result.citations),
        "request_latency_ms":valid_number(elapsed_ms),
        "pipeline_latency_ms":valid_number(
            diagnostics.get("total_latency_ms")
        ),
        "retrieval_latency_ms":valid_number(
            context.get("retrieval_latency_ms")
        ),
        "llm_latency_ms":valid_number(
            generation.get("llm_latency_ms")
        ),
        "prompt_tokens":valid_number(
            usage.get("prompt_tokens")
        ),
        "completion_tokens":valid_number(
            usage.get("completion_tokens")
        ),
        "total_tokens":valid_number(
            usage.get("total_tokens")
        ),
        "requested_top_k":context.get("requested_top_k"),
        "retrieved_documents":context.get(
            "retrieved_document_count"
        ),
        "selected_documents":context.get(
            "selected_document_count"
        ),
        "context_tokens":context.get("context_token_count"),
        "api_called":generation.get("api_called"),
        "current_request_api_called":(
            False
            if result.cache_status.upper()=="HIT"
            else generation.get("api_called")
        ),
        "generation_attempts":generation.get(
            "generation_attempts"
        ),
        "repair_attempts":generation.get("repair_attempts"),
        "model":generation.get("model"),
        "request_id":metadata.get("request_id")
    }
def format_latency(value):
    value=valid_number(value)
    if value is None:
        return "N/A"
    if value>=1000:
        return f"{value/1000:.2f} s"
    return f"{value:.2f} ms"
def format_count(value):
    value=valid_number(value)
    if value is None:
        return "N/A"
    return f"{value:,.0f}"
def summarize_conversation(messages):
    questions=sum(
        message.get("role")=="user"
        for message in messages
    )
    results=[
        message["result"]
        for message in messages
        if isinstance(message.get("result"),QueryResult)
    ]
    answered=sum(
        result.status=="answered"
        for result in results
    )
    abstained=sum(
        result.status=="insufficient_evidence"
        for result in results
    )
    errors=sum(
        "error" in message
        for message in messages
    )
    cache_hits=sum(
        result.cache_status.upper()=="HIT"
        for result in results
    )
    return {
        "questions":questions,
        "answered":answered,
        "abstained":abstained,
        "errors":errors,
        "cache_hits":cache_hits
    }
def export_conversation(messages):
    exported=[]
    for message in messages:
        entry={
            key:value
            for key,value in message.items()
            if key!="result"
        }
        result=message.get("result")
        if isinstance(result,QueryResult):
            entry["result"]=asdict(result)
        exported.append(entry)
    return json.dumps(
        exported,
        indent=2,
        ensure_ascii=False
    )