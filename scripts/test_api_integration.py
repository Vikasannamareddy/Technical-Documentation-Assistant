import argparse
import json
import re
from datetime import datetime,timezone
from pathlib import Path
from statistics import mean
from time import perf_counter
import httpx
from app.api.schemas import QueryResponse
QUERY_ENDPOINT="/api/v1/query"
QUICK_CASES=[
    {
        "name":"Python exception handling",
        "query":"How do you handle exceptions in Python?",
        "expected_status":"answered"
    },
    {
        "name":"FastAPI HTTP errors",
        "query":"How do you return HTTP errors in FastAPI?",
        "expected_status":"answered"
    },
    {
        "name":"Out-of-domain query",
        "query":"How do I cook chicken biryani?",
        "expected_status":"insufficient_evidence"
    },
    {
        "name":"Empty retrieval context",
        "query":"How do Python functions work?",
        "source":"https://example.invalid/no-matching-document",
        "expected_status":"insufficient_evidence",
        "expected_api_called":False
    }
]
ADDITIONAL_CASES=[
    {
        "name":"Python object initialization",
        "query":"How does the __init__ method work in Python?",
        "expected_status":"answered"
    },
    {
        "name":"FastAPI dependency injection",
        "query":"How does dependency injection work using Depends in FastAPI?",
        "expected_status":"answered"
    },
    {
        "name":"FastAPI request body validation",
        "query":"How do you validate request bodies using Pydantic?",
        "expected_status":"answered"
    },
    {
        "name":"Source-filtered retrieval",
        "query":"How does a Python for loop work?",
        "source":"https://docs.python.org/3.11/tutorial/controlflow.html",
        "expected_status":"answered"
    },
    {
        "name":"Out-of-domain science query",
        "query":"What causes earthquakes?",
        "expected_status":"insufficient_evidence"
    }
]
INVALID_REQUESTS=[
    {},
    {"query":""},
    {"query":"   "},
    {"query":123},
    {"query":"a"*4001},
    {"query":"Python","top_k":0},
    {"query":"Python","top_k":51},
    {"query":"Python","top_k":"5"},
    {"query":"Python","top_k":True},
    {"query":"Python","temperature":0.8}
]
CITATION_PATTERN=re.compile(
    r"\[\s*(S\d+(?:\s*,\s*S\d+)*)\s*\]"
)
def require(condition,message):
    if not condition:
        raise AssertionError(message)
def print_section(title):
    print("="*100)
    print(title)
    print("="*100)
def verify_system_endpoints(client):
    print_section("SYSTEM ENDPOINT VALIDATION")
    expected={
        "/health":"healthy",
        "/ready":"ready"
    }
    for endpoint,expected_status in expected.items():
        response=client.get(endpoint)
        require(
            response.status_code==200,
            f"{endpoint} returned {response.status_code}"
        )
        require(
            response.json()["status"]==expected_status,
            f"{endpoint} returned unexpected status"
        )
        print(f"PASSED | {endpoint} | HTTP 200")
    for endpoint in ["/","/openapi.json"]:
        response=client.get(endpoint)
        require(
            response.status_code==200,
            f"{endpoint} returned {response.status_code}"
        )
        print(f"PASSED | {endpoint} | HTTP 200")
    schema=client.get("/openapi.json").json()
    require(
        QUERY_ENDPOINT in schema["paths"],
        "Query endpoint missing from OpenAPI"
    )
def extract_citation_ids(answer):
    cited_ids=set()
    for match in CITATION_PATTERN.finditer(answer):
        cited_ids.update(
            item.strip()
            for item in match.group(1).split(",")
        )
    return cited_ids
def validate_query_response(result,case):
    require(
        result.query==case["query"],
        "Response query does not match request"
    )
    require(
        bool(result.answer.strip()),
        "Response answer is empty"
    )
    require(
        result.status==case["expected_status"],
        (
            f"Expected {case['expected_status']}, "
            f"received {result.status}"
        )
    )
    context=result.diagnostics.context
    generation=result.diagnostics.generation
    require(
        context.selected_document_count
        <=context.retrieved_document_count,
        "Selected document count exceeds retrieved count"
    )
    if result.status=="answered":
        require(
            bool(result.citations),
            "Answered response contains no citations"
        )
        cited_ids=extract_citation_ids(
            result.answer
        )
        response_ids={
            citation.citation_id
            for citation in result.citations
        }
        require(
            cited_ids==response_ids,
            "Answer citation IDs do not match returned citations"
        )
        require(
            generation.api_called,
            "Answered response did not report an LLM call"
        )
    else:
        require(
            not result.citations,
            "Insufficient evidence response contains citations"
        )
    source=case.get("source")
    if source:
        require(
            all(
                citation.source==source
                for citation in result.citations
            ),
            "Citation source does not match source filter"
        )
    if "expected_api_called" in case:
        require(
            generation.api_called==case["expected_api_called"],
            "Unexpected LLM API call status"
        )
    if case.get("expected_api_called") is False:
        require(
            context.selected_document_count==0,
            "Expected empty context"
        )
        require(
            generation.generation_attempts==0,
            "Generation attempted with empty context"
        )
        require(
            generation.usage.total_tokens==0,
            "Expected zero token usage"
        )
def execute_query_case(client,case):
    payload={
        "query":case["query"],
        "top_k":10
    }
    if "source" in case:
        payload["source"]=case["source"]
    started=perf_counter()
    response=client.post(
        QUERY_ENDPOINT,
        json=payload
    )
    http_latency_ms=(
        perf_counter()-started
    )*1000
    require(
        response.status_code==200,
        f"Unexpected HTTP status {response.status_code}"
    )
    result=QueryResponse.model_validate(
        response.json()
    )
    validate_query_response(result,case)
    context=result.diagnostics.context
    generation=result.diagnostics.generation
    print(f"Test: {case['name']}")
    print(f"Query: {result.query}")
    print(f"Status: {result.status}")
    print(f"Answer: {result.answer}")
    print(f"Citations: {len(result.citations)}")
    for citation in result.citations:
        print(
            f"[{citation.citation_id}] "
            f"{citation.source}"
        )
    print(
        f"Retrieved documents: "
        f"{context.retrieved_document_count}"
    )
    print(
        f"Selected documents: "
        f"{context.selected_document_count}"
    )
    print(
        f"Context tokens: "
        f"{context.context_token_count}"
    )
    print(f"Groq called: {generation.api_called}")
    print(f"Generation attempts: {generation.generation_attempts}")
    print(f"Repair attempts: {generation.repair_attempts}")
    print(f"Repair succeeded: {generation.repair_succeeded}")
    print(f"Prompt tokens: {generation.usage.prompt_tokens}")
    print(f"Completion tokens: {generation.usage.completion_tokens}")
    print(f"Total tokens: {generation.usage.total_tokens}")
    print(
        f"Retrieval latency: "
        f"{context.retrieval_latency_ms:.3f} ms"
    )
    print(
        f"LLM latency: "
        f"{generation.llm_latency_ms:.3f} ms"
    )
    print(
        f"RAG latency: "
        f"{result.diagnostics.total_latency_ms:.3f} ms"
    )
    print(f"HTTP latency: {http_latency_ms:.3f} ms")
    print("Result: PASSED")
    return {
        "name":case["name"],
        "query":result.query,
        "status":result.status,
        "passed":True,
        "citation_count":len(result.citations),
        "api_called":generation.api_called,
        "generation_attempts":generation.generation_attempts,
        "repair_attempts":generation.repair_attempts,
        "repair_succeeded":generation.repair_succeeded,
        "total_tokens":generation.usage.total_tokens,
        "llm_latency_ms":generation.llm_latency_ms,
        "rag_latency_ms":result.diagnostics.total_latency_ms,
        "http_latency_ms":http_latency_ms
    }
def verify_invalid_requests(client):
    print_section("INVALID REQUEST VALIDATION")
    for index,payload in enumerate(
        INVALID_REQUESTS,
        start=1
    ):
        response=client.post(
            QUERY_ENDPOINT,
            json=payload
        )
        require(
            response.status_code==422,
            (
                f"Invalid request {index} returned "
                f"HTTP {response.status_code}"
            )
        )
        print(
            f"PASSED | Invalid request {index} | HTTP 422"
        )
    response=client.get(QUERY_ENDPOINT)
    require(
        response.status_code==405,
        "Unsupported HTTP method was not rejected"
    )
    print("PASSED | Unsupported HTTP method | HTTP 405")
def save_report(report):
    directory=Path(
        "data/processed/reports"
    )
    directory.mkdir(
        parents=True,
        exist_ok=True
    )
    timestamp=datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )
    path=directory/(
        f"api_integration_{timestamp}.json"
    )
    path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )
    return path
def main():
    parser=argparse.ArgumentParser(
        description="Test the running RAG REST API"
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000"
    )
    parser.add_argument(
        "--all",
        action="store_true"
    )
    args=parser.parse_args()
    cases=list(QUICK_CASES)
    if args.all:
        cases.extend(ADDITIONAL_CASES)
    print_section("RAG API INTEGRATION TEST")
    print(f"Base URL: {args.base_url}")
    print(f"Query cases: {len(cases)}")
    print(f"Invalid requests: {len(INVALID_REQUESTS)}")
    results=[]
    with httpx.Client(
        base_url=args.base_url,
        timeout=120.0
    ) as client:
        verify_system_endpoints(client)
        verify_invalid_requests(client)
        print_section("ACTUAL RAG QUERY VALIDATION")
        for case in cases:
            try:
                result=execute_query_case(
                    client,
                    case
                )
                results.append(result)
            except (
                AssertionError,
                ValueError,
                httpx.HTTPError
            ) as exc:
                print(
                    f"FAILED | {case['name']} | {exc}"
                )
                results.append({
                    "name":case["name"],
                    "query":case["query"],
                    "passed":False,
                    "error":str(exc)
                })
            print("-"*100)
    passed=[
        result for result in results
        if result["passed"]
    ]
    failed=[
        result for result in results
        if not result["passed"]
    ]
    known_tokens=[
        result["total_tokens"]
        for result in passed
        if result["total_tokens"] is not None
    ]
    api_results=[
        result for result in passed
        if result["api_called"]
    ]
    summary={
        "total_queries":len(results),
        "passed_queries":len(passed),
        "failed_queries":len(failed),
        "passed_queries_with_api_calls":len(api_results),
        "known_tokens_for_passed_queries":sum(known_tokens),
        "mean_http_latency_ms":(
            mean(
                result["http_latency_ms"]
                for result in passed
            )
            if passed else None
        ),
        "mean_llm_latency_ms":(
            mean(
                result["llm_latency_ms"]
                for result in api_results
            )
            if api_results else None
        )
    }
    report={
        "generated_at":datetime.now(
            timezone.utc
        ).isoformat(),
        "base_url":args.base_url,
        "summary":summary,
        "results":results
    }
    path=save_report(report)
    print_section("INTEGRATION TEST SUMMARY")
    print(json.dumps(summary,indent=2))
    print(f"Report saved: {path}")
    if failed:
        raise SystemExit(1)
    print("All API integration validations passed")
if __name__=="__main__":
    main()