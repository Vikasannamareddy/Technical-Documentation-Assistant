import argparse
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass,asdict
from datetime import datetime,timezone
from pathlib import Path
from statistics import mean
from time import perf_counter
from urllib.request import (
    Request,
    build_opener,
    ProxyHandler,
    HTTPRedirectHandler
)
from urllib.error import HTTPError,URLError
ANSWERABLE_QUERY="How do you create a list comprehension in Python?"
OUT_OF_DOMAIN_QUERY="How do I cook chicken biryani?"
class NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        return None
@dataclass(frozen=True)
class RequestSample:
    latency_ms:float
    status_code:int
    answer_status:str|None
    cache_status:str|None
    success:bool
    error:str|None=None
def percentile(values:list[float],p:float)->float:
    if not 0<=p<=100:
        raise ValueError("Percentile must be between 0 and 100")
    if not values:
        return 0.0
    ordered=sorted(values)
    rank=(len(ordered)-1)*(p/100)
    lower=math.floor(rank)
    upper=math.ceil(rank)
    if lower==upper:
        return ordered[lower]
    fraction=rank-lower
    return ordered[lower]+(
        ordered[upper]-ordered[lower]
    )*fraction
def send_request(
    url:str,
    query:str,
    top_k:int,
    timeout:float,
    access_key:str|None,
    expected_status:str,
    expected_cache:str|None=None
)->RequestSample:
    payload=json.dumps({
        "query":query,
        "top_k":top_k
    }).encode("utf-8")
    headers={
        "Content-Type":"application/json",
        "Accept":"application/json"
    }
    if access_key:
        headers["Authorization"]=f"Bearer {access_key}"
    request=Request(
        url=url,
        data=payload,
        headers=headers,
        method="POST"
    )
    start=perf_counter()
    try:
        opener=build_opener(
            ProxyHandler({}),
            NoRedirectHandler()
        )
        with opener.open(
            request,
            timeout=timeout
        ) as response:
            body=json.loads(
                response.read().decode("utf-8")
            )
            status_code=response.status
            answer_status=body.get("status")
            cache_status=response.headers.get("X-Cache")
        latency_ms=(perf_counter()-start)*1000
        cache_valid=(
            expected_cache is None
            or cache_status==expected_cache
        )
        success=(
            status_code==200
            and answer_status==expected_status
            and cache_valid
        )
        return RequestSample(
            latency_ms=latency_ms,
            status_code=status_code,
            answer_status=answer_status,
            cache_status=cache_status,
            success=success,
            error=None if success else "Unexpected response"
        )
    except HTTPError as exc:
        return RequestSample(
            latency_ms=(perf_counter()-start)*1000,
            status_code=exc.code,
            answer_status=None,
            cache_status=None,
            success=False,
            error=f"HTTP_{exc.code}"
        )
    except (
        URLError,
        TimeoutError,
        OSError,
        ValueError,
        AttributeError
    ) as exc:
        return RequestSample(
            latency_ms=(perf_counter()-start)*1000,
            status_code=0,
            answer_status=None,
            cache_status=None,
            success=False,
            error=type(exc).__name__
        )
def calculate_metrics(
    samples:list[RequestSample],
    duration_seconds:float
)->dict:
    if duration_seconds<=0:
        raise ValueError("Duration must be positive")
    total=len(samples)
    successful=[
        sample for sample in samples
        if sample.success
    ]
    latencies=[
        sample.latency_ms
        for sample in successful
    ]
    cache_hits=sum(
        sample.cache_status=="HIT"
        for sample in successful
    )
    cache_misses=sum(
        sample.cache_status=="MISS"
        for sample in successful
    )
    cache_bypasses=sum(
        sample.cache_status=="BYPASS"
        for sample in successful
    )
    return {
        "total_requests":total,
        "successful_requests":len(successful),
        "failed_requests":total-len(successful),
        "success_rate":len(successful)/total if total else 0.0,
        "duration_seconds":duration_seconds,
        "throughput_rps":total/duration_seconds,
        "successful_throughput_rps":len(successful)/duration_seconds,
        "mean_latency_ms":mean(latencies) if latencies else 0.0,
        "p50_latency_ms":percentile(latencies,50),
        "p95_latency_ms":percentile(latencies,95),
        "p99_latency_ms":percentile(latencies,99),
        "min_latency_ms":min(latencies,default=0.0),
        "max_latency_ms":max(latencies,default=0.0),
        "cache_hits":cache_hits,
        "cache_misses":cache_misses,
        "cache_bypasses":cache_bypasses,
        "cache_hit_rate":cache_hits/len(successful)
        if successful else 0.0,
        "latency_sample_count":len(latencies)
    }
def run_scenario(
    name:str,
    url:str,
    query:str,
    top_k:int,
    concurrency:int,
    total_requests:int,
    timeout:float,
    access_key:str|None,
    expected_status:str,
    expected_cache:str|None=None
)->dict:
    def execute(_):
        return send_request(
            url=url,
            query=query,
            top_k=top_k,
            timeout=timeout,
            access_key=access_key,
            expected_status=expected_status,
            expected_cache=expected_cache
        )
    start=perf_counter()
    with ThreadPoolExecutor(
        max_workers=concurrency
    ) as executor:
        samples=list(
            executor.map(
                execute,
                range(total_requests)
            )
        )
    duration=perf_counter()-start
    metrics=calculate_metrics(
        samples=samples,
        duration_seconds=duration
    )
    errors={}
    for sample in samples:
        if not sample.success:
            key=sample.error or "Unknown error"
            errors[key]=errors.get(key,0)+1
    return {
        "scenario":name,
        "concurrency":concurrency,
        "top_k":top_k,
        "metrics":metrics,
        "errors":errors,
        "samples":[asdict(sample) for sample in samples]
    }
def print_result(result:dict)->None:
    metrics=result["metrics"]
    print("="*90)
    print(f"Scenario: {result['scenario']}")
    print(f"Concurrency: {result['concurrency']}")
    print(f"Requests: {metrics['total_requests']}")
    print(f"Successful: {metrics['successful_requests']}")
    print(f"Failed: {metrics['failed_requests']}")
    print(f"Success rate: {metrics['success_rate']:.2%}")
    print(f"Throughput: {metrics['throughput_rps']:.3f} requests/sec")
    print(f"Mean latency: {metrics['mean_latency_ms']:.3f} ms")
    print(f"P50 latency: {metrics['p50_latency_ms']:.3f} ms")
    print(f"P95 latency: {metrics['p95_latency_ms']:.3f} ms")
    print(f"P99 latency: {metrics['p99_latency_ms']:.3f} ms")
    print(f"Maximum latency: {metrics['max_latency_ms']:.3f} ms")
    print(f"Cache hits: {metrics['cache_hits']}")
    print(f"Cache misses: {metrics['cache_misses']}")
    print(f"Cache bypasses: {metrics['cache_bypasses']}")
    print(f"Cache hit rate: {metrics['cache_hit_rate']:.2%}")
    if result["errors"]:
        print(f"Errors: {result['errors']}")
def parse_arguments():
    parser=argparse.ArgumentParser(
        description="Benchmark local RAG API performance"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        nargs="+",
        default=[1,4,8]
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=20
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0
    )
    args=parser.parse_args()
    if not 1<=args.port<=65535:
        parser.error("Invalid port")
    if not 1<=args.requests<=500:
        parser.error("Requests must be between 1 and 500")
    if any(
        not 1<=value<=32
        for value in args.concurrency
    ):
        parser.error("Concurrency must be between 1 and 32")
    if not 1<=args.top_k<=50:
        parser.error("top-k must be between 1 and 50")
    if not math.isfinite(args.timeout) or args.timeout<=0:
        parser.error("Timeout must be positive and finite")
    return args
def main():
    args=parse_arguments()
    url=f"http://127.0.0.1:{args.port}/api/v1/query"
    access_key=os.getenv("RAG_API_ACCESS_KEY")
    results=[]
    print("="*90)
    print("RAG API PERFORMANCE BENCHMARK")
    print("="*90)
    print(f"Endpoint: {url}")
    print(f"Concurrency levels: {args.concurrency}")
    print(f"Requests per scenario: {args.requests}")
    print(f"Retrieval top-k: {args.top_k}")
    print("\nExecuting initial answer request...")
    initial=run_scenario(
        name="initial_answer",
        url=url,
        query=ANSWERABLE_QUERY,
        top_k=args.top_k,
        concurrency=1,
        total_requests=1,
        timeout=args.timeout,
        access_key=access_key,
        expected_status="answered"
    )
    results.append(initial)
    print_result(initial)
    if initial["metrics"]["failed_requests"]:
        raise RuntimeError("Initial answer request failed")
    if initial["metrics"]["cache_hits"]:
        print("Initial request was cached; not a cold sample.")
    elif initial["metrics"]["cache_misses"]:
        print("Cold cache MISS observed.")
    else:
        print("Initial cache status is not MISS or HIT.")
    print("\nVerifying cached response...")
    warmup=send_request(
        url=url,
        query=ANSWERABLE_QUERY,
        top_k=args.top_k,
        timeout=args.timeout,
        access_key=access_key,
        expected_status="answered",
        expected_cache="HIT"
    )
    if not warmup.success:
        raise RuntimeError(
            "Cache verification failed. Check cache settings, "
            f"HTTP status={warmup.status_code}, "
            f"cache status={warmup.cache_status}, "
            f"error={warmup.error}"
        )
    print("Cache HIT verified.")
    abort=False
    for concurrency in args.concurrency:
        result=run_scenario(
            name="cached_answer",
            url=url,
            query=ANSWERABLE_QUERY,
            top_k=args.top_k,
            concurrency=concurrency,
            total_requests=args.requests,
            timeout=args.timeout,
            access_key=access_key,
            expected_status="answered",
            expected_cache="HIT"
        )
        results.append(result)
        print_result(result)
        if result["metrics"]["failed_requests"]:
            abort=True
            break
        result=run_scenario(
            name="out_of_domain",
            url=url,
            query=OUT_OF_DOMAIN_QUERY,
            top_k=args.top_k,
            concurrency=concurrency,
            total_requests=args.requests,
            timeout=args.timeout,
            access_key=access_key,
            expected_status="insufficient_evidence"
        )
        results.append(result)
        print_result(result)
        if result["metrics"]["failed_requests"]:
            abort=True
            break
    timestamp=datetime.now(timezone.utc)
    report={
        "generated_at":timestamp.isoformat(),
        "endpoint":url,
        "concurrency_levels":args.concurrency,
        "requests_per_scenario":args.requests,
        "top_k":args.top_k,
        "completed":not abort,
        "results":results
    }
    output_dir=Path("data/processed/reports")
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )
    output_path=output_dir/(
        "api_load_benchmark_"
        +timestamp.strftime("%Y%m%d_%H%M%S_%f")
        +".json"
    )
    output_path.write_text(
        json.dumps(report,indent=2),
        encoding="utf-8"
    )
    print("\n"+"="*90)
    print("BENCHMARK SUMMARY")
    print("="*90)
    print(
        f"{'Scenario':<20}"
        f"{'Workers':>9}"
        f"{'RPS':>12}"
        f"{'Mean(ms)':>14}"
        f"{'P95(ms)':>14}"
        f"{'Success':>12}"
    )
    for result in results:
        metrics=result["metrics"]
        print(
            f"{result['scenario']:<20}"
            f"{result['concurrency']:>9}"
            f"{metrics['throughput_rps']:>12.2f}"
            f"{metrics['mean_latency_ms']:>14.3f}"
            f"{metrics['p95_latency_ms']:>14.3f}"
            f"{metrics['success_rate']:>12.2%}"
        )
    print(f"\nReport saved: {output_path}")
    if abort:
        raise SystemExit(
            "Benchmark stopped after a failed scenario"
        )
    print("Performance benchmark completed successfully.")
if __name__=="__main__":
    main()