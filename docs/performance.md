# API Performance Benchmark

## Benchmark Configuration

- Python: 3.11
- API framework: FastAPI
- Vector database: Qdrant
- Corpus size: 744 chunks
- Uvicorn workers: 1
- RAG workers: 1
- Retrieval top-k: 20
- Concurrency levels: 1, 4, 8
- Requests per concurrent scenario: 100
- Environment: Localhost, CPU
- Rate limiting: Temporarily disabled for benchmarking

## Benchmark Results

| Scenario | Concurrency | RPS | Mean Latency | P95 Latency |
|---|---:|---:|---:|---:|
| Cold answer | 1 | 0.85 | 1179.89 ms | 1179.89 ms |
| Cached answer | 1 | 102.66 | 9.61 ms | 14.32 ms |
| Cached answer | 4 | 194.70 | 20.15 ms | 24.04 ms |
| Cached answer | 8 | 156.65 | 49.13 ms | 65.37 ms |
| Out-of-domain | 1 | 22.53 | 44.23 ms | 56.83 ms |
| Out-of-domain | 4 | 21.64 | 182.86 ms | 327.86 ms |
| Out-of-domain | 8 | 23.00 | 337.47 ms | 595.44 ms |

## Key Findings

- 601 measured requests completed successfully.
- Zero failed benchmark requests.
- 100% cache hit rate across 300 cached requests.
- 100% abstention across 300 out-of-domain requests.
- Peak cached throughput: 194.70 requests per second.
- Observed cache speedup: approximately 122.74x.
- Observed latency reduction: approximately 99.19%.

## Reproduce Benchmark

Run the backend with caching enabled.

Execute:

    python -m scripts.benchmark_api_load --concurrency 1 4 8 --requests 100 --top-k 20

## Limitations

- Benchmark executed on localhost.
- Repeated questions were used.
- Only one cold-cache request was measured.
- Rate limiting was disabled during controlled testing.
- External LLM latency may vary.
- Concurrent uncached answer generation was not benchmarked.
- These results do not establish production-scale capacity.