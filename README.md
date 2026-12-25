
# Technical Documentation Assistant

[![Continuous Integration](https://github.com/Vikasannamareddy/Technical-Documentation-Assistant/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Vikasannamareddy/Technical-Documentation-Assistant/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector_Database-DC244C)
![Groq](https://img.shields.io/badge/Groq-LLM_Inference-F55036)
![Tests](https://img.shields.io/badge/Tests-2258_passing-brightgreen)
![Coverage](https://img.shields.io/badge/Statement_Coverage-94%25-brightgreen)

A production-oriented Retrieval-Augmented Generation (RAG) application that answers questions about **Python and FastAPI** using official technical documentation, with source citations and explicit abstention when evidence is insufficient.

The project implements an end-to-end AI engineering workflow: ingestion, embeddings, hybrid retrieval, ranking, context construction, LLM generation, evaluation, API serving, caching, observability, security, and automated testing.

The application runs natively on a CPU with embedded Qdrant storage, without requiring Docker or a separate database server in local mode.

[Features](#features) · [Architecture](#architecture) · [Quick Start](#quick-start) · [API Reference](#api-reference) · [Benchmarks](#benchmark-results) · [Testing](#testing-and-continuous-integration)

---

## Project Highlights

| Metric | Observed Result |
|---|---:|
| Official documentation sources | 30 |
| Indexed documentation chunks | 744 |
| Indexed content tokens | 150,762 |
| Embedding dimensions | 384 |
| Collection validation errors | 0 |
| Passing automated tests | 2,258 |
| Statement coverage | 94% |
| Answer-status accuracy at top-k 20 | 100% (12/12 queries) |
| Out-of-domain abstention in answer evaluation | 100% (4/4 queries) |
| Peak cached throughput | 194.70 requests/sec |
| Cold-cache response latency | 1,179.89 ms |
| Mean cached response latency | 9.61 ms |
| Observed cache speedup | 122.74x |
| Observed latency reduction | 99.19% |
| Successful measured load-test requests | 601/601 |
| GitHub Actions CI | Successful on Linux |
| Native deployment | Verified on Windows |

These results were obtained from local benchmarks and limited evaluation datasets. They do not represent production service-level guarantees.

---

## Features

### Document Ingestion

- Automated ingestion of official Python and FastAPI documentation.
- HTML extraction and content cleaning.
- Token-aware document chunking with configurable overlap.
- Metadata extraction and source attribution.
- Local embedding generation.
- Persistent vector storage using Qdrant.
- Collection integrity validation.
- Ingestion reports and source-level statistics.

### Advanced Retrieval

- Dense semantic retrieval using vector similarity.
- Custom BM25 lexical retrieval.
- Technical tokenizer supporting snake_case, camelCase, acronyms and programming identifiers.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Optional cross-encoder reranking.
- Configurable retrieval candidate depth.
- Semantic relevance gating for out-of-domain queries.

### Context and Answer Generation

- Exact and near-duplicate document filtering.
- Token-aware context construction.
- Context window and output token budgeting.
- Structured prompt construction.
- Groq-powered LLM answer generation.
- Source citation generation.
- Citation validation and bounded citation repair.
- Insufficient-evidence responses.
- Prompt-injection defenses.

### Application and Performance

- FastAPI REST API.
- Interactive Swagger and ReDoc documentation.
- Streamlit frontend.
- TTL-based response caching.
- Cache hit and miss diagnostics.
- Structured JSON logging.
- Request ID propagation.
- Processing latency tracking.
- Prometheus monitoring metrics.
- Health and readiness endpoints.

### Security and Reliability

- Optional bearer API key authentication.
- Sliding-window rate limiting.
- Strict request validation.
- Structured API error handling.
- Model and resource lifecycle management.
- Test environment isolation.
- Automated regression testing.
- GitHub Actions continuous integration.

### Native Deployment

- One-command Windows application startup.
- Automatic backend and frontend initialization.
- Backend readiness verification.
- Dependency consistency checks.
- Port availability validation.
- Duplicate startup prevention.
- Embedded Qdrant support without Docker.

---

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Offline Documentation Ingestion"]
        A[Python and FastAPI Documentation]
        A --> B[Web Loader and HTML Cleaning]
        B --> C[Token-Aware Chunking]
        C --> D[Metadata Extraction]
        D --> E[Local Embedding Model]
        E --> F[(Qdrant Vector Store)]
        F --> G[BM25 Index Construction]
    end
    subgraph Query["Online RAG Pipeline"]
        H[Streamlit UI or API Client]
        H --> I[FastAPI]
        I --> J[Authentication and Rate Limiting]
        J --> K[Request Validation]
        K --> L{TTL Cache Hit?}
        L -->|Yes| M[Cached API Response]
        L -->|No| N{Semantic Relevance Gate}
        N -->|Insufficient| O[Insufficient Evidence]
        N -->|Relevant| P[Semantic Retrieval]
        N -->|Relevant| Q[BM25 Retrieval]
        F --> P
        G --> Q
        P --> R[Reciprocal Rank Fusion]
        Q --> R
        R --> S[Optional Cross-Encoder Reranking]
        S --> T[Document Filtering]
        T --> U[Token-Aware Context Builder]
        U --> V[Prompt Construction]
        V --> W[Groq LLM]
        W --> X[Citation Validation and Repair]
        X --> Y[Cache Eligible Answer]
        Y --> Z[API Response]
        O --> Z
    end
    I -.-> AA[Structured Logging]
    I -.-> AB[Prometheus Metrics]
```

The offline pipeline prepares the searchable documentation corpus. The online pipeline retrieves evidence and generates grounded responses without repeating ingestion.

Hybrid retrieval and the calibrated semantic relevance gate are used in the evaluated serving configuration. Cross-encoder reranking is implemented as an optional alternative rather than enabled unconditionally.

### Retrieval and Generation Flow

1. Validate the incoming request.
2. Check the response cache.
3. Evaluate query relevance using the semantic relevance gate.
4. Retrieve semantic and BM25 candidates.
5. Combine candidate rankings using Reciprocal Rank Fusion.
6. Optionally apply cross-encoder reranking.
7. Remove duplicate and unsuitable documents.
8. Construct context within the configured token budget.
9. Build a citation-aware prompt.
10. Generate an answer using Groq.
11. Validate and repair citations where necessary.
12. Cache eligible responses.
13. Return the answer, citations and diagnostics.

Reciprocal Rank Fusion combines ranked result lists without directly comparing BM25 and vector-similarity scores, which use different scoring scales.

---

## Technology Stack

| Layer | Technology |
|---|---|
| Programming language | Python 3.11 |
| API framework | FastAPI |
| ASGI server | Uvicorn |
| Frontend | Streamlit |
| Configuration | Pydantic Settings |
| Embedding framework | Sentence Transformers |
| Embedding model | all-MiniLM-L6-v2 |
| Embedding dimensions | 384 |
| Vector database | Qdrant |
| Sparse retrieval | Custom BM25 |
| Hybrid rank fusion | Reciprocal Rank Fusion |
| Cross-encoder reranking | ms-marco-MiniLM-L6-v2 |
| LLM provider | Groq |
| Evaluated generation model | openai/gpt-oss-20b |
| Token counting | tiktoken |
| Monitoring | Prometheus |
| Testing | Pytest |
| Coverage | pytest-cov |
| Continuous integration | GitHub Actions |
| Native startup automation | PowerShell |

---

## Repository Structure

```text
Technical-Documentation-Assistant/
├── .github/
│   └── workflows/
│       └── ci.yml
├── app/
│   ├── api/
│   │   ├── middleware/
│   │   ├── routes/
│   │   ├── application.py
│   │   ├── config.py
│   │   ├── error_handlers.py
│   │   ├── lifecycle.py
│   │   ├── metrics.py
│   │   ├── query_cache.py
│   │   ├── schemas.py
│   │   └── security.py
│   ├── context/
│   │   ├── context_builder.py
│   │   ├── context_models.py
│   │   ├── context_pipeline.py
│   │   ├── document_filter.py
│   │   ├── prompt_builder.py
│   │   └── token_counter.py
│   ├── core/
│   │   ├── config.py
│   │   ├── logging.py
│   │   └── observability.py
│   ├── embeddings/
│   ├── evaluation/
│   ├── generation/
│   ├── ingestion/
│   ├── retrieval/
│   ├── services/
│   ├── vector_store/
│   └── main.py
├── frontend/
│   ├── api_client.py
│   ├── app.py
│   └── presentation.py
├── scripts/
│   ├── run_ingestion.py
│   ├── validate_collection.py
│   ├── run_answer_evaluation.py
│   ├── run_comparative_benchmark.py
│   ├── run_reranking_benchmark.py
│   ├── benchmark_api_load.py
│   ├── calibrate_relevance_gate.py
│   ├── start_local.ps1
│   └── ...
├── tests/
├── data/
│   ├── evaluation/
│   ├── processed/
│   │   └── reports/
│   └── qdrant/
├── docs/
│   ├── deployment.md
│   └── performance.md
├── .env.example
├── .gitignore
├── requirements.txt
├── requirements-frontend.txt
├── requirements-dev.txt
└── README.md
```

Generated reports, local database storage, virtual environments and private environment files may not be included in a fresh repository clone.

---

## Quick Start

### Prerequisites

- Python 3.11.
- Git.
- A valid Groq API key for live answer generation.
- Internet access for documentation ingestion and initial model/tokenizer downloads.
- Available local ports 8000 and 8501.
- Sufficient memory and storage for dependencies and local model inference.

Docker is not required when using embedded Qdrant local mode.

### 1. Clone the Repository

```powershell
git clone https://github.com/Vikasannamareddy/Technical-Documentation-Assistant.git
cd Technical-Documentation-Assistant
```

### 2. Create a Virtual Environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-frontend.txt -r requirements-dev.txt
python -m pip check
```

The requirements files separate backend, frontend and development dependencies.

### 4. Configure Environment Variables

Create a local `.env` file if one does not already exist:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Configure the following example settings for a fresh local database:

```dotenv
GROQ_API_KEY=your_groq_api_key_here
GROQ_CHAT_MODEL=openai/gpt-oss-20b
QDRANT_MODE=local
QDRANT_PATH=data/qdrant
QDRANT_COLLECTION_NAME=technical_documentation_v2
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DEVICE=cpu
RELEVANCE_GATE_ENABLED=false
```

For the previously evaluated corpus, the relevance gate was configured using:

```dotenv
RELEVANCE_GATE_ENABLED=true
RELEVANCE_GATE_MIN_SCORE=0.5479230900720222
```

This threshold is specific to the evaluated embedding model and document collection. Recalibrate the relevance gate when changing either of them.

For the complete list of supported configuration options, refer to:

- `app/core/config.py`
- `app/api/config.py`
- `.env.example`

Never commit actual Groq, Qdrant or application access keys.

---

## Documentation Corpus Initialization

### Ingest Documentation

For a fresh, empty local database, execute:

```powershell
python -m scripts.run_ingestion --framework all --collection technical_documentation_v2
```

Available arguments:

| Argument | Description |
|---|---|
| `--framework all` | Ingest Python and FastAPI documentation |
| `--framework python` | Ingest Python documentation only |
| `--framework fastapi` | Ingest FastAPI documentation only |
| `--limit` | Limit the number of selected sources |
| `--collection` | Specify the target Qdrant collection |

View all supported arguments:

```powershell
python -m scripts.run_ingestion --help
```

If the validated collection already exists, skip ingestion.

Re-ingesting a benchmark collection may change its contents and fingerprint because source documentation can change over time.

### Validate the Collection

```powershell
python -m scripts.validate_collection --collection technical_documentation_v2
```

The validation process checks:

- Collection point count.
- Documentation source coverage.
- Required metadata.
- Embedding dimensions.
- Vector normalization.
- Invalid or non-finite vector values.
- Chunk identifiers and indexes.
- Token limits.
- Empty document content.
- Repeated document content.

### Calibrate the Relevance Gate

For a newly created corpus, evaluate and calibrate the relevance gate before enabling it:

```powershell
python -m scripts.calibrate_relevance_gate
```

Review the calibration and held-out validation results before deploying a threshold.

### Qdrant Operating Modes

| Configuration | Local Mode | Server Mode |
|---|---|---|
| `QDRANT_MODE` | local | server |
| Storage | Embedded local storage | Separate Qdrant instance |
| Connection | `QDRANT_PATH` | `QDRANT_URL` |
| API key | Not required | Configure when required |
| Concurrent independent clients | Restricted for the same storage directory | Supported through the server |
| Docker requirement | No | Depends on server provisioning |

The verified deployment uses embedded local Qdrant storage.

**Important:** Stop the FastAPI backend before running separate ingestion, validation or collection inspection processes in local mode. Embedded Qdrant holds an exclusive storage lock.

---

## Native Application Deployment

### Automated Startup

From the repository root, run:

```powershell
$env:API_DEFAULT_TOP_K="20"
.\scripts\start_local.ps1
```

The startup script automatically:

1. Verifies the virtual environment.
2. Validates application entry-point files.
3. Checks backend and frontend port availability.
4. Checks dependency consistency.
5. Starts FastAPI with one worker.
6. Waits for backend readiness.
7. Starts the Streamlit frontend.
8. Verifies frontend availability.
9. Opens the application in the browser.

If startup requires more time:

```powershell
.\scripts\start_local.ps1 -StartupTimeoutSeconds 240
```

### Application URLs

| Service | URL |
|---|---|
| Streamlit frontend | http://127.0.0.1:8501 |
| FastAPI backend | http://127.0.0.1:8000 |
| Swagger UI | http://127.0.0.1:8000/docs |
| ReDoc | http://127.0.0.1:8000/redoc |
| Health check | http://127.0.0.1:8000/health |
| Readiness check | http://127.0.0.1:8000/ready |
| Prometheus metrics | http://127.0.0.1:8000/metrics |

### Manual Startup

Alternatively, start the backend and frontend separately.

Backend:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Frontend:

```powershell
python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

Wait for backend readiness before starting the frontend.

### Stop the Application

Press `Ctrl+C` in the Streamlit server window, followed by `Ctrl+C` in the FastAPI server window.

Graceful backend shutdown releases the Qdrant resources.

The verified deployment uses one Uvicorn process and one managed RAG worker to limit model duplication and memory consumption.

For complete operational instructions, refer to the [Native Deployment Guide](docs/deployment.md).

---

## API Reference

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Liveness check |
| GET | `/ready` | RAG service readiness |
| POST | `/api/v1/query` | Generate a documentation-based answer |
| GET | `/metrics` | Prometheus metrics |
| GET | `/docs` | Swagger documentation |
| GET | `/redoc` | ReDoc documentation |
| GET | `/openapi.json` | OpenAPI schema |

### Example Query Request

```json
{
  "query": "How does FastAPI validate integer path parameters?",
  "top_k": 20
}
```

The request also supports an optional source filter. Omitting `top_k` uses the configured backend default.

### PowerShell API Example

For the local development configuration with API authentication disabled:

```powershell
$body=@{
    query="How does FastAPI validate integer path parameters?"
    top_k=20
} | ConvertTo-Json
$response=Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/api/v1/query" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
$response | ConvertTo-Json -Depth 10
```

### Response Information

The API provides:

- Generated answer.
- Answer status.
- Source citations.
- Retrieval and generation diagnostics.
- Token usage information when available.
- Response metadata.
- Request identification.
- Cache status through response headers.

Consult the Swagger UI for the exact response schema.

### Supported Answer Statuses

| Status | Description |
|---|---|
| `answered` | A grounded answer was generated |
| `insufficient_evidence` | Available documentation could not support an answer |

### HTTP Error Handling

| HTTP Status | Description |
|---|---|
| 401 | Missing or invalid API credentials |
| 422 | Invalid request or operational limit violation |
| 429 | Rate limit exceeded |
| 500 | Unexpected internal error |
| 502 | Answer generation failure |
| 503 | RAG service unavailable |

---

## Example Questions

| Question | Expected Behavior |
|---|---|
| How do you create a list comprehension in Python? | Answer with Python documentation citations |
| What is the purpose of the __init__ method? | Object initialization explanation |
| How does the finally clause work in Python? | Exception handling explanation |
| How does FastAPI validate integer path parameters? | Answer with FastAPI examples |
| How do you return an HTTP 404 error in FastAPI? | HTTPException explanation |
| How does dependency injection work in FastAPI? | Documentation-based explanation |
| How do I cook chicken biryani? | Insufficient evidence |
| How do you create a React component using JSX? | Insufficient evidence |

Generated answers may vary depending on retrieved evidence, configuration and LLM behavior.

---

## Retrieval and Context Configuration

The evaluated retrieval candidate depth is 20.

| Configuration | Evaluated Value |
|---|---:|
| Embedding dimensions | 384 |
| Retrieval candidate depth | 20 |
| Maximum context documents | 5 |
| Maximum context tokens | 2,000 |
| Maximum reserved output tokens | 1,024 |
| Token safety margin | 256 |
| LLM context window | 8,192 |

Retrieval depth and context selection are different operations. Retrieving more candidates does not mean that all candidate chunks are passed to the LLM.

The context construction pipeline filters unsuitable or redundant documents and applies the configured token budget.

---

## Response Caching

The application implements an in-memory TTL-based response cache.

### Cache Statuses

| Cache Status | Description |
|---|---|
| HIT | An eligible matching cached response was found |
| MISS | A new response must be generated or evaluated |
| BYPASS | Caching is disabled for the request path |

Cache keys account for the query and effective retrieval settings, including optional source filtering.

Changing retrieval depth may result in a different cache key and a new answer.

On a cache HIT, no additional LLM generation call is required for the current request. Historical generation diagnostics may still describe the original cached response.

The in-memory cache is cleared when the application restarts.

---

## Security

### API Authentication

The application supports optional bearer-key authentication.

Example PowerShell configuration:

```powershell
$env:RAG_API_ACCESS_KEY=(python -c "import secrets; print(secrets.token_urlsafe(32))")
$env:RAG_API_AUTH_REQUIRED="true"
```

Clients must provide the authorization header:

```text
Authorization: Bearer <access_key>
```

The frontend and backend must use the same configured access key.

Do not print, log or commit actual credentials.

### Rate Limiting

The application implements sliding-window rate limiting.

Example configuration:

```powershell
$env:RAG_API_RATE_LIMIT="10"
$env:RAG_API_RATE_WINDOW_SECONDS="60"
```

Restart the application when changing security settings.

### Prompt Security

The implemented safeguards include:

- Separating system instructions from untrusted question and document data.
- Restricting answer generation to supplied documentation.
- Preventing fabricated source references.
- Explicit insufficient-evidence instructions.
- Citation validation and bounded repair.
- Request size validation.
- Token budget enforcement.
- Safe API error responses.

These are defense-in-depth measures. They do not guarantee complete protection against prompt injection or hallucinations.

For future public deployment, use HTTPS, secure secret management, appropriate authentication, protected monitoring endpoints, network restrictions and abuse prevention.

---

## Observability

The application includes the following operational monitoring capabilities:

| Component | Purpose |
|---|---|
| Structured logging | Application and request diagnostics |
| Request IDs | End-to-end request identification |
| Processing time headers | API request latency |
| Prometheus metrics | Request and application monitoring |
| Health endpoint | Application liveness |
| Readiness endpoint | RAG service availability |
| Cache diagnostics | Cache availability and effectiveness |
| LLM diagnostics | Generation latency and token consumption |

Monitoring endpoint:

```text
http://127.0.0.1:8000/metrics
```

Monitoring endpoints should be restricted appropriately before exposing the application publicly.

---

## Knowledge Base Statistics

The existing documentation collection was validated on 25 December 2026.

### Documentation Distribution

| Framework | Sources | Chunks | Distribution |
|---|---:|---:|---:|
| Python | 15 | 518 | 69.62% |
| FastAPI | 15 | 226 | 30.38% |
| **Total** | **30** | **744** | **100%** |

### Collection Validation

| Metric | Result |
|---|---:|
| Collection | technical_documentation_v2 |
| Required embedding dimensions | 384 |
| Database point count | 744 |
| Scanned points | 744 |
| Unique documentation sources | 30 |
| Missing sources | 0 |
| Repeated chunk content | 4 |
| Validation errors | 0 |
| Validation latency | 0.531 sec |
| Validation status | PASSED |

The four repeated chunks were reported as warnings rather than validation failures. The existing collection was retained to preserve evaluation reproducibility.

### Token Statistics

| Metric | Value |
|---|---:|
| Minimum chunk tokens | 11 |
| Maximum chunk tokens | 240 |
| Average chunk tokens | 202.64 |
| Total content tokens | 150,762 |

---

## Benchmark Results

### Answer Quality Evaluation

The answer evaluation dataset contains:

- Eight in-scope Python and FastAPI questions.
- Four out-of-domain questions.

| Metric | Top-k 5 | Top-k 20 |
|---|---:|---:|
| Answer-status accuracy | 91.67% | 100% |
| Correct answer/abstention statuses | 11/12 | 12/12 |
| In-scope answer rate | 87.50% | 100% |
| Out-of-scope abstention rate | 100% | 100% |
| Out-of-scope LLM avoidance rate | 100% | 100% |
| Mean latency | 6,805.54 ms | 5,220.08 ms |
| Reported total tokens | 18,986 | 16,702 |

Increasing retrieval depth from 5 to 20 recovered relevant evidence for a FastAPI path-parameter validation question that initially received an insufficient-evidence response.

The evaluated default retrieval depth was therefore set to 20.

These results are based on a small evaluation dataset. Answer-status accuracy measures whether the application answered or abstained as expected; it does not establish 100% factual correctness. The top-k 20 evaluation had not received human content review at the time of reporting.

### Relevance Gate Evaluation

The semantic relevance gate was calibrated using 15 questions and evaluated on a separate held-out set of 12 questions.

| Metric | Result |
|---|---:|
| Calibration questions | 15 |
| Held-out validation questions | 12 |
| Held-out in-scope questions | 6 |
| Held-out out-of-domain questions | 6 |
| Selected trial threshold | 0.547923 |
| Held-out status accuracy | 100% |
| Held-out false positives | 0 |
| Held-out false negatives | 0 |

These are limited calibration and validation experiments rather than evidence of generalization to all unseen domains.

### Retrieval Evaluation

The evaluation framework supports:

- Hit Rate.
- Precision@K.
- Recall@K.
- Mean Reciprocal Rank (MRR).
- Normalized Discounted Cumulative Gain (nDCG).
- Mean Average Precision (MAP).
- Judgment coverage.
- Retrieval latency.

The project supports comparative evaluation of:

1. Semantic retrieval.
2. BM25 retrieval.
3. Hybrid retrieval.
4. Hybrid retrieval with cross-encoder reranking.

Retrieval results based on incomplete relevance annotations are treated as preliminary. Reranking is not enabled unconditionally because its quality improvement and latency overhead must be evaluated.

---

## Performance Benchmark

### Benchmark Configuration

| Configuration | Value |
|---|---|
| Environment | Localhost |
| Inference device | CPU |
| Uvicorn workers | 1 |
| Managed RAG workers | 1 |
| Retrieval top-k | 20 |
| Concurrency levels | 1, 4, 8 |
| Requests per concurrent scenario | 100 |
| Rate limiting | Temporarily disabled for benchmarking |

### Benchmark Results

| Scenario | Concurrency | RPS | Mean Latency | P95 Latency |
|---|---:|---:|---:|---:|
| Cold answer | 1 | 0.85 | 1,179.89 ms | 1,179.89 ms |
| Cached answer | 1 | 102.66 | 9.61 ms | 14.32 ms |
| Cached answer | 4 | 194.70 | 20.15 ms | 24.04 ms |
| Cached answer | 8 | 156.65 | 49.13 ms | 65.37 ms |
| Out-of-domain | 1 | 22.53 | 44.23 ms | 56.83 ms |
| Out-of-domain | 4 | 21.65 | 182.86 ms | 327.86 ms |
| Out-of-domain | 8 | 23.00 | 337.47 ms | 595.44 ms |

### Cache Performance

```mermaid
flowchart LR
    A["Cold Cache: 1179.89 ms"]
    A --> B["Warm Cache: 9.61 ms"]
    B --> C["Observed Reduction: 99.19%"]
```

### Key Findings

- 601 measured requests completed successfully.
- Zero observed benchmark failures.
- All 300 cached-scenario requests were cache hits.
- All 300 out-of-domain requests returned insufficient evidence.
- Peak measured cached throughput reached 194.70 RPS.
- Observed cache speedup was approximately 122.74x.
- Observed latency reduction was approximately 99.19%.
- Cached P95 latency remained below 100 ms at concurrency levels 1, 4 and 8.

The cold-cache comparison uses one initial request compared with the mean of 100 repeated cached requests.

These measurements do not establish production-scale capacity, sustained mixed-workload throughput or concurrent uncached LLM-generation throughput. The out-of-domain load benchmark checked answer status rather than independently counting provider requests.

See [Performance Documentation](docs/performance.md) for additional details.

### Reproduce the Benchmark

Start the backend with caching enabled and temporarily disable rate limiting only for controlled localhost testing.

```powershell
python -m scripts.benchmark_api_load --concurrency 1 4 8 --requests 100 --top-k 20
```

Generated JSON reports are saved under:

```text
data/processed/reports/
```

Restore normal rate limiting after testing.

---

## Native Deployment Verification

The existing Windows deployment was verified successfully.

| Verification | Result |
|---|---|
| PowerShell startup script syntax | Passed |
| Virtual environment detection | Passed |
| Dependency consistency | Passed |
| Port availability checks | Passed |
| Automated FastAPI startup | Passed |
| Backend readiness check | Passed |
| Automated Streamlit startup | Passed |
| Frontend HTTP availability | Passed |
| Duplicate startup prevention | Passed |
| Qdrant collection validation | Passed |

### End-to-End API Smoke Test

```text
First status: answered
First cache: MISS

Second status: answered
Second cache: HIT

Out-of-domain status: insufficient_evidence
```

The existing collection was validated without re-ingestion.

The application runs natively without Docker. A completely fresh-machine installation and re-ingestion have not been independently tested, and public cloud hosting remains outside the current deployment scope.

---

## Testing and Continuous Integration

### Automated Regression Tests

Run the complete suite:

```powershell
python -m pytest tests/ -q
```

Verified local regression result:

```text
2258 passed
```

### Dependency Validation

```powershell
python -m pip check
```

### Python Syntax Validation

```powershell
python -m compileall -q app frontend scripts tests
```

### Generate Coverage Reports

```powershell
New-Item -ItemType Directory -Force -Path artifacts

python -m pytest tests/ -q --cov=app --cov=frontend --cov-report=term-missing --cov-report=xml:artifacts/coverage.xml --cov-report=html:artifacts/coverage_html --junitxml=artifacts/test-results.xml
```

Open the HTML coverage report:

```powershell
Start-Process artifacts/coverage_html/index.html
```

### Verified Coverage Summary

| Metric | Result |
|---|---:|
| Total executable statements | 4,711 |
| Covered statements | 4,421 |
| Uncovered statements | 290 |
| Overall statement coverage | 94% |
| Passing tests | 2,258 |

Statement coverage does not guarantee complete behavioral correctness. Streamlit UI execution, application startup and some logging paths remain coverage improvement areas.

The static test-count and coverage badges reflect the verified regression snapshot.

### GitHub Actions

The GitHub Actions workflow is available at:

```text
.github/workflows/ci.yml
```

The workflow performs:

1. Repository checkout.
2. Python 3.11 environment setup.
3. Dependency caching.
4. Dependency installation.
5. Dependency consistency checks.
6. Python syntax validation.
7. Automated regression testing.
8. Coverage report generation.
9. Test report artifact upload.

The workflow runs on pushes and pull requests targeting the `main` branch and also supports manual execution.

CI uses a dummy Groq API key for isolated testing instead of real production credentials.

The regression workflow has passed successfully on a GitHub-hosted Linux runner.

[View GitHub Actions](https://github.com/Vikasannamareddy/Technical-Documentation-Assistant/actions)

---

## Integration and Evaluation Commands

Execute separate RAG integration checks with the required model and database configuration:

```powershell
python -m scripts.test_hybrid_retrieval
```

Run relevance gate calibration:

```powershell
python -m scripts.calibrate_relevance_gate
```

Run answer quality evaluation:

```powershell
python -m scripts.run_answer_evaluation --top-k 20
```

Run comparative retrieval benchmarking:

```powershell
python -m scripts.run_comparative_benchmark --k 1 3 5 10 --allow-partial
```

Run reranking benchmarking:

```powershell
python -m scripts.run_reranking_benchmark --k 1 3 5 10 --allow-partial
```

The `--allow-partial` option permits preliminary evaluation with incomplete annotations. Complete and validate all required relevance judgments before making final retrieval-quality claims.

Live generation and evaluation may consume Groq API quota. Stop FastAPI before running scripts that independently open the same embedded Qdrant database.

---

## Troubleshooting

| Issue | Solution |
|---|---|
| Backend does not start | Verify configuration, model availability and database contents |
| Backend port 8000 already in use | Stop the existing Uvicorn process |
| Frontend port 8501 already in use | Stop the existing Streamlit process |
| Qdrant storage already accessed | Stop all existing clients using the same storage directory |
| Missing Qdrant collection | Initialize the intended fresh database using the ingestion script |
| Missing Groq API key | Configure a valid key in the local environment |
| Relevance gate requires calibration | Calibrate the threshold or disable the gate temporarily |
| API returns 401 | Verify the configured bearer access key |
| API returns 429 | Wait for the rate-limit window or review configuration |
| Repeated query returns MISS | Check cache TTL, query parameters, eligibility and application restart |
| CI reports missing dependencies | Update the appropriate requirements file |
| Irrelevant evidence retrieved | Inspect ranking, context selection and relevance threshold |

Do not delete Qdrant storage or lock files to work around an active database client.

---

## Documentation Sources

The knowledge base is constructed from official documentation sources:

- [Python 3.11 Documentation](https://docs.python.org/3.11/)
- [Python Tutorial](https://docs.python.org/3.11/tutorial/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [FastAPI Tutorial](https://fastapi.tiangolo.com/tutorial/)

Source metadata is preserved throughout ingestion, retrieval and answer generation.

Respect source licensing and attribution requirements when redistributing documentation or derived corpora.

---

## Project Documentation

| Document | Description |
|---|---|
| [Deployment Guide](docs/deployment.md) | Installation, configuration, native startup, shutdown and operational procedures |
| [Performance Guide](docs/performance.md) | Concurrent API load testing and benchmark analysis |
| [Swagger UI](http://127.0.0.1:8000/docs) | Interactive API documentation when the backend is running |

---

## Project Roadmap

- [x] Project architecture and environment setup
- [x] Python and FastAPI documentation ingestion
- [x] Content cleaning and token-aware chunking
- [x] Local embedding generation
- [x] Qdrant vector storage
- [x] Semantic retrieval
- [x] Technical tokenizer
- [x] Custom BM25 retrieval
- [x] Reciprocal Rank Fusion
- [x] Hybrid retrieval
- [x] Optional cross-encoder reranking
- [x] Context filtering and token budgeting
- [x] Structured prompt construction
- [x] Groq LLM integration
- [x] Citation validation and repair
- [x] FastAPI REST API
- [x] Semantic relevance gating
- [x] Response caching
- [x] Structured logging
- [x] Prometheus metrics
- [x] Answer evaluation
- [x] Streamlit frontend
- [x] API authentication and rate limiting
- [x] Prompt security hardening
- [x] Concurrent API performance benchmarking
- [x] GitHub Actions continuous integration
- [x] Native Windows startup automation
- [x] Existing corpus integrity validation
- [x] End-to-end native deployment verification
- [x] Deployment documentation

### Future Enhancements

- Independently verify deployment on a fresh machine.
- Expand human-reviewed evaluation datasets.
- Complete retrieval relevance annotations.
- Evaluate additional embedding models.
- Add sustained mixed-workload and uncached-generation benchmarks.
- Expand automated Streamlit UI testing.
- Redis-based distributed caching if scaling requires it.
- Docker and Docker Compose packaging.
- Distributed rate limiting.
- HTTPS-enabled cloud deployment.

---

## Author

**Vikas Annamareddy**

- GitHub: [Vikasannamareddy](https://github.com/Vikasannamareddy)
- Repository: [Technical-Documentation-Assistant](https://github.com/Vikasannamareddy/Technical-Documentation-Assistant)

Built as an end-to-end AI engineering portfolio project focusing on retrieval quality, grounded LLM generation, scalable application design, automated testing, performance optimization, and operational reliability.
