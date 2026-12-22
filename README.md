# Technical Documentation Assistant using RAG

An AI-powered technical documentation assistant built using Retrieval-Augmented Generation (RAG).

The system will allow users to ask questions about technical documentation and receive grounded answers based on the provided documents, along with relevant source citations.

## Project Status

🚧 Under Development

## Planned Features

- Technical document ingestion
- Document parsing and text extraction
- Text cleaning and chunking
- Embedding generation
- Vector database
- Semantic search
- Retrieval-Augmented Generation
- Source citations
- FastAPI backend
- Streamlit interface
- RAG evaluation
- Logging and error handling
- Automated tests
- Docker support

## Architecture

```text
Technical Documents
        ↓
Document Ingestion
        ↓
Text Cleaning
        ↓
Chunking
        ↓
Embeddings
        ↓
Vector Database
        ↓
Retriever
        ↓
Relevant Context
        ↓
LLM
        ↓
Grounded Answer
        ↓
Source Citations


## Lexical Retrieval with BM25
The system implements a custom BM25 lexical retrieval engine alongside
dense semantic retrieval using MiniLM embeddings and Qdrant.

### Features
- Custom technical documentation tokenizer.
- CamelCase, snake_case and acronym decomposition.
- Preservation of complete technical identifiers.
- Inverted index with term-frequency posting lists.
- Precomputed inverse document frequency scores.
- Configurable term-frequency saturation and document-length normalization.
- Heap-based Top-K document ranking.
- Deterministic ranking for equal scores.
- Source, framework and topic metadata filtering.
- Paginated Qdrant corpus extraction without loading vectors.
- Fingerprint-based corpus consistency validation.
- Reusable in-memory index with explicit refresh support.

### BM25 Configuration

| Parameter | Default | Description |
|---|---:|---|
| BM25_K1 | 1.2 | Term frequency saturation |
| BM25_B | 0.75 | Document length normalization |
| BM25_TOP_K | 5 | Default retrieval result count |
| BM25_SCROLL_BATCH_SIZE | 100 | Qdrant pagination batch size |
| BM25_EXPAND_IDENTIFIERS | true | Technical identifier expansion |

### Retrieval Architecture
Qdrant acts as the primary documentation store.
The BM25 corpus loader extracts existing document content and metadata,
preserving the original chunk identifiers.

Semantic retrieval and BM25 retrieval return a common RetrievedDocument
format, enabling deduplication and future hybrid rank fusion.

### Technical Tokenization

Example input:

    HTTPException(status_code=404)

Generated tokens:

    httpexception, http, exception, status_code, status, code, 404

This approach supports both complete identifier matching and
component-level keyword matching.

### Validation

Run tokenizer validation:

    python -m scripts.test_tokenizer

Run BM25 algorithm validation:

    python -m scripts.test_bm25_index

Run actual corpus integration validation:

    python -m scripts.test_bm25_retrieval

Compare semantic and lexical retrieval:

    python -m scripts.compare_retrievers --top-k 5

Run lexical retrieval unit tests:

    python -m pytest tests/test_tokenizer.py tests/test_bm25_index.py tests/test_corpus_loader.py tests/test_bm25_retriever.py tests/test_pool_merger.py -v

### Retrieval Evaluation
BM25 candidates are merged into the existing semantic and topic-based
candidate pool using stable chunk identifiers.

Existing human relevance annotations are preserved during expansion.
Method-specific scores and ranking positions are stored separately.

Expand the candidate pool:

    python -m scripts.expand_bm25_candidates --top-k 5 --dry-run
    python -m scripts.expand_bm25_candidates --top-k 5

Inspect annotation progress:

    python -m scripts.inspect_annotations

Final retrieval comparisons will use a shared human-annotated candidate
pool containing semantic, lexical and hybrid retrieval results.

### Verified Tokenizer Results

| Metric | Result |
|---|---:|
| Unit tests passed | 33 |
| Failed tests | 0 |
| Statement coverage | 100% |

### Current Limitations
- The BM25 index is maintained in memory.
- Corpus changes require an explicit index refresh.
- Concurrent index refresh is not yet thread-safe.
- Fingerprint validation requires corpus traversal.
- Tokenization is primarily optimized for English technical documentation.
- BM25 scores are not directly comparable with cosine similarity scores.
- Final comparative retrieval metrics require complete relevance judgments.


## Retrieval System Architecture

```mermaid
flowchart TD
    A[Python and FastAPI Documentation] --> B[Document Ingestion]
    B --> C[Token-aware Chunking]
    C --> D[MiniLM Embeddings]
    D --> E[(Qdrant Vector Database)]
    Q[User Query] --> F[Semantic Retriever]
    Q --> G[Technical Tokenizer]
    F --> H[Query Embedding]
    H --> E
    E --> I[Semantic Results]
    E --> J[Qdrant Corpus Loader]
    J --> K[BM25 Inverted Index]
    G --> K
    K --> L[BM25 Results]
    I --> M[Common RetrievedDocument Format]
    L --> M
    M --> N[Retrieval Evaluation]
    N --> O[Human Relevance Judgments]
    N --> P[Ranking Metrics]
```
## Cross-Encoder Reranking

The retrieval pipeline supports optional cross-encoder reranking using `cross-encoder/ms-marco-MiniLM-L6-v2`.

### Retrieval architecture

```text
User Query
    |
    +-- Semantic Retrieval (Qdrant)
    |
    +-- BM25 Retrieval
    |
    v
Weighted Reciprocal Rank Fusion
    |
    v
Top 10 Hybrid Candidates
    |
    v
Optional Cross-Encoder Reranking
    |
    v
Final Top 5 Documents
```

### Reranking features

- Joint query-document relevance scoring
- Configurable CPU inference batch size
- Raw cross-encoder relevance logits
- Deterministic ranking
- Token-length and truncation diagnostics
- Defensive copying of candidate documents
- Configurable failure handling
- Candidate-set consistency validation
- Query-level ranking diagnostics

### Performance optimization

CPU-based cross-encoder inference was benchmarked using batch sizes 1, 2, 4 and 8.

| Batch size | Mean reranking latency | P95 latency |
|---|---:|---:|
| 1 | 2415.660 ms | 5579.942 ms |
| 2 | 1593.815 ms | 2719.462 ms |
| 4 | 1185.146 ms | 1345.009 ms |
| 8 | 1109.893 ms | 1162.810 ms |

Batch size 8 reduced observed mean reranking latency by approximately 54.05% compared with batch size 1 while preserving ranking consistency in the tested workload.

### Preliminary comparative evaluation

The evaluation corpus contains 744 Python and FastAPI documentation chunks.

| Method | Precision@5 | Recall@5 | MRR@5 | nDCG@5 | Mean latency |
|---|---:|---:|---:|---:|---:|
| Semantic | 0.5600 | 0.5505 | 0.6000 | 0.5790 | 30.106 ms |
| BM25 | 0.6400 | 0.4909 | 1.0000 | 0.6915 | 7.338 ms |
| Hybrid | 0.4800 | 0.4172 | 0.9000 | 0.6015 | 40.001 ms |
| Reranked | 0.4400 | 0.3949 | 0.6500 | 0.5076 | 1226.265 ms |

Latency was measured at retrieval depth 10 across 25 queries.

### Engineering findings

Cross-encoder reranking preserved the complete hybrid candidate set for all 25 evaluation queries. However, preliminary evaluation showed a 15.62% reduction in nDCG@5 and approximately 30.66 times higher mean retrieval latency compared with hybrid retrieval.

Reranking is therefore retained as an optional component and disabled by default pending further evaluation.

### Evaluation limitations

- Only five of twenty answerable queries were eligible for ranking evaluation.
- Human relevance annotation progress was 15.18%.
- Unjudged documents receive zero gain under the preliminary evaluation policy.
- Recall is measured against known relevant documents in the annotated candidate pool.
- Results are not final production-quality measurements.
- Further evaluation is required before selecting a permanent retrieval strategy.

### Benchmark commands

Run a preliminary comparative benchmark:

```powershell
python -m scripts.run_reranking_benchmark --k 1 3 5 10 --allow-partial
```

Analyze benchmark results:

```powershell
python -m scripts.analyze_reranking_benchmark --k 5
```

Export a preliminary baseline:

```powershell
python -m scripts.export_reranking_baseline --allow-preliminary
```

Run a strict benchmark after completing relevance annotations:

```powershell
python -m scripts.run_reranking_benchmark --k 1 3 5 10
```

Export the completed baseline:

```powershell
python -m scripts.export_reranking_baseline
```
## Context Engineering and Prompt Construction

The Technical Documentation Assistant implements a modular context engineering layer that transforms retrieved documentation into structured, token-budgeted, LLM-ready messages.

### Features

- Document validation and exact duplicate detection using SHA-256 hashing.
- Near-duplicate detection using shingle-based Jaccard similarity.
- Code-aware near-duplicate filtering.
- Rank-preserving document selection.
- Configurable document and token limits.
- Token estimation using the `o200k_harmony` tokenizer.
- Dynamic context budgeting with output token reservation and safety margins.
- Request-local citation identifiers and source mapping.
- Structured JSON documentation serialization.
- Grounded system prompts with insufficient-evidence instructions.
- Separation of application instructions from untrusted retrieved content.
- Bounded context-budget correction retries.
- Dependency-injected retrieval-to-prompt orchestration.
- Document accounting and component-level latency diagnostics.

### Context Engineering Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Input Validation]
    B --> C[Semantic Retrieval]
    B --> D[BM25 Retrieval]
    C --> E[Reciprocal Rank Fusion]
    D --> E
    E --> F[Document Filtering]
    F --> G[Token-Aware Context Selection]
    G --> H[Citation Assignment]
    H --> I[Prompt Construction]
    I --> J[Final Token Budget Validation]
    J --> K[LLM-Ready Messages]
```

### Default Configuration

| Parameter | Value |
|---|---|
| Retrieval depth | 10 |
| Maximum retrieval depth | 50 |
| Maximum context documents | 5 |
| Maximum context tokens | 2000 |
| Near-duplicate similarity threshold | 0.90 |
| Application context window | 8192 |
| Reserved output tokens | 1024 |
| Token safety margin | 256 |
| Tokenizer | o200k_harmony |
| Default reranking | Disabled |

### Testing

Run context engineering unit tests:

```bash
python -m pytest tests/test_context_models.py tests/test_document_filter.py tests/test_token_counter.py tests/test_context_builder.py tests/test_prompt_builder.py tests/test_context_pipeline.py -q
```

Measure context engineering coverage:

```bash
python -m pytest tests/test_context_models.py tests/test_document_filter.py tests/test_token_counter.py tests/test_context_builder.py tests/test_prompt_builder.py tests/test_context_pipeline.py --cov=app.context --cov-report=term-missing
```

Execute real retrieval-to-prompt integration testing:

```bash
python -m scripts.test_context_pipeline
```

The integration tests validate document accounting, citation mapping, token budgets, retrieval depth, empty retrieval handling, request validation and corpus integrity.

### Design Decisions and Limitations

- The application retrieves more candidates than it includes in the final prompt to accommodate filtering and token-budget constraints.
- Cross-encoder reranking is disabled by default based on preliminary retrieval quality and latency measurements. Complete human relevance annotations are required before making a final decision.
- Token counts are local estimates and may differ from provider-reported usage.
- JSON serialization and message separation reduce structural ambiguity but do not guarantee prompt injection resistance.
- Nonempty context does not guarantee relevant or sufficient evidence.
- Structural integration tests do not establish answer faithfulness or citation correctness.
- LLM generation and post-generation citation validation are implemented in the next development milestone.

## REST API

The Technical Documentation Assistant exposes its RAG pipeline through a versioned FastAPI REST API.

### Backend Features

- FastAPI application factory pattern
- Application lifespan management
- Shared RAG service initialization
- Dedicated RAG worker thread
- Dependency injection
- Pydantic request and response validation
- Grounded answer generation with Groq
- Citation validation and automatic repair
- Token usage and latency diagnostics
- Graceful resource cleanup
- Swagger and ReDoc documentation

### Start the API Server

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

### Available Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | Application information |
| GET | /health | Application liveness |
| GET | /ready | RAG service readiness |
| POST | /api/v1/query | Generate a documentation-based answer |
| GET | /docs | Interactive Swagger documentation |
| GET | /redoc | API reference |
| GET | /openapi.json | OpenAPI specification |

### Example Request

POST /api/v1/query

```json
{
    "query": "How do you handle exceptions in Python?",
    "top_k": 5,
    "source": null
}
```

### Request Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| query | string | Technical question, maximum 4000 characters after trimming |
| top_k | integer or null | Retrieval depth between 1 and 50 |
| source | string or null | Optional exact document source filter |

If top_k is omitted, the configured retrieval pipeline default is used.

### Response

The API returns:

- Generated answer
- Answer status
- Citation metadata
- Retrieval diagnostics
- Context token count
- LLM token usage
- Citation repair statistics
- End-to-end RAG latency

### HTTP Status Codes

| Status | Description |
|--------|-------------|
| 200 | Query processed successfully |
| 405 | Unsupported HTTP method |
| 422 | Request validation failure |
| 500 | Unexpected internal error |
| 502 | Answer generation failure |
| 503 | RAG service unavailable |

### API Testing

Run automated unit tests:

```bash
python -m pytest tests/test_api_application.py tests/test_api_lifecycle.py tests/test_api_schemas.py tests/test_api_query.py -v
```

With the API server running, execute integration testing:

```bash
python -m scripts.test_api_integration --all
```

### Integration Benchmark

| Metric | Observed result |
|--------|-----------------|
| Query test cases | 9 |
| Passed cases | 9 |
| Answerable queries answered | 6/6 |
| Out-of-domain queries abstained | 2/2 |
| Empty-context abstention | 1/1 |
| Invalid requests rejected | 10/10 |
| Mean HTTP latency | 12,822.024 ms |
| Mean LLM latency for API-invoking queries | 14,335.997 ms |
| Total token usage | 21,971 |
| Successful citation repairs | 2/2 |
| Empty-context token usage | 0 |

These results describe a limited integration smoke benchmark.
They do not establish general answer faithfulness, retrieval
quality, concurrent throughput or production load capacity.

### Known Limitations

- Retrieval may select irrelevant documentation for out-of-domain questions.
- LLM generation is currently the dominant latency component.
- RAG execution is serialized using one dedicated worker.
- Citation validation confirms reference consistency, not factual entailment.
- Retrieval quality evaluation requires completion of the human annotation dataset.
- The local API is intended for development and is not yet protected by production authentication or rate limiting.

## FastAPI Backend

The Technical Documentation Assistant exposes a Retrieval-Augmented
Generation API for Python and FastAPI documentation.

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | Application information |
| GET | /health | Application health check |
| GET | /ready | RAG service readiness check |
| POST | /api/v1/query | Generate a grounded documentation answer |
| GET | /docs | Swagger API documentation |
| GET | /redoc | ReDoc API documentation |
| GET | /openapi.json | OpenAPI specification |

### API Features

- Application lifespan management
- Shared RAG service initialization
- Dependency injection
- Strict Pydantic request validation
- Configurable operational limits
- Advanced character validation
- Request ID middleware
- Request processing time middleware
- Response metadata
- UTC response timestamps
- Retrieval and generation diagnostics
- Citation validation and repair
- Insufficient-evidence responses

### API Configuration

API operational settings are maintained in `.env.api`.

| Variable | Default |
|----------|---------|
| API_MAX_QUERY_CHARS | 4000 |
| API_MAX_TOP_K | 50 |
| API_DEFAULT_TOP_K | 10 |
| API_MAX_SOURCE_CHARS | 2048 |

A configuration template is available in `.env.api.example`.

### Start the API

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Swagger documentation:

http://127.0.0.1:8000/docs

### Example Query

```json
{
    "query": "How do Python functions work?",
    "top_k": 5
}
```

### Response Headers

| Header | Description |
|--------|-------------|
| X-Request-ID | Unique request identifier |
| X-Process-Time-MS | Server processing time until response start |

### Response Metadata

Successful query responses contain metadata including:

- Request ID
- API version
- UTC metadata generation timestamp

The request ID in the response body matches the request ID header,
allowing API responses to be correlated with server logs.

### Automated Testing

Run the complete regression suite:

```bash
python -m pytest tests/ -q
```

Run API coverage:

```bash
python -m pytest tests/ --cov=app.api --cov-report=term-missing
```

### Integration Testing

With the API server running and Qdrant and Groq configured:

```bash
python -m scripts.test_api_integration --all
```

### Current Limitations

- Retrieval quality evaluation requires completion of relevance annotations.
- Citation ID validation alone does not establish answer faithfulness.
- Out-of-domain detection requires further calibration.
- Authentication, rate limiting and deployment hardening remain planned.

## Observability and Monitoring

The application implements structured JSON logging, request
correlation and Prometheus-compatible monitoring.

### Monitoring Features

- Unique request ID tracking
- Context propagation across worker threads
- HTTP request counts and response status metrics
- HTTP processing latency histograms
- Cache hit and miss counters
- RAG pipeline execution counters
- Semantic relevance gate decisions
- Retrieval and LLM latency histograms
- Reported LLM generation attempts and token consumption
- Answered and insufficient-evidence response counters

### Metrics Endpoint

GET /metrics

Access metrics locally at:

http://127.0.0.1:8000/metrics

### Testing

```bash
python -m pytest tests/test_observability.py -v
```

### Limitations

- Metrics are maintained per application process.
- Metrics reset when the process restarts.
- Cached responses do not contribute additional token usage.
- Failed provider requests may have unreported token usage.
- Persistent Prometheus and Grafana infrastructure is not yet deployed.
- The metrics endpoint should remain private.