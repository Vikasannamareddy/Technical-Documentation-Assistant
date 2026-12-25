A production-oriented Retrieval-Augmented Generation (RAG) application that answers questions about Python and FastAPI using official technical documentation, with source citations and explicit abstention when evidence is insufficient.

The project implements an end-to-end AI engineering workflow: ingestion, embedding, hybrid retrieval, ranking, context construction, LLM generation, evaluation, API serving, caching, observability, security, and automated testing. It is designed to run natively on a CPU without requiring Docker for the application.

Features · Architecture · Quick start · API · Benchmarks · Testing
Project highlights
Metric	Observed result
Indexed documentation chunks	744
Passing local automated tests	2,258
Local statement coverage	94%
Answer-status accuracy at top-k 20	100% (12/12 queries)
Out-of-domain abstention in answer evaluation	100% (4/4 queries)
Peak cached throughput	194.70 requests/sec
Paired cold-to-warm latency comparison	1,179.89 ms → 9.61 ms
Observed cache latency reduction	99.19%
Successful measured load-test requests	601/601
GitHub Actions workflow	Successful on Linux
These are local development and benchmark results, not production service-level guarantees. See benchmark methodology and limitations. The test count and coverage badges are static snapshots; the CI badge reflects the latest workflow status.
Features
- Documentation ingestion: Fetches, cleans, chunks, embeds, and stores Python and FastAPI documentation with source metadata.
- Hybrid retrieval: Combines dense semantic search in Qdrant and a custom BM25 lexical index using Reciprocal Rank Fusion (RRF).
- Technical tokenizer: Preserves programming identifiers and expands snake_case, camelCase, acronyms, and alphanumeric terms.
- Optional cross-encoder reranking: Supports a second-stage neural reranker; evaluated independently rather than enabled unconditionally.
- Relevance gating: Rejects likely out-of-domain questions before expensive LLM generation when the calibrated gate is enabled.
- Token-aware context assembly: Filters exact and near-duplicate chunks, applies document and token limits, and produces citation-labelled evidence.
- Grounded generation: Uses Groq for LLM inference, with structured prompts, citation validation, bounded citation repair, and insufficient-evidence responses.
- REST API and frontend: FastAPI endpoints, OpenAPI documentation, and a Streamlit interface with source citations and request diagnostics.
- TTL response cache: Avoids repeated retrieval and generation for eligible matching requests.
- Observability: Request IDs, processing time, structured logging, Prometheus metrics, and health/readiness checks.
- Security controls: Optional bearer-key authentication, sliding-window rate limiting, request validation, and prompt-injection defenses.
- Evaluation and CI: Retrieval and answer-quality evaluation scripts, concurrent API load testing, pytest, coverage reports, and GitHub Actions.
Architecture
```mermaid
flowchart TD
    subgraph Offline["Offline documentation ingestion"]
        A["Python and FastAPI documentation"] --> B["Load and clean"]
        B --> C["Chunk and attach metadata"]
        C --> D["Local sentence embeddings"]
        D --> E[("Qdrant vector store")]
        E --> F["Build BM25 lexical index"]
    end
    subgraph Online["Online question answering"]
        U["Streamlit UI or API client"] --> API["FastAPI"]
        API --> S["Authentication, rate limits and validation"]
        S --> K{"TTL cache hit?"}
        K -->|Yes| R["API response"]
        K -->|No| G{"Semantic relevance gate"}
        G -->|Insufficient| X["Insufficient evidence"]
        G -->|Relevant| H["Hybrid retrieval"]
        E --> H
        F --> H
        H --> I["Reciprocal Rank Fusion"]
        I --> O["Optional cross-encoder reranking"]
        O --> J["Context filtering and token budgeting"]
        J --> P["Citation-labelled prompt"]
        P --> L["Groq LLM"]
        L --> V["Citation validation and bounded repair"]
        V --> T["Cache eligible answer"]
        T --> R
        X --> R
    end
    API -.-> M["Logs, request IDs and Prometheus metrics"]
```
The offline pipeline prepares the knowledge base; the online pipeline answers questions without re-ingesting the corpus. Optional modules can be selected based on measured quality, latency, and deployment constraints. The calibrated semantic gate and hybrid retrieval are the evaluated serving approach; cross-encoder reranking is an available experimental alternative.
Retrieval and generation flow
1. Validate the query and its optional retrieval settings.
2. Check the response cache using the effective query parameters.
3. If enabled, use the semantic relevance gate to reject queries unlikely to be covered by the corpus.
4. Retrieve semantic and BM25 candidates and combine their ranks with RRF.
5. Optionally rerank candidates with a cross-encoder.
6. Remove redundant or unsuitable evidence, respect the document and token budgets, and assign source IDs.
7. Send a grounded prompt to the Groq model.
8. Validate cited source IDs and attempt bounded repair where appropriate.
9. Return the answer or an explicit insufficient-evidence result, source metadata, and diagnostics.
For RRF, each document receives a score based on the reciprocal of its rank in the input result lists. This avoids directly comparing BM25 and vector-similarity scores, which use different scales.
Technology stack
Layer	Technology
Language	Python 3.11
API	FastAPI, Uvicorn, Pydantic
Interface	Streamlit
Embeddings	Sentence Transformers, sentence-transformers/all-MiniLM-L6-v2 (384 dimensions)
Vector database	Qdrant
Lexical search	Custom BM25 and technical tokenizer
Rank fusion	Reciprocal Rank Fusion (RRF)
Optional reranking	cross-encoder/ms-marco-MiniLM-L6-v2
Answer generation	Groq, evaluated with openai/gpt-oss-20b
Token budgeting	tiktoken
Metrics	Prometheus client
Testing	pytest, pytest-cov
Continuous integration	GitHub Actions
Model downloads and provider availability are external dependencies; model selection is configurable.
Repository layout
Technical-Documentation-Assistant/
├── .github/
│   └── workflows/
│       └── ci.yml
├── app/
│   ├── api/             # API routing, lifecycle, security, cache, metrics
│   ├── context/         # Filtering, token budgeting, prompts, context pipeline
│   ├── core/            # Configuration and observability
│   ├── embeddings/      # Local embedding model and document embedding
│   ├── evaluation/      # Retrieval and answer evaluation
│   ├── generation/      # Groq client, answer generation and citation validation
│   ├── ingestion/       # Loading, cleaning, chunking and ingestion pipeline
│   ├── retrieval/       # Semantic, BM25, hybrid retrieval and reranking
│   ├── services/        # End-to-end RAG orchestration
│   ├── vector_store/    # Qdrant integration
│   └── main.py          # FastAPI application entry point
├── frontend/            # Streamlit UI, API client and presentation helpers
├── scripts/             # Integration checks and benchmark utilities
├── tests/               # Automated regression tests
├── data/
│   ├── evaluation/      # Candidate pools, annotations and evaluation datasets
│   └── processed/       # Generated reports and processed data
├── docs/                # Project documentation
├── .env.example         # Environment configuration template
├── .gitignore
├── requirements.txt
├── requirements-frontend.txt
├── requirements-dev.txt
└── README.md
Generated reports, local environment files, and database contents may not be present in a fresh clone.
Quick start
Prerequisites
- Python 3.11 and Git.
- A reachable Qdrant instance with compatible vector configuration.
- A Groq API key for live answer generation.
- Internet access for first-time model/tokenizer downloads and external API calls.
The following instructions use Windows PowerShell. The Python code and test workflow also run on Linux. Qdrant may be provided by a standalone installation or a managed instance; its availability is separate from starting FastAPI.
1. Clone the repository and create a virtual environment
git clone https://github.com/Vikasannamareddy/Technical-Documentation-Assistant.git
cd Technical-Documentation-Assistant
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
On Linux or macOS, use python3.11 -m venv .venv and source .venv/bin/activate.
2. Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-frontend.txt -r requirements-dev.txt
python -m pip check
The backend, frontend, and development requirements are kept separate. Install all three for local development and test execution.
3. Configure the application
Create a local environment file from the template if one does not already exist:
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
Edit the environment file using your own configuration. Never commit real credentials.

The following are example values from the evaluated configuration, not a substitute for the repository's complete configuration template.
GROQ_API_KEY=your_groq_api_key_here
QDRANT_COLLECTION_NAME=technical_documentation_v2
RELEVANCE_GATE_ENABLED=true
RELEVANCE_GATE_MIN_SCORE=0.5479230900720222
Set the Qdrant connection settings in the template to match your reachable instance. Refer to app/core/config.py and app/api/config.py for the supported configuration fields and defaults.

The relevance threshold above is from a limited calibration experiment on the evaluated corpus and embedding model. Recalibrate it when changing the corpus or embedding model. To test an uncalibrated corpus, disable the gate explicitly until a suitable threshold is available.
4. Prepare the documentation corpus
The backend validates the Qdrant collection at startup and requires a non-empty corpus. The benchmarked collection is technical_documentation_v2, containing 744 chunks.

A fresh Qdrant installation will not automatically contain these documents. Use the repository's ingestion utilities to load the official documentation, split it into chunks, embed it using the configured model, and index it in the selected Qdrant collection before starting the API.

To locate the ingestion entry points in the current checkout:
Get-ChildItem scripts -Filter "*ingest*.py" | Select-Object Name
Get-ChildItem scripts -Filter "*index*.py" | Select-Object Name
Inspect the corresponding script's options before running an ingestion or indexing job. Do not overwrite an existing evaluation collection unintentionally. The ingestion command and native Qdrant provisioning procedure should be verified against the current checkout before treating this guide as a complete clean-machine deployment recipe.

The runtime service builds the BM25 index from the existing Qdrant corpus during initialization.
5. Start the backend
From the repository root, with the virtual environment activated:
$env:API_DEFAULT_TOP_K="20"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
Wait for application startup to complete.
Service	Local URL
Swagger UI	http://127.0.0.1:8000/docs
ReDoc	http://127.0.0.1:8000/redoc
Health check	http://127.0.0.1:8000/health
Readiness check	http://127.0.0.1:8000/ready
Invoke-RestMethod http://127.0.0.1:8000/ready
The evaluated local deployment uses one Uvicorn process and one managed RAG worker to limit model duplication and memory usage.
6. Start the Streamlit interface
In a second PowerShell terminal, navigate to the same repository and activate the virtual environment:
.\.venv\Scripts\Activate.ps1
python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
Open http://127.0.0.1:8501.

The interface supports asking technical questions, viewing cited documentation, inspecting request diagnostics and cache status, and configuring retrieval depth.
API reference
Method	Endpoint	Purpose
GET	/	Application identification and documentation link
GET	/health	Liveness check
GET	/ready	RAG service readiness
POST	/api/v1/query	Answer a documentation question
GET	/metrics	Prometheus metrics
GET	/docs	Interactive OpenAPI documentation
GET	/redoc	Alternative API documentation
GET	/openapi.json	OpenAPI schema
Query request
{
  "query": "How does FastAPI validate integer path parameters?",
  "top_k": 20
}
PowerShell example for the local development configuration (authentication disabled):
$body=@{
    query="How does FastAPI validate integer path parameters?"
    top_k=20
} | ConvertTo-Json
$response=Invoke-RestMethod -Uri http://127.0.0.1:8000/api/v1/query -Method Post -ContentType "application/json" -Body $body
$response | ConvertTo-Json -Depth 10
The query request also supports an optional source filter. Omitting top_k uses the backend default.

The response includes an answer status (answered or insufficient_evidence), answer text, citations, diagnostics and response metadata. Consult Swagger UI for the exact schema in the current version.
Example questions
Question	Expected behavior
How do you create a list comprehension in Python?	Grounded explanation with Python documentation citations
What is the purpose of the init method?	Grounded Python explanation
How does FastAPI validate integer path parameters?	Explanation with relevant FastAPI citations
How do you return an HTTP 404 error in FastAPI?	Relevant FastAPI example
How do you configure routes in Ruby on Rails?	Insufficient evidence
How do I cook chicken biryani?	Insufficient evidence
Responses are model-generated and may vary. A source citation ID must correspond to supplied evidence; its presence alone does not prove factual correctness or entailment.
HTTP errors and diagnostics
- 401: Missing or invalid credentials when authentication is enabled.
- 422: Invalid request or operational limit violation.
- 429: Rate limit exceeded.
- 502: Answer generation failure.
- 503: RAG service unavailable.
- 500: Unexpected server error.
Query responses expose cache status in X-Cache when applicable, with request identification and processing-time headers for troubleshooting.
Configuration, caching and security
The evaluated retrieval candidate depth is 20. Context construction selects a smaller evidence set (configured maximum of five documents and a 2,000-token context budget in the evaluated settings). These values are tunable.

The TTL cache stores eligible answers for matching query parameters. Changing the effective retrieval depth or source filter can produce a different cache key. Cache hits bypass generation for the current request; historical generation metadata may still describe the original response.

To enable optional API authentication and rate limiting for a trusted local setup, configure these environment variables in the backend process:
$env:RAG_API_ACCESS_KEY=(python -c "import secrets; print(secrets.token_urlsafe(32))")
$env:RAG_API_AUTH_REQUIRED="true"
$env:RAG_API_RATE_LIMIT="10"
$env:RAG_API_RATE_WINDOW_SECONDS="60"
Restart the backend to apply changes. Set the same access key in the Streamlit process environment or trusted API client; do not print it, log it, or commit it. Clients send an Authorization: Bearer <key> header to protected query endpoints.

Additional controls include request-size and input validation, separation of untrusted questions/documents from system instructions, citation ID validation, and bounded token budgets.

These are defense-in-depth measures, not a guarantee against prompt injection or hallucinations. For any future public deployment, use HTTPS, restrict monitoring endpoints, enforce authentication and appropriate rate limits, manage secrets securely, and review abuse controls. The local shared-key and in-process rate limiting design is not a multi-tenant or distributed authorization system.
Benchmark results
Answer evaluation
The end-to-end answer evaluation used 12 questions: eight answerable Python/FastAPI queries and four out-of-domain queries.
Metric	Top-k 5	Top-k 20
Correct answer/abstention status	11/12 (91.67%)	12/12 (100%)
In-scope answer rate	7/8 (87.5%)	8/8 (100%)
Out-of-scope abstention	4/4 (100%)	4/4 (100%)
Out-of-scope LLM avoidance	4/4 (100%)	4/4 (100%)
Mean end-to-end latency	6,805.54 ms	5,220.08 ms
Reported total tokens	18,986	16,702
At top-k 5, the integer path-parameter question abstained despite being in scope. Increasing retrieval depth to 20 recovered supporting evidence in the subsequent run. This motivated the evaluated default candidate depth of 20.

These are single evaluation runs on a small dataset; the answer-status result is not a claim of 100% answer correctness. The top-k 20 run had no human content review at the time of reporting. Provider latency, model output, and repair attempts can vary. Retrieval ranking experiments using incomplete annotations are preliminary, and no blanket claim is made that hybrid search or reranking always improves quality.
Relevance gate calibration
The semantic relevance gate was calibrated on 15 labelled questions and evaluated on a separate 12-question validation set (six in scope and six out of scope). The trial threshold was approximately 0.547923; all 12 held-out validation statuses were classified correctly in that experiment. This small validation set does not establish generalized performance on unseen domains.
API performance
The following results were measured on localhost with CPU inference, one Uvicorn worker, one managed RAG worker, retrieval top-k 20, and temporarily disabled rate limiting.
Scenario	Concurrency	Throughput (RPS)	Mean (ms)	P95 (ms)
Initial cold-cache answer	1	0.85	1,179.89	1,179.89
Cached answer	1	102.66	9.61	14.32
Cached answer	4	194.70	20.15	24.04
Cached answer	8	156.65	49.13	65.37
Out-of-domain	1	22.53	44.23	56.83
Out-of-domain	4	21.65	182.86	327.86
Out-of-domain	8	23.00	337.47	595.44
- 601/601 measured requests succeeded, plus one separate successful cache verification request.
- All 300 cached-scenario requests were cache hits.
- All 300 out-of-domain requests returned the expected insufficient-evidence status.
- Peak measured cached throughput was 194.70 RPS at concurrency four.
- Comparing the single cold-cache request with mean cached latency at concurrency one gives approximately 122.74× speedup and 99.19% latency reduction.
Methodology and limitations: The benchmark used a repeated answerable question and a repeated out-of-domain question, 100 requests per concurrent scenario, and one initial cold-cache measurement. It does not establish sustained production capacity, full concurrent uncached LLM throughput, or universal cache savings. The out-of-domain load benchmark checked answer status rather than independently counting provider requests. Rate limiting was disabled only for controlled localhost benchmarking.
Testing and continuous integration
Automated tests
python -m pytest tests/ -q
Verified local test run: 2,258 passed, with 94% statement coverage across the reported backend and frontend modules. Coverage indicates exercised statements, not exhaustive behavioral correctness; Streamlit UI execution and some startup paths remain coverage gaps.
Generate test and coverage reports
New-Item -ItemType Directory -Force -Path artifacts
python -m pytest tests/ -q --cov=app --cov=frontend --cov-report=term-missing --cov-report=xml:artifacts/coverage.xml --cov-report=html:artifacts/coverage_html --junitxml=artifacts/test-results.xml
Start-Process artifacts/coverage_html/index.html
GitHub Actions
The workflow in .github/workflows/ci.yml runs on pushes and pull requests targeting main, and supports manual execution. It:
1. Checks out the repository and configures Python 3.11 on a Linux runner.
2. Installs the backend, frontend and development dependencies with pip caching.
3. Checks dependency compatibility and Python syntax.
4. Executes regression tests with coverage.
5. Uploads JUnit, XML and HTML coverage artifacts.
CI uses a non-secret placeholder Groq key for isolated unit tests instead of production credentials. Live integration and load-testing scripts are executed separately when a real service is available. The CI pipeline validates changes; automated production deployment is not configured.

View workflow runs
Integration and evaluation commands
After configuring the Qdrant corpus and the required runtime dependencies:
python -m scripts.test_hybrid_retrieval
python -m scripts.test_rag_service --query "How do Python functions work?"
python -m scripts.calibrate_relevance_gate
python -m scripts.run_answer_evaluation --top-k 20
Live LLM generation may consume API quota. Evaluation operations that write candidate pools or human annotations should be treated as dataset-management operations, not automatic parts of application startup.

For retrieval comparisons while annotations remain incomplete:
python -m scripts.run_comparative_benchmark --k 1 3 5 10 --allow-partial
python -m scripts.run_reranking_benchmark --k 1 3 5 10 --allow-partial
Reports from partial annotation runs are preliminary. Complete and validate judgments before drawing final retrieval-quality conclusions.

To reproduce the API load benchmark, start a fresh backend with caching enabled, use a controlled localhost configuration with rate limiting temporarily disabled, then run:
python -m scripts.benchmark_api_load --concurrency 1 4 8 --requests 100 --top-k 20
Restore normal rate limiting afterward. Generated reports are written to data/processed/reports/.
Troubleshooting
Problem	Suggested check
Backend does not become ready	Check Qdrant connectivity, collection name, vector dimensions and point count.
Relevance gate requires calibration	Supply a calibrated threshold or disable the gate during uncalibrated testing.
Groq key validation fails	Configure a valid key for live inference; use isolated dummy credentials only for mocked tests.
CI reports missing modules	Check all three requirements files; declare dependencies instead of relying on packages installed manually.
API returns 401	Verify authentication configuration and the access key provided by the client.
API returns 429	Wait for the rate-limit window or adjust the controlled test configuration.
Answer is insufficient despite being in scope	Inspect the retrieved chunks, context budget, ranking and relevance gate; compare retrieval depths.
Repeated query is a MISS	Verify the cache settings, TTL, effective top-k, source filter and answer eligibility.
Documentation sources
- Python 3.11 tutorial
- FastAPI tutorial
The corpus is based on official technical documentation. Source URLs are retained with retrieved chunks so users can inspect the original evidence. Respect source licensing and attribution when redistributing documentation or derived corpora.
Roadmap
- [x] Documentation ingestion, embeddings and Qdrant integration
- [x] Semantic search, custom BM25, RRF and hybrid retrieval
- [x] Optional neural reranking and retrieval evaluation
- [x] Token-aware context construction and grounded answer generation
- [x] Citation validation and bounded repair
- [x] FastAPI API, relevance gate, caching and observability
- [x] Streamlit user interface
- [x] Authentication, rate limits and prompt hardening
- [x] Answer evaluation and concurrent API performance benchmarking
- [x] GitHub Actions continuous integration
- [ ] Verify clean-machine native deployment and finalize operational documentation
- [ ] Expand judged retrieval and human-reviewed answer datasets
- [ ] Add sustained mixed-workload and uncached generation benchmarks
- [ ] Optional Docker packaging and distributed caching when needed
Author
Vikas Annamareddy

GitHub profile · Project repository

Built as an end-to-end AI engineering portfolio project focused on retrieval quality, grounded generation, testing, performance, and operational reliability.