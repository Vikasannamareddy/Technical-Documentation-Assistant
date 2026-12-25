Native deployment and operations
This guide describes the Windows PowerShell deployment of the Technical Documentation Assistant using FastAPI, Streamlit, embedded Qdrant and Groq. No Docker or separate Qdrant server is required in local mode.

The verified deployment is a local, single-process API with one managed RAG worker. It is intended for development, demonstrations and portfolio evaluation, not public multi-tenant hosting.
1. Prerequisites
- Python 3.11, Git and Windows PowerShell.
- A Groq API key for live generation.
- Network access for official documentation ingestion, initial model/tokenizer downloads and the Groq API.
- Available disk space for dependencies, model caches and persistent Qdrant storage.
- Available loopback ports 8000 (FastAPI) and 8501 (Streamlit).
2. Prepare a fresh checkout
Skip this section if the repository and its functioning virtual environment already exist.
git clone https://github.com/Vikasannamareddy/Technical-Documentation-Assistant.git
cd Technical-Documentation-Assistant
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-frontend.txt -r requirements-dev.txt
python -m pip check
Create the local configuration file only if it does not already exist:
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
Inspect the template and set valid local values. Never store a real key in the tracked template, documentation, or a Git commit. Local credentials and database storage should remain private.
3. Application configuration
Example .env settings for a fresh database:
GROQ_API_KEY=replace_with_your_own_key
GROQ_CHAT_MODEL=openai/gpt-oss-20b
QDRANT_MODE=local
QDRANT_PATH=data/qdrant
QDRANT_COLLECTION_NAME=technical_documentation_v2
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DEVICE=cpu
RELEVANCE_GATE_ENABLED=false
Use the application defaults or existing validated values for remaining configuration fields. The embedding model above produces 384-dimensional vectors in the evaluated setup. Do not change it against an existing collection without rebuilding the corresponding vector index.

The previously evaluated collection uses these relevance settings:
RELEVANCE_GATE_ENABLED=true
RELEVANCE_GATE_MIN_SCORE=0.5479230900720222
The threshold was calibrated for the evaluated corpus and embedding model. A newly fetched corpus may differ; start with the gate disabled, recalibrate, review the calibration and held-out validation results, and enable it only if appropriate.

For the evaluated default retrieval depth, set this override in the PowerShell session that launches the application, or use the matching API configuration:
$env:API_DEFAULT_TOP_K="20"
Local versus server mode
Setting	Embedded local mode	Server mode
QDRANT_MODE	local	server
Primary connection	QDRANT_PATH	QDRANT_URL
Storage	Local disk, managed by Python client	Separately managed Qdrant instance
QDRANT_API_KEY	Not needed for local storage	Set privately when required
Multiple independent clients accessing storage	Not supported for the same local directory	Supported through the server API
For an existing local deployment, preserve the active collection, path and model settings. A separate server can be configured later using the existing server-mode settings; it is not needed for the current deployment.
4. Initialize the documentation corpus
Existing database: skip ingestion if the validated collection already exists. The backend does not need to ingest documents on every start.

Fresh empty database only: the following command uses the confirmed CLI entry point to ingest all configured Python and FastAPI sources.
python -m scripts.run_ingestion --framework all --collection technical_documentation_v2
The command creates/ensures the selected collection, fetches documentation, chunks and embeds it, upserts points, writes a JSON report in data/processed/reports/, and closes the vector store.

Do not execute this ingestion command against the existing benchmark collection just to reproduce the historical point count. Source pages can change. The command targets the named collection and may change its content; the CLI protects the original technical_documentation baseline but does not protect every existing collection. Use a fresh, isolated storage directory or collection for intentional rebuilds, and retain the original evaluated corpus and its reports.

If the backend is running, stop it before ingestion in local mode.

For available CLI arguments:
python -m scripts.run_ingestion --help
The complete collection validator expects every configured source, so a limited or framework-only ingestion run is not equivalent to the full corpus.
5. Validate the collection
With FastAPI stopped, execute:
python -m scripts.validate_collection --collection technical_documentation_v2
Review metadata, source coverage, point count, vector dimensions, finite normalized vectors, token limits, chunk indexes and validation errors. Warning-level repeated content is not automatically deleted.

The verified existing collection snapshot (25 December 2026) returned:
Metric	Observed result
Database points	744
Scanned points	744
Documentation sources	30
Missing sources	0
Vector dimensions	384
Python chunks	518
FastAPI chunks	226
Maximum chunk tokens	240
Average chunk tokens	202.64
Total content tokens	150,762
Repeated chunk content within sources	4 (warning)
Validation errors	0
Validation latency	0.531 s
Result	PASSED
Fresh ingestion may produce different statistics. It was not rerun against the benchmark collection during deployment verification.

For a newly populated corpus, run the calibration script after validation, while the backend is stopped. Verify the script is targeting that corpus (the calibration workflow was evaluated using technical_documentation_v2).
python -m scripts.calibrate_relevance_gate
Review its results before enabling the relevance gate.
6. Launch the application
For the verified Windows deployment:
.\scripts\start_local.ps1
The launcher checks the virtual environment, application files, port availability and package consistency; starts FastAPI with one worker; waits for readiness; starts Streamlit; waits for its HTTP response; and opens the frontend in the browser. Both processes inherit the launching shell's environment.

If model initialization needs additional time:
.\scripts\start_local.ps1 -StartupTimeoutSeconds 240
If execution policy prevents a reviewed local script from running, use a session-scoped policy instead of changing system policy:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
The backend should already be stopped when launching. A message that port 8000 or 8501 is occupied prevents duplicate model/server processes. It does not indicate a problem with the existing server.
Manual fallback (two terminals)
Backend:
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
After backend readiness succeeds, start the frontend in a separate terminal:
.\.venv\Scripts\Activate.ps1
python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
The processes need consistent API configuration and, when authentication is enabled, the same access key.
7. Verify the application
Endpoint	Purpose
http://127.0.0.1:8501	Streamlit UI
http://127.0.0.1:8000/docs	Swagger UI
http://127.0.0.1:8000/health	Liveness
http://127.0.0.1:8000/ready	Readiness
http://127.0.0.1:8000/metrics	Prometheus metrics
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/ready
API smoke testing
Run these from the same environment as the configured API key, while the backend is ready.
$headers=@{}
if ($env:RAG_API_ACCESS_KEY) {
    $headers["Authorization"]="Bearer $env:RAG_API_ACCESS_KEY"
}
$body=@{
    query="How do you create a list comprehension in Python?"
    top_k=20
} | ConvertTo-Json
$first=Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/v1/query" -Method Post -ContentType "application/json" -Headers $headers -Body $body -UseBasicParsing -ErrorAction Stop
Write-Host "First status: $(($first.Content | ConvertFrom-Json).status)"
Write-Host "First cache: $($first.Headers['X-Cache'])"
$second=Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/v1/query" -Method Post -ContentType "application/json" -Headers $headers -Body $body -UseBasicParsing -ErrorAction Stop
Write-Host "Second status: $(($second.Content | ConvertFrom-Json).status)"
Write-Host "Second cache: $($second.Headers['X-Cache'])"
$oodBody=@{
    query="How do I cook chicken biryani?"
    top_k=20
} | ConvertTo-Json
$ood=Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/query" -Method Post -ContentType "application/json" -Headers $headers -Body $oodBody -ErrorAction Stop
Write-Host "Out-of-domain status: $($ood.status)"
Verified after restarting the existing deployment:
First status: answered
First cache: MISS
Second status: answered
Second cache: HIT
Out-of-domain status: insufficient_evidence
The first request is a MISS only when no matching eligible cached answer exists. The smoke test checks API statuses and cache behavior, not an independent content-quality or provider-call audit.
8. Shut down and maintain embedded Qdrant safely
Stop Streamlit first, then Uvicorn, by pressing Ctrl+C in their respective server windows. Wait for graceful shutdown. Closing the launcher terminal does not necessarily stop the separately launched processes.
Operation	Keep backend running?
Query through UI or HTTP API	Yes
API performance benchmark	Yes
Ingestion, validation or inspection that opens a separate embedded Qdrant client	No
Back up the local storage directory	No; stop all clients first
Embedded Qdrant uses an exclusive storage lock. A second Python process opening the same directory can fail with an AlreadyLocked or permission-denied exception even when the database is healthy.

If that happens, close all clients using the same storage path, confirm their processes have exited, and retry. Do not remove database files or lock files to work around an active process.

Check port occupancy:
Test-NetConnection 127.0.0.1 -Port 8000
Test-NetConnection 127.0.0.1 -Port 8501
Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | Select-Object LocalPort,OwningProcess
If necessary, inspect Python command lines locally to identify orphaned application processes; avoid sharing sensitive command-line arguments. Close only confirmed application processes.

Before an intentional corpus change, preserve an offline copy of the existing storage and matching evaluation data. Do not overwrite the benchmark collection or reuse its evaluation claims for a different corpus without revalidation.
9. Security and monitoring
For optional bearer-key authentication and local rate limiting, configure the launching PowerShell session:
$env:RAG_API_ACCESS_KEY=(python -c "import secrets; print(secrets.token_urlsafe(32))")
$env:RAG_API_AUTH_REQUIRED="true"
$env:RAG_API_RATE_LIMIT="10"
$env:RAG_API_RATE_WINDOW_SECONDS="60"
.\scripts\start_local.ps1
Stop existing servers before launching with changed settings. Do not display or commit the generated access key. The launcher starts both processes with the same environment; clients must use the corresponding bearer key for protected query requests.

Keep both services bound to loopback for this configuration. Health, readiness and metrics endpoints must not be treated as protected by the query endpoint's authentication. A public deployment would require HTTPS, appropriate network access restrictions, protected monitoring, secret management, robust user-level authorization and rate limiting designed for multiple instances.

Use request IDs, API timing headers, cache status, structured server logs and the metrics endpoint to diagnose issues. Temporarily disabling rate limiting for a controlled local benchmark is not a normal production setting; restore the intended configuration afterward.
10. Regression testing and CI
Run offline/unit regression checks after changes. Stop live services if any test opens the same local storage.
python -m pip check
python -m compileall -q app frontend scripts tests
python -m pytest tests/ -q
The previous full local regression run passed 2,258 tests with 94% statement coverage. Confirm the same suite after deployment-script changes. GitHub Actions validates the project on Linux using mocked test credentials and produces test/coverage artifacts; it is not an automated public deployment.
11. Troubleshooting
Symptom	Action
Port 8000 or 8501 already in use	Stop the corresponding existing server before launching again.
Unable to connect to the remote server	Confirm FastAPI readiness and check whether the backend process is still alive.
Qdrant storage already accessed	Stop backend and other clients using the same local storage; retry without deleting data.
Collection missing or empty	Prepare the intended corpus in a fresh database; verify the collection name.
Relevance gate startup requires a threshold	Supply a previously calibrated threshold for the same corpus, or disable the gate until calibration.
Missing GROQ_API_KEY	Configure the real secret for live use; use only non-secret mock keys for isolated CI.
Authentication error (401)	Check the backend and client use the same key.
Too many requests (429)	Wait for the window or adjust the controlled local setting; restore normal limits afterward.
Cache MISS on repeated query	Check effective query parameters, TTL, cache eligibility and whether the backend restarted.
First startup too slow	Inspect model downloads and logs; allow extra time using the startup timeout parameter.
Deployment verification record
- Native launcher starts both applications and verifies backend/frontend availability.
- Duplicate startup was correctly rejected while the backend port was occupied.
- Existing embedded Qdrant collection passed validation with all 30 sources and 744 points.
- Cold and cached API requests returned answered; the repeated request was a cache HIT.
- The tested out-of-domain question returned insufficient_evidence.
- Existing benchmark corpus was preserved instead of being re-ingested.
The current checkout and existing local database were verified. A complete fresh-machine installation and re-ingestion were not independently executed during this deployment validation. The fresh setup commands were derived from the confirmed configuration and CLI interfaces. Public hosting and automated deployment remain outside the scope of this native release