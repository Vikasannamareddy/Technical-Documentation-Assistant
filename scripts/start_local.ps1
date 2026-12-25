param(
    [ValidateRange(10,600)]
    [int]$StartupTimeoutSeconds=120
)
$ErrorActionPreference="Stop"
$Root=Split-Path -Parent $PSScriptRoot
$Python=Join-Path $Root ".venv\Scripts\python.exe"
$BackendPort=8000
$FrontendPort=8501
$BackendUrl="http://127.0.0.1:$BackendPort"
$FrontendUrl="http://127.0.0.1:$FrontendPort"
function Test-PortAvailable {
    param([int]$Port)
    $Listener=[System.Net.Sockets.TcpListener]::new(
        [System.Net.IPAddress]::Loopback,
        $Port
    )
    try {
        $Listener.Start()
        return $true
    }
    catch {
        return $false
    }
    finally {
        $Listener.Stop()
    }
}
function Wait-ForHTTP {
    param(
        [string]$Url,
        [System.Diagnostics.Process]$Process,
        [int]$TimeoutSeconds
    )
    $Deadline=(Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $Deadline) {
        $Process.Refresh()
        if ($Process.HasExited) {
            throw "Process exited before readiness check: $Url"
        }
        try {
            $Response=Invoke-WebRequest `
                -Uri $Url `
                -UseBasicParsing `
                -TimeoutSec 3 `
                -ErrorAction Stop
            if ($Response.StatusCode -eq 200) {
                return
            }
        }
        catch {
            Start-Sleep -Seconds 2
        }
    }
    throw "Startup readiness timeout: $Url"
}
Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "TECHNICAL DOCUMENTATION ASSISTANT" -ForegroundColor Cyan
Write-Host "NATIVE APPLICATION STARTUP" -ForegroundColor Cyan
Write-Host "==================================================" -ForegroundColor Cyan
if (-not (Test-Path $Python)) {
    throw "Virtual environment not found: $Python"
}
if (-not (Test-Path (Join-Path $Root "app\main.py"))) {
    throw "FastAPI application not found"
}
if (-not (Test-Path (Join-Path $Root "frontend\app.py"))) {
    throw "Streamlit application not found"
}
if (-not (Test-PortAvailable -Port $BackendPort)) {
    throw "Backend port $BackendPort is already in use"
}
if (-not (Test-PortAvailable -Port $FrontendPort)) {
    throw "Frontend port $FrontendPort is already in use"
}
if (-not (Test-Path (Join-Path $Root ".env"))) {
    Write-Warning ".env not found. Ensure required environment variables are configured."
}
Write-Host "Virtual environment verified" -ForegroundColor Green
Write-Host "Application files verified" -ForegroundColor Green
Write-Host "Backend and frontend ports available" -ForegroundColor Green
Write-Host "Checking Python dependencies..."
& $Python -m pip check
if ($LASTEXITCODE -ne 0) {
    throw "Dependency consistency check failed"
}
$Backend=$null
$Frontend=$null
try {
    Write-Host "Starting FastAPI backend..." -ForegroundColor Yellow
    $Backend=Start-Process `
        -FilePath $Python `
        -ArgumentList @(
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "$BackendPort",
            "--workers",
            "1"
        ) `
        -WorkingDirectory $Root `
        -PassThru
    Write-Host "Backend process ID: $($Backend.Id)"
    Write-Host "Waiting for RAG service readiness..."
    Wait-ForHTTP `
        -Url "$BackendUrl/ready" `
        -Process $Backend `
        -TimeoutSeconds $StartupTimeoutSeconds
    Write-Host "Backend is ready" -ForegroundColor Green
    Write-Host "Starting Streamlit frontend..." -ForegroundColor Yellow
    $Frontend=Start-Process `
        -FilePath $Python `
        -ArgumentList @(
            "-m",
            "streamlit",
            "run",
            "frontend/app.py",
            "--server.address",
            "127.0.0.1",
            "--server.port",
            "$FrontendPort",
            "--server.headless",
            "true"
        ) `
        -WorkingDirectory $Root `
        -PassThru
    Write-Host "Frontend process ID: $($Frontend.Id)"
    Wait-ForHTTP `
        -Url $FrontendUrl `
        -Process $Frontend `
        -TimeoutSeconds $StartupTimeoutSeconds
    Write-Host "Frontend is ready" -ForegroundColor Green
    Write-Host ""
    Write-Host "==================================================" -ForegroundColor Green
    Write-Host "APPLICATION STARTED SUCCESSFULLY" -ForegroundColor Green
    Write-Host "==================================================" -ForegroundColor Green
    Write-Host "Frontend:  $FrontendUrl"
    Write-Host "API:       $BackendUrl"
    Write-Host "Swagger:   $BackendUrl/docs"
    Write-Host "Health:    $BackendUrl/health"
    Write-Host "Readiness: $BackendUrl/ready"
    Write-Host "Metrics:   $BackendUrl/metrics"
    Write-Host ""
    Write-Host "To stop the application, press Ctrl+C in each server window."
    Start-Process $FrontendUrl
}
catch {
    Write-Host "Application startup failed: $_" -ForegroundColor Red
    Write-Host "Inspect the server windows for detailed errors."
    if ($null -ne $Frontend) {
        Write-Host "Frontend process ID: $($Frontend.Id)"
    }
    if ($null -ne $Backend) {
        Write-Host "Backend process ID: $($Backend.Id)"
    }
    Write-Host "Stop any started servers using Ctrl+C in their windows."
    throw
}