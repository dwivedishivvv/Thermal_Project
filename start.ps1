# =============================================================================
# start.ps1  --  ThermoVision AI  --  One-command launcher
# =============================================================================
# Usage:  Right-click -> "Run with PowerShell"
#   OR in a terminal:  powershell -ExecutionPolicy Bypass -File start.ps1
#
# What this does:
#   1. Verifies the project venv
#   2. Starts the FastAPI backend on :5000 (loads the AI model in background)
#   3. Serves frontend/ over HTTP on :3000
#   4. Waits until /api/health reports the AI model is READY
#   5. Opens http://localhost:3000 in your default browser
#
# The frontend is served over HTTP (not opened as a file://) because
# backend/config.py CORS_ORIGINS whitelists http://localhost:3000. Opening the
# HTML directly gives the page an "null" origin, which only works by way of the
# permissive "*" dev entry in that same list.
# =============================================================================

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host ""
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host "   ThermoVision AI  --  Starting..." -ForegroundColor Cyan
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host ""

# -- Paths / ports -------------------------------------------------------------
$VenvPython   = Join-Path $ProjectRoot "venv\Scripts\python.exe"
$MainPy       = Join-Path $ProjectRoot "backend\main.py"
$FrontendDir  = Join-Path $ProjectRoot "frontend"
$FrontendHtml = Join-Path $FrontendDir "index.html"

$BackendPort  = 5000
$FrontendPort = 3000
$BackendUrl   = "http://localhost:$BackendPort"
$FrontendUrl  = "http://localhost:$FrontendPort"
$HealthUrl    = "$BackendUrl/api/health"

# -- Verify prerequisites ------------------------------------------------------
if (-not (Test-Path $VenvPython)) {
    Write-Host "ERROR: venv not found at $VenvPython" -ForegroundColor Red
    Write-Host "  Run setup_env.bat first to create the virtual environment." -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}
if (-not (Test-Path $MainPy)) {
    Write-Host "ERROR: backend/main.py not found at $MainPy" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}
if (-not (Test-Path $FrontendHtml)) {
    Write-Host "ERROR: frontend/index.html not found at $FrontendHtml" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

# -- Free a port by stopping whatever is listening on it -----------------------
# NOTE: the loop variable must NOT be named $pid -- that is a read-only
# PowerShell automatic variable, and assigning to it throws a terminating error
# under $ErrorActionPreference = "Stop".
function Stop-ProcessOnPort {
    param([int]$Port)

    $listening = netstat -ano | Select-String ":$Port " | Select-String "LISTENING"
    if (-not $listening) { return }

    $procIds = ($listening | ForEach-Object { ($_ -split "\s+")[-1] } | Sort-Object -Unique)
    foreach ($procId in $procIds) {
        if ($procId -match '^\d+$' -and $procId -ne "0" -and [int]$procId -ne $PID) {
            Write-Host "  Stopping old process PID $procId on port $Port..." -ForegroundColor Yellow
            try { Stop-Process -Id ([int]$procId) -Force -ErrorAction SilentlyContinue } catch {}
        }
    }
    Start-Sleep -Seconds 1
}

Write-Host "Checking for existing processes on ports $BackendPort / $FrontendPort..." -ForegroundColor Gray
Stop-ProcessOnPort -Port $BackendPort
Stop-ProcessOnPort -Port $FrontendPort

# -- Start backend (FastAPI + AI model) ---------------------------------------
Write-Host ""
Write-Host "Starting AI backend server..." -ForegroundColor Green
Write-Host "  Python : $VenvPython" -ForegroundColor Gray
Write-Host "  Entry  : $MainPy" -ForegroundColor Gray
Write-Host "  URL    : $BackendUrl" -ForegroundColor Gray

$backendProcess = Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-ExecutionPolicy", "Bypass",
    "-Command",
    "& '$VenvPython' '$MainPy' ; Read-Host 'Backend stopped. Press Enter to close'"
) -PassThru
Write-Host "Backend process started (PID: $($backendProcess.Id))" -ForegroundColor Green

# -- Start frontend static server ---------------------------------------------
Write-Host ""
Write-Host "Starting frontend server..." -ForegroundColor Green
Write-Host "  Serving: $FrontendDir" -ForegroundColor Gray
Write-Host "  URL    : $FrontendUrl" -ForegroundColor Gray

$frontendProcess = Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-ExecutionPolicy", "Bypass",
    "-Command",
    "& '$VenvPython' -m http.server $FrontendPort --directory '$FrontendDir' ; Read-Host 'Frontend stopped. Press Enter to close'"
) -PassThru
Write-Host "Frontend process started (PID: $($frontendProcess.Id))" -ForegroundColor Green

# Confirm the frontend is actually serving before we rely on it
$frontendUp = $false
for ($i = 0; $i -lt 10; $i++) {
    Start-Sleep -Seconds 1
    try {
        $r = Invoke-WebRequest -Uri $FrontendUrl -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
        if ($r.StatusCode -eq 200) { $frontendUp = $true; break }
    } catch { }
}
if ($frontendUp) {
    Write-Host "Frontend is serving [OK]" -ForegroundColor Green
} else {
    Write-Host "WARNING: frontend server did not respond on $FrontendUrl" -ForegroundColor Yellow
    Write-Host "  Check the frontend window for errors." -ForegroundColor Gray
}

# -- Wait for the AI model to finish loading -----------------------------------
Write-Host ""
Write-Host "Waiting for AI model to load..." -ForegroundColor Yellow
Write-Host "(This takes 1-3 minutes on first run -- model loads into GPU)" -ForegroundColor Gray
Write-Host ""

$maxWaitSeconds = 300   # 5 minutes max
$pollInterval   = 5     # check every 5 seconds
$elapsed        = 0
$ready          = $false

while ($elapsed -lt $maxWaitSeconds) {
    Start-Sleep -Seconds $pollInterval
    $elapsed += $pollInterval

    try {
        # /api/health returns 503 while loading, so a non-200 raises here and is
        # handled as "still starting" rather than a failure.
        $response = Invoke-RestMethod -Uri $HealthUrl -Method Get -TimeoutSec 3 -ErrorAction Stop
        if ($response.pipeline_ready -eq $true -or $response.status -eq "ok") {
            Write-Host "AI model is READY!" -ForegroundColor Green
            $ready = $true
            break
        }
        Write-Host "  [$elapsed s] AI pipeline loading..." -ForegroundColor Yellow
    }
    catch {
        Write-Host "  [$elapsed s] Backend starting up..." -ForegroundColor Gray
    }
}

if (-not $ready) {
    Write-Host ""
    Write-Host "WARNING: Model did not confirm ready within ${maxWaitSeconds}s." -ForegroundColor Yellow
    Write-Host "  The backend may still be loading. Opening frontend anyway..." -ForegroundColor Yellow
    Write-Host "  Check the backend window for progress." -ForegroundColor Gray
}

# -- Open the frontend ---------------------------------------------------------
Write-Host ""
Write-Host "Opening frontend..." -ForegroundColor Cyan
Start-Process $FrontendUrl
Write-Host "  Frontend opened: $FrontendUrl" -ForegroundColor Green

Write-Host ""
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host "  ThermoVision AI is running!" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Frontend    : $FrontendUrl" -ForegroundColor White
Write-Host "  Backend API : $BackendUrl" -ForegroundColor White
Write-Host "  API Docs    : $BackendUrl/docs" -ForegroundColor White
Write-Host "  Health      : $HealthUrl" -ForegroundColor White
Write-Host ""
Write-Host "  To stop: close the backend + frontend windows," -ForegroundColor Gray
Write-Host "           or re-run start.ps1 (it frees both ports first)." -ForegroundColor Gray
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host ""
