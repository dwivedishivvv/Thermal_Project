# =============================================================================
# start.ps1  --  ThermoVision AI  --  One-command launcher
# =============================================================================
# Usage:  Right-click -> "Run with PowerShell"
#   OR in a terminal:  powershell -ExecutionPolicy Bypass -File start.ps1
#
# What this does:
#   1. Activates the project venv
#   2. Starts the FastAPI backend (loads AI model in background)
#   3. Waits until /api/health reports the AI model is READY
#   4. Opens index.html in your default browser
# =============================================================================

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host ""
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host "   ThermoVision AI  --  Starting..." -ForegroundColor Cyan
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host ""

# ── Paths ─────────────────────────────────────────────────────────────────────
$VenvPython  = Join-Path $ProjectRoot "venv\Scripts\python.exe"
$MainPy      = Join-Path $ProjectRoot "backend\main.py"
$FrontendHtml= Join-Path $ProjectRoot "frontend\index.html"
$HealthUrl   = "http://localhost:5000/api/health"
$BackendUrl  = "http://localhost:5000"

# ── Verify venv exists ────────────────────────────────────────────────────────
if (-not (Test-Path $VenvPython)) {
    Write-Host "ERROR: venv not found at $VenvPython" -ForegroundColor Red
    Write-Host "  Run setup_env.bat first to create the virtual environment." -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}

# ── Verify backend entry point exists ─────────────────────────────────────────
if (-not (Test-Path $MainPy)) {
    Write-Host "ERROR: backend/main.py not found at $MainPy" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

# ── Kill any existing backend process on port 5000 ───────────────────────────
Write-Host "Checking for existing processes on port 5000..." -ForegroundColor Gray
$existing = netstat -ano | Select-String ":5000 " | Select-String "LISTENING"
if ($existing) {
    $pids = ($existing | ForEach-Object {
        ($_ -split "\s+")[-1]
    } | Sort-Object -Unique)
    foreach ($pid in $pids) {
        if ($pid -match '^\d+$' -and $pid -ne "0") {
            Write-Host "  Stopping old process PID $pid on port 5000..." -ForegroundColor Yellow
            try { Stop-Process -Id $pid -Force -ErrorAction SilentlyContinue } catch {}
        }
    }
    Start-Sleep -Seconds 1
}

# ── Start backend server ──────────────────────────────────────────────────────
Write-Host "Starting AI backend server..." -ForegroundColor Green
Write-Host "  Python : $VenvPython" -ForegroundColor Gray
Write-Host "  Entry  : $MainPy" -ForegroundColor Gray
Write-Host "  URL    : $BackendUrl" -ForegroundColor Gray
Write-Host ""

# Launch backend in a new PowerShell window so it keeps running
$backendProcess = Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-ExecutionPolicy", "Bypass",
    "-Command",
    "& '$VenvPython' '$MainPy' ; Read-Host 'Backend stopped. Press Enter to close'"
) -PassThru

Write-Host "Backend process started (PID: $($backendProcess.Id))" -ForegroundColor Green
Write-Host ""

# ── Wait for AI model to load ─────────────────────────────────────────────────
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
        $response = Invoke-RestMethod -Uri $HealthUrl -Method Get -TimeoutSec 3 -ErrorAction Stop
        $status   = $response.status
        $isReady  = $response.pipeline_ready

        if ($isReady -eq $true -or $status -eq "ok") {
            Write-Host "AI model is READY!" -ForegroundColor Green
            $ready = $true
            break
        }
        elseif ($status -eq "loading") {
            Write-Host "  [$elapsed s] AI pipeline loading..." -ForegroundColor Yellow
        }
        else {
            Write-Host "  [$elapsed s] Status: $status" -ForegroundColor Yellow
        }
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

# ── Open frontend in browser ──────────────────────────────────────────────────
Write-Host ""
Write-Host "Opening frontend..." -ForegroundColor Cyan

if (Test-Path $FrontendHtml) {
    Start-Process $FrontendHtml
    Write-Host "  Frontend opened: $FrontendHtml" -ForegroundColor Green
} else {
    Write-Host "  WARNING: frontend/index.html not found at $FrontendHtml" -ForegroundColor Red
}

Write-Host ""
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host "  ThermoVision AI is running!" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Backend API : $BackendUrl" -ForegroundColor White
Write-Host "  API Docs    : $BackendUrl/docs" -ForegroundColor White
Write-Host "  Health      : $HealthUrl" -ForegroundColor White
Write-Host ""
Write-Host "  To stop: close the backend window OR press Ctrl+C in it." -ForegroundColor Gray
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host ""
