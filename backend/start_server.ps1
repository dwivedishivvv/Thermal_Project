# =============================================================================
# start_server.ps1 — PowerShell server launcher (use this on Windows)
# Run from D:\Thermal_Project directory:
#   powershell -ExecutionPolicy Bypass -File backend\start_server.ps1
# =============================================================================

$Host.UI.RawUI.WindowTitle = "ThermoVision AI — Backend Server"

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  ThermoVision AI — Backend Server" -ForegroundColor White
Write-Host "  FastAPI + Stable Diffusion v1.5 + ControlNet + LoRA" -ForegroundColor Gray
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# ── Activate virtual environment ─────────────────────────────────────────────
$venvPath = ".\venv\Scripts\Activate.ps1"
if (-not (Test-Path $venvPath)) {
    Write-Host "[ERROR] Virtual environment not found at: $venvPath" -ForegroundColor Red
    Write-Host "        Run setup_env.bat first." -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host "[INFO] Activating virtual environment..." -ForegroundColor Yellow
& $venvPath
Write-Host "[OK] Virtual environment activated." -ForegroundColor Green
Write-Host ""

# ── Check FastAPI installed ───────────────────────────────────────────────────
$fastapi_check = & python -c "import fastapi; print(fastapi.__version__)" 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "[INFO] Installing backend dependencies..." -ForegroundColor Yellow
    & pip install fastapi==0.111.0 "uvicorn[standard]==0.29.0" python-multipart==0.0.9 aiofiles==23.2.1 --quiet
}
Write-Host "[OK] FastAPI ready: $fastapi_check" -ForegroundColor Green
Write-Host ""

# ── Display startup info ──────────────────────────────────────────────────────
Write-Host "[INFO] Starting FastAPI server..." -ForegroundColor Yellow
Write-Host ""
Write-Host "  Server URL    : http://localhost:5000" -ForegroundColor Cyan
Write-Host "  Swagger Docs  : http://localhost:5000/docs" -ForegroundColor Cyan  
Write-Host "  Health Check  : http://localhost:5000/api/health" -ForegroundColor Cyan
Write-Host "  Generate API  : POST http://localhost:5000/api/generate" -ForegroundColor Cyan
Write-Host ""
Write-Host "  [!] The AI pipeline loads in background (~30-90 seconds)" -ForegroundColor Yellow
Write-Host "      Watch for 'Pipeline fully loaded' in the log below." -ForegroundColor Yellow
Write-Host ""
Write-Host "  Press Ctrl+C to stop the server." -ForegroundColor Gray
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# ── Start uvicorn (foreground — do NOT background this) ──────────────────────
# workers=1 is REQUIRED — GPU pipeline is not safe to share across workers
python -m uvicorn backend.main:app --host 0.0.0.0 --port 5000 --workers 1 --log-level info
