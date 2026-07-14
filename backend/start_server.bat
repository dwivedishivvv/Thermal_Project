@echo off
:: =============================================================================
:: start_server.bat — One-click backend server launcher
:: Run from the Thermal_Project root directory.
:: =============================================================================

setlocal
title ThermoVision AI — Backend Server

echo.
echo ============================================================
echo  ThermoVision AI — Backend Server
echo  FastAPI + Stable Diffusion v1.5 + ControlNet + LoRA
echo ============================================================
echo.

:: ── Activate virtual environment ─────────────────────────────────────────────
if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found.
    echo         Run setup_env.bat first to create it.
    pause
    exit /b 1
)

call venv\Scripts\activate.bat
echo [OK] Virtual environment activated.

:: ── Install backend dependencies if not already installed ────────────────────
echo [INFO] Checking backend dependencies...
pip install -q fastapi==0.111.0 uvicorn[standard]==0.29.0 python-multipart==0.0.9 aiofiles==23.2.1
echo [OK] Backend dependencies ready.
echo.

:: ── Launch server ─────────────────────────────────────────────────────────────
echo [INFO] Starting FastAPI server on http://localhost:5000
echo [INFO] Swagger docs: http://localhost:5000/docs
echo [INFO] Health check: http://localhost:5000/api/health
echo.
echo [INFO] The AI pipeline will load in the background (~30-90 seconds).
echo        Watch for "Pipeline fully loaded" in the log below.
echo.
echo  Press Ctrl+C to stop the server.
echo ============================================================
echo.

:: Run from project root so imports work correctly
python -m uvicorn backend.main:app --host 0.0.0.0 --port 5000 --workers 1 --log-level info

pause
