# =============================================================================
# backend/main.py
# FastAPI application entry point.
#
# Responsibilities:
#   - Create FastAPI app with metadata
#   - Register CORS middleware (allows frontend to call this server)
#   - Mount all API routes
#   - Load AI pipeline asynchronously on startup (background thread)
#   - Serve static files from outputs/ for browser access (optional)
# =============================================================================

import asyncio
import logging
import os
import sys
import threading
from pathlib import Path

# ── Fix broken SSL_CERT_FILE environment variable (common on Windows) ─────────
# Some conda/pip installations set SSL_CERT_FILE to a file that no longer exists.
# This causes httpx (used by HuggingFace hub) to crash with FileNotFoundError.
for _ssl_var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
    _val = os.environ.get(_ssl_var, "")
    if _val and not Path(_val).exists():
        logging.getLogger(__name__).warning(
            f"[Startup] {_ssl_var}='{_val}' does not exist — clearing it."
        )
        del os.environ[_ssl_var]


import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

# ── Add project root to sys.path so imports work ─────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import HOST, PORT, RELOAD, LOG_LEVEL, CORS_ORIGINS, OUTPUTS_DIR
from backend.routes.generate import router as generate_router
from backend.routes.health   import router as health_router

# ── Logging Setup ─────────────────────────────────────────────────────────────
import io
# Force stdout to UTF-8 so Unicode chars don't crash on Windows (cp1252)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            str(PROJECT_ROOT / "logs" / "server.log"),
            encoding="utf-8"
        ),
    ],
)
logger = logging.getLogger(__name__)

# ── FastAPI App ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="ThermoVision AI — Backend API",
    description=(
        "Thermal Infrared → RGB image translation using "
        "Stable Diffusion v1.5 + ControlNet + LoRA fine-tuning."
    ),
    version="1.0.0",
    docs_url="/docs",          # Swagger UI at http://localhost:5000/docs
    redoc_url="/redoc",        # ReDoc at http://localhost:5000/redoc
)

# ── CORS Middleware ────────────────────────────────────────────────────────────
# CRITICAL: This allows the browser frontend (file:// or localhost:3000)
# to send requests to this server. Without this, the browser blocks all requests.
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=[
        "X-Generation-Seed",
        "X-Inference-Steps",
        "X-Guidance-Scale",
        "X-Elapsed-Seconds",
        "X-Request-ID",
    ],
)

# ── Register Routes ───────────────────────────────────────────────────────────
app.include_router(health_router)
app.include_router(generate_router)

# ── Serve Generated Output Images as Static Files (optional) ─────────────────
# Access via: http://localhost:5000/outputs/<filename>
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")

# ── Root endpoint ─────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    return {
        "app":      "ThermoVision AI",
        "version":  "1.0.0",
        "docs":     "/docs",
        "health":   "/api/health",
        "generate": "POST /api/generate",
    }

# ── Global Error Handler ──────────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )

# ── Startup: Load Pipeline in Background Thread ───────────────────────────────
# We load the AI pipeline in a background thread so the server starts instantly
# and begins accepting /api/health requests immediately.
# The /api/generate endpoint will return 503 until loading is complete.

def _load_pipeline_thread():
    """Background thread that loads the AI pipeline."""
    try:
        logger.info("Background thread: Starting AI pipeline load...")
        from backend.pipeline.loader import load_pipeline
        load_pipeline()
    except Exception as e:
        logger.error(f"Background thread: Pipeline load failed: {e}", exc_info=True)


@app.on_event("startup")
async def startup_event():
    """Called once when the FastAPI server starts."""
    logger.info("=" * 65)
    logger.info("  ThermoVision AI — Backend Server Starting")
    logger.info(f"  Host    : http://{HOST}:{PORT}")
    logger.info(f"  Docs    : http://localhost:{PORT}/docs")
    logger.info(f"  Health  : http://localhost:{PORT}/api/health")
    logger.info(f"  Generate: POST http://localhost:{PORT}/api/generate")
    logger.info("=" * 65)

    # Start pipeline loading in background (non-blocking)
    thread = threading.Thread(target=_load_pipeline_thread, daemon=True, name="pipeline-loader")
    thread.start()
    logger.info("AI pipeline loading started in background thread.")
    logger.info("Server is accepting requests. Use /api/health to check readiness.")


@app.on_event("shutdown")
async def shutdown_event():
    logger.info("ThermoVision AI server shutting down.")


# ── Entry Point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "backend.main:app",
        host=HOST,
        port=PORT,
        reload=RELOAD,
        log_level=LOG_LEVEL,
        workers=1,           # IMPORTANT: 1 worker only — GPU pipeline is not thread-safe
    )
