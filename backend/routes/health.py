# =============================================================================
# backend/routes/health.py
# GET /api/health — Returns server + pipeline status.
# The frontend polls this every 8 seconds to show "API Online/Offline".
# =============================================================================

import platform
import time

import torch
from fastapi import APIRouter
from fastapi.responses import JSONResponse

from backend.pipeline.loader import is_pipeline_ready, get_pipeline_error

router = APIRouter()

# Record server start time
_start_time = time.time()


@router.get("/api/health")
async def health_check():
    """
    Health check endpoint polled by the frontend.

    Returns:
        200 OK  — pipeline is ready
        503     — pipeline still loading or failed
    """
    pipeline_ready = is_pipeline_ready()
    pipeline_error = get_pipeline_error()

    gpu_info = {}
    if torch.cuda.is_available():
        props       = torch.cuda.get_device_properties(0)
        vram_total  = props.total_memory / (1024**3)
        vram_used   = torch.cuda.memory_allocated(0) / (1024**3)
        gpu_info = {
            "name":       props.name,
            "vram_total": round(vram_total, 2),
            "vram_used":  round(vram_used, 2),
            "cuda":       torch.version.cuda,
        }

    payload = {
        "status":         "ok" if pipeline_ready else "loading",
        "pipeline_ready": pipeline_ready,
        "pipeline_error": pipeline_error,
        "uptime_sec":     round(time.time() - _start_time, 1),
        "device":         "cuda" if torch.cuda.is_available() else "cpu",
        "gpu":            gpu_info,
        "python":         platform.python_version(),
        "platform":       platform.system(),
    }

    status_code = 200 if pipeline_ready else 503
    return JSONResponse(content=payload, status_code=status_code)
