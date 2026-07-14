# Backend — ThermoVision AI

FastAPI backend that connects the frontend with the Stable Diffusion v1.5 + ControlNet + LoRA pipeline.

## Folder Structure

```
backend/
├── main.py                     # FastAPI app entry point
├── config.py                   # All settings (no hardcoded values)
├── __init__.py
├── pipeline/
│   ├── loader.py               # Load SD + ControlNet + LoRA once at startup
│   ├── inference.py            # Run generation
│   └── __init__.py
├── routes/
│   ├── generate.py             # POST /api/generate
│   ├── health.py               # GET  /api/health
│   └── __init__.py
├── utils/
│   ├── image_utils.py          # Image pre/post-processing
│   └── __init__.py
├── requirements_backend.txt    # FastAPI + uvicorn deps
└── start_server.bat            # One-click server launcher
```

## API Endpoints

| Method | Endpoint         | Description                        |
|--------|------------------|------------------------------------|
| GET    | `/`              | Server info                        |
| GET    | `/api/health`    | Pipeline status (polled by UI)     |
| POST   | `/api/generate`  | Upload IR image → get RGB image    |
| GET    | `/docs`          | Swagger interactive API docs       |
| GET    | `/outputs/<file>`| Access saved output images         |

## POST /api/generate — Parameters

| Field             | Type   | Default | Description              |
|-------------------|--------|---------|--------------------------|
| `image`           | File   | —       | Thermal IR image (required) |
| `guidance_scale`  | float  | 7.5     | CFG guidance             |
| `num_steps`       | int    | 30      | Diffusion steps          |
| `controlnet_scale`| float  | 1.0     | ControlNet strength      |
| `seed`            | int    | -1      | -1 = random              |

## How to Start

```bat
# From Thermal_Project root directory:
backend\start_server.bat
```

OR manually:
```powershell
venv\Scripts\activate
python -m uvicorn backend.main:app --host 0.0.0.0 --port 5000 --workers 1
```

## Pipeline Loading Flow

1. Server starts instantly → accepts `/api/health` requests
2. Pipeline loads in background thread (30–90 seconds for GPU)
3. `/api/health` returns `"status": "loading"` until ready
4. Once ready → `"status": "ok"` → frontend shows "API Online"
5. `/api/generate` returns 503 while loading, works normally after

## Response Headers

The `/api/generate` endpoint returns these custom headers:

| Header                | Value                         |
|-----------------------|-------------------------------|
| `X-Generation-Seed`   | Actual seed used              |
| `X-Inference-Steps`   | Steps used                    |
| `X-Guidance-Scale`    | Guidance scale used           |
| `X-Elapsed-Seconds`   | Total inference time          |
| `X-Request-ID`        | Unique request timestamp ID   |
