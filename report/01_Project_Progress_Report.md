# ThermoVision AI — Project Progress Report

**Project:** Thermal Infrared (IR) to RGB Image Translation using Generative AI  
**Hardware:** NVIDIA GeForce RTX 3050 6GB Laptop GPU | Python 3.10 | PyTorch 2.1.2 (CUDA 11.8)  
**Report Date:** July 3, 2026  
**Status:** ✅ Training Complete | ✅ Backend Live | ✅ Frontend Live | ⚠️ Output Quality Under Review

---

## 1. Project Overview

ThermoVision AI is an end-to-end deep learning system that translates thermal infrared (IR) images into photorealistic RGB color images. This is achieved by combining three powerful AI technologies:

| Technology | Role |
|---|---|
| **Stable Diffusion v1.5** | Base generative model (RGB image synthesis) |
| **ControlNet** | Structural conditioning — forces the output to match the IR scene layout |
| **LoRA (Low-Rank Adaptation)** | Lightweight fine-tuning of UNet for thermal→RGB domain shift |

The system's core goal: given a thermal camera image (grayscale heat map), produce the equivalent photorealistic RGB photograph that a standard camera would have captured of the same scene.

---

## 2. Project Architecture

```
D:\Thermal_Project\
├── backend/                    ← FastAPI REST API server
│   ├── main.py                 ← App entrypoint, CORS, startup
│   ├── config.py               ← Central settings (host, port, paths, model config)
│   ├── pipeline/
│   │   ├── loader.py           ← Loads SD + ControlNet + LoRA once at startup
│   │   └── inference.py        ← Handles image generation requests
│   ├── routes/
│   │   ├── generate.py         ← POST /api/generate endpoint
│   │   └── health.py           ← GET  /api/health endpoint
│   └── utils/
│       └── image_utils.py      ← Image preprocessing and postprocessing
│
├── frontend/                   ← Plain HTML/CSS/JS web interface
│   ├── index.html              ← Main UI page
│   ├── style.css               ← Styling
│   └── app.js                  ← API calls, drag-and-drop, progress UI
│
├── scripts/
│   ├── train.py                ← Full training script (ControlNet + LoRA)
│   ├── optimized_inference.py  ← Memory-safe standalone inference tool
│   ├── monitor_training.py     ← Real-time training progress monitor
│   └── verify_setup.py         ← Environment and dependency verification
│
├── dataset/
│   ├── train/ir/               ← 4,146 thermal IR training images
│   ├── train/vis/              ← 4,146 paired RGB training images
│   └── validation/             ← 108 validation files
│
├── checkpoints/
│   ├── controlnet/             ← ControlNet weights (1.38 GB safetensors)
│   ├── lora/                   ← LoRA adapter weights (25.9 MB)
│   └── final_model/
│       ├── controlnet/         ← Final ControlNet checkpoint (1.35 GB)
│       └── lora/               ← Final LoRA checkpoint (25.9 MB, PEFT 0.11.1)
│
├── stable-diffusion-v1-5/      ← SD v1.5 base model (config only locally)
├── outputs/inference/          ← Generated RGB images saved here
├── logs/                       ← Server and training logs
└── requirements.txt            ← Full dependency list
```

---

## 3. What Has Been Completed

### Phase 1: Environment & Infrastructure Setup ✅

- **Python virtual environment** created at `D:\Thermal_Project\venv\`
- **PyTorch 2.1.2 with CUDA 11.8** installed and confirmed working on the RTX 3050
- **All dependencies installed** from `requirements.txt`:
  - `diffusers==0.27.2` (Stable Diffusion pipeline)
  - `transformers==4.40.1` (CLIP text encoder)
  - `accelerate==0.30.1` (mixed-precision training)
  - `peft==0.10.0` (LoRA fine-tuning)
  - `xformers` (memory-efficient attention, confirmed available)
  - `safetensors`, `Pillow`, `opencv-python`, `tensorboard`, and 20+ others
- **SSL certificate bug** on Windows fixed (broken `SSL_CERT_FILE` env variable cleared at startup)

### Phase 2: Dataset Preparation ✅

- **4,146 paired thermal-RGB image pairs** collected for training:
  - `dataset/train/ir/`  → 4,146 thermal IR images
  - `dataset/train/vis/` → 4,146 paired RGB images (same filenames)
- **108 validation files** prepared in `dataset/validation/`
- **Synchronized augmentation pipeline** implemented in `train.py`:
  - Random horizontal flip (50% probability, applied identically to IR and RGB)
  - Random cropping (same crop coordinates for both modalities)
  - Image resizing to 512×512 (SD v1.5 native resolution)
- Image normalization: ControlNet input `[0, 1]`, UNet target `[-1, 1]`

### Phase 3: Model Architecture Design ✅

The training pipeline uses a three-component frozen/trainable configuration:

| Component | Status | Why |
|---|---|---|
| VAE (Encoder/Decoder) | **Frozen** | Pre-trained image compression is domain-agnostic |
| CLIP Text Encoder | **Frozen** | Language understanding doesn't need retraining |
| UNet | **LoRA only** (trainable) | Efficient domain adaptation (~26M params trained vs ~860M total) |
| ControlNet | **Fully trainable** | Must learn thermal → structural conditioning |

**LoRA Configuration:**
- Rank: `r=16`, Alpha: `α=32`
- Target modules: `to_k`, `to_q`, `to_v`, `to_out.0`, `proj_in`, `proj_out`, `ff.net.0.proj`, `ff.net.2`
- Dropout: 0.1
- Final adapter size: **25.9 MB** (vs ~3.4 GB for full UNet)

### Phase 4: Training Script — `scripts/train.py` ✅

A complete, production-quality training script was built with:

**Optimizer:** AdamW with dual learning rates
- UNet LoRA: `LR = 5e-6`
- ControlNet: `LR = 2.5e-6` (half of LoRA — more conservative for structural learning)

**Loss Function:** Min-SNR-5 weighted MSE loss
- Standard MSE gives equal weight to all noise timesteps, including very noisy (useless) ones
- Min-SNR-5 weighting focuses gradients on informative middle timesteps → **sharper outputs**

**Learning Rate Scheduler:** `constant_with_warmup`
- 5% of total steps are warmup (ramps LR from 0 to target)
- Holds constant thereafter (avoids cosine decay reaching zero — a common mistake)

**Training Hyperparameters:**
```
Epochs:                20
Batch size:             1 (constrained by 6GB VRAM)
Gradient accumulation:  4 steps (effective batch = 4)
Image size:           512 × 512
Mixed precision:       fp16
Gradient checkpointing: Enabled (critical for 6GB VRAM)
xFormers:             Enabled (saves ~30% VRAM during training)
Save frequency:        Every 2 epochs
```

**Total training steps:** ~20,730 steps (4,146 images × 20 epochs ÷ 4 grad accum)

### Phase 5: Model Training — Completed ✅

- **ControlNet fine-tuned** on 4,146 thermal-RGB pairs
- **LoRA adapter trained** for UNet domain adaptation
- **Checkpoints saved** to:
  - `checkpoints/final_model/controlnet/` (1.35 GB, `diffusion_pytorch_model.safetensors`)
  - `checkpoints/final_model/lora/` (25.9 MB, `adapter_model.safetensors`, PEFT v0.11.1 format)
- TensorBoard logs saved to `logs/training/`

### Phase 6: FastAPI Backend — Live ✅

A full production-grade REST API backend was built at `backend/`:

**Server Configuration:**
- Host: `0.0.0.0:5000`
- Framework: FastAPI + Uvicorn (1 worker — GPU not thread-safe)
- CORS configured to allow `localhost:3000`, `localhost:5173`, and `file://` origins

**API Endpoints:**
| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Server info JSON |
| `/api/health` | GET | Pipeline readiness status |
| `/api/generate` | POST | Upload thermal → receive RGB |
| `/docs` | GET | Swagger interactive UI |
| `/outputs/<file>` | GET | Access saved output images |

**Pipeline Loading Strategy:**
- AI pipeline loads in a **background thread** at startup — server accepts health requests immediately
- `/api/health` returns `"status": "loading"` until model is ready (~60-90 seconds)
- `/api/generate` returns `503 Service Unavailable` while loading

**Memory Optimizations in Production:**
- `fp16` (float16) inference
- xFormers memory-efficient attention
- Attention slicing (size=1)

**Response Headers for every generation:**
- `X-Generation-Seed`, `X-Inference-Steps`, `X-Guidance-Scale`, `X-Elapsed-Seconds`, `X-Request-ID`

**Auto-Best Mode:** The API supports running N candidate seeds and returning the sharpest result (measured by Laplacian variance), at the cost of N× inference time.

### Phase 7: Frontend Web Interface — Live ✅

A polished single-page web application built at `frontend/`:

**Features:**
- Drag-and-drop thermal image upload
- Real-time API health-check polling (every 30 seconds)
- Configurable generation parameters (guidance scale, steps, ControlNet scale, seed)
- Before/After comparison slider on results
- Image lightbox for full-size viewing
- Toast notifications for errors and successes
- "API Online/Offline" status indicator
- Maximum upload size: 50 MB
- Supported formats: PNG, JPEG, BMP, TIFF, WebP

### Phase 8: Memory-Safe Inference Script — `scripts/optimized_inference.py` ✅

A standalone CLI tool for safe testing without the backend server:

**Features:**
- Full system diagnosis (GPU, VRAM, checkpoint status, dataset count)
- All 6GB-VRAM memory optimizations applied (fp16, xFormers, attention slicing, VAE tiling, VAE slicing)
- Live VRAM monitoring before/during/after inference
- OOM error handler with actionable fix instructions
- Output saved directly to `outputs/inference/`

**Usage:**
```powershell
# Diagnosis only
python scripts\optimized_inference.py --diagnose-only

# Safe inference
python scripts\optimized_inference.py --image dataset\validation\image.jpg --steps 30 --size 512
```

### Phase 9: Full System Integration ✅

The three layers — frontend, backend, model — are connected and tested:

```
Browser (localhost:3000) → HTTP POST → FastAPI (localhost:5000) → SD Pipeline → PNG Response
```

**Confirmed working:**
- Backend starts, loads pipeline, returns health ✅
- Frontend polls health and shows "API Online" ✅
- Generation endpoint returns 200 OK with PNG binary ✅
- Output images saved to `outputs/inference/` ✅
- Inference time: ~36 seconds per image on RTX 3050 (30 steps, 512×512) ✅

---

## 4. Current Diagnosis Results (Automated)

From running `scripts/optimized_inference.py --diagnose-only` on July 3, 2026:

```
GPU     : NVIDIA GeForce RTX 3050 6GB Laptop GPU
VRAM    : 6.0 GB
Compute : 8.6 (Ampere architecture)
PyTorch : 2.1.2+cu118
xFormers: ✔ Available (saves ~30% VRAM)

ControlNet (final): ✔  checkpoints/final_model/controlnet (1.35 GB)
LoRA adapter      : ✔  checkpoints/final_model/lora (25.9 MB)
SD v1.5 base      : ✗  Not found locally → downloads from HuggingFace

Train IR   : 4,146 images
Train RGB  : 4,146 images
Validation : 108 files

All components: ✔ Present — check training epochs/quality for output issues
```

---

## 5. Key Technical Decisions Made

| Decision | Choice | Rationale |
|---|---|---|
| Base model | SD v1.5 | Lightweight enough for 6GB VRAM, well-supported by ControlNet |
| Conditioning type | Thermal IR passed directly | No Canny edge conversion — preserve thermal intensity gradients |
| Training precision | fp16 | Mandatory for 6GB — fp32 causes OOM |
| LoRA rank | r=16 | Balance between expressiveness and memory |
| Loss function | Min-SNR-5 weighted MSE | Sharper outputs vs plain MSE |
| LR scheduler | constant_with_warmup | Avoids cosine decay reaching zero in late epochs |
| Batch size | 1 + 4 gradient accumulation | Only viable configuration for 6GB VRAM |
| Workers | 0 | Windows DataLoader multiprocessing incompatibility |
| Inference scheduler | UniPCMultistep | Faster convergence per step vs DDPM (30 steps ≈ 50 DDPM steps) |

---

## 6. Files Summary

| File | Size | Description |
|---|---|---|
| `backend/main.py` | 7.5 KB | FastAPI entry point |
| `backend/config.py` | 4.3 KB | All project settings |
| `backend/pipeline/loader.py` | 13.5 KB | Pipeline loading with fallbacks |
| `backend/pipeline/inference.py` | 6.6 KB | Image generation logic |
| `backend/routes/generate.py` | 7.4 KB | POST /api/generate route |
| `frontend/index.html` | 25.7 KB | Web UI |
| `frontend/app.js` | 23.9 KB | Frontend JS logic |
| `frontend/style.css` | 31.5 KB | UI styling |
| `scripts/train.py` | 26.8 KB | Full training script |
| `scripts/optimized_inference.py` | ~14 KB | Memory-safe inference CLI |
| `checkpoints/final_model/controlnet/` | 1.35 GB | Trained ControlNet weights |
| `checkpoints/final_model/lora/` | 25.9 MB | Trained LoRA adapter |

---

## 7. How to Run the Full System

### Start Backend (Terminal 1)
```powershell
cd D:\Thermal_Project
venv\Scripts\activate
python -m backend.main
# Server available at http://localhost:5000
# Wait ~60-90s for model to load
```

### Start Frontend (Terminal 2)
```powershell
cd D:\Thermal_Project\frontend
python -m http.server 3000
# Open browser at http://localhost:3000
```

### Test Inference Directly (Optional)
```powershell
cd D:\Thermal_Project
venv\Scripts\activate
python scripts\optimized_inference.py --image dataset\validation\<image.jpg> --steps 30
```

---

## 8. Recommended Next Steps

1. **Retrain with more epochs** (30–50) to improve output color accuracy
2. **Download SD v1.5 weights locally** to eliminate HuggingFace download on each restart
3. **Collect more diverse data** (different weather, times of day, environments)
4. **Add SSIM/PSNR validation** metrics during training for quantitative tracking
5. **Implement prompt conditioning** on scene type (urban/rural/indoor) for better domain control
