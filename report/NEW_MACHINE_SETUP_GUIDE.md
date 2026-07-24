# ThermoVision AI — Setting Up on a New Computer

This is the full, detailed walkthrough for taking this repo from "just cloned
from GitHub" to "fully running end-to-end pipeline" (frontend → FastAPI
backend → Stable Diffusion v1.5 + ControlNet + LoRA → generated RGB image).

An automated script that performs every step below is included at
[`report/setup_new_machine.ps1`](./setup_new_machine.ps1). Read this guide once
so you understand *why* each step exists (a few of them are non-obvious), then
either run the script or follow the steps manually.

---

## 0. Why a plain `git clone` is not enough

Three things stop the repo from "just running" after a normal clone:

1. **Large model weights are excluded from GitHub.** `.gitignore` deliberately
   excludes the base Stable Diffusion v1.5 weights (`stable-diffusion-v1-5/`),
   the Python virtual environment (`venv/`), the dataset, and a few large
   intermediate checkpoints — GitHub isn't meant to host multi-GB binaries.
2. **The trained weights that *are* tracked live in Git LFS, at a different
   path than the code expects.** `checkpoints/final_model/controlnet/` and
   `checkpoints/final_model/lora/` are committed via Git LFS (~1.4 GB), but
   `backend/config.py` loads the trained model from `final_model/` at the
   project root — which is git-ignored and won't exist after a clone. You
   must copy `checkpoints/final_model/` → `final_model/` yourself, or the
   backend silently falls back to an **untrained ControlNet with random
   weights** (output looks like noise) or a generic public ControlNet.
3. **Nothing is installed yet** — no venv, no PyTorch, no diffusers/transformers/
   FastAPI, etc.

---

## 1. Prerequisites (install these first)

| Tool | Why | Check |
|---|---|---|
| **Git** | clone the repo | `git --version` |
| **Git LFS** | pulls the real `.safetensors` weight files (without it you only get tiny pointer files) | `git lfs version` |
| **Python 3.10 or 3.11 (64-bit)** | matches the pinned dependency versions | `python --version` |
| **NVIDIA GPU + driver** (optional but strongly recommended) | inference works on CPU but takes minutes per image instead of seconds; this project was tuned for a 6 GB VRAM card (RTX 3050) | `nvidia-smi` |
| **~15 GB free disk** | SD v1.5 weights (~4-5 GB) + trained ControlNet/LoRA (~1.4 GB) + venv packages (~8 GB) | — |

Install Git LFS **before** cloning if possible: `git lfs install` (one-time,
per machine).

---

## 2. Clone the repository

```powershell
git lfs install
git clone https://github.com/dwivedishivvv/Thermal_Project.git
cd Thermal_Project
```

If you already cloned before installing Git LFS, the `.safetensors` files
will be small text pointer files (~130 bytes) instead of real weights. Fix it
with:

```powershell
git lfs install --local
git lfs pull
```

**Sanity check:** `checkpoints\final_model\controlnet\diffusion_pytorch_model.safetensors`
should be about **1.4 GB**. If it's a few hundred bytes, LFS didn't pull yet.

---

## 3. Run the automated setup script

```powershell
powershell -ExecutionPolicy Bypass -File report\setup_new_machine.ps1
```

This performs steps 4–10 below automatically and is safe to re-run (it skips
anything already done). Read on if you want to understand or do it by hand.

---

## 4. Create and activate the virtual environment

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
```

## 5. Install PyTorch (GPU build if you have an NVIDIA card)

```powershell
pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 torchaudio==2.1.2+cu118 `
    --index-url https://download.pytorch.org/whl/cu118
```

If the target machine has no NVIDIA GPU, install the CPU build instead
(`pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2`) — the app
still runs, just much slower. If the GPU's driver only supports a different
CUDA version, pick the matching wheel from
https://pytorch.org/get-started/locally/.

## 6. Install project + backend dependencies

```powershell
pip install -r requirements.txt
pip install -r backend\requirements_backend.txt
```

`requirements.txt` covers the ML stack (diffusers, transformers, accelerate,
peft, Pillow, opencv, etc.). `backend\requirements_backend.txt` adds FastAPI,
uvicorn, and file-upload support for the API server.

## 7. (Optional) Install xFormers

Saves ~30% VRAM during inference — recommended on small GPUs:

```powershell
pip install xformers==0.0.23.post1 --index-url https://download.pytorch.org/whl/cu118
```

Not required — the app just uses standard attention if this isn't installed
or fails (common on non-matching CUDA versions).

## 8. Put the trained weights where the code expects them

```powershell
# from the project root
xcopy checkpoints\final_model final_model\ /E /I /Y
```

Confirms the fix from section 0: the backend reads
`final_model\controlnet\` and `final_model\lora\`, which need to be
populated from the git-tracked `checkpoints\final_model\`.

## 9. Get the Stable Diffusion v1.5 base weights

The base model is not in git. You have two options:

**Option A — download locally (recommended, what the script does):**

```powershell
pip install "huggingface_hub[cli]"
huggingface-cli download stable-diffusion-v1-5/stable-diffusion-v1-5 `
    --local-dir stable-diffusion-v1-5 --local-dir-use-symlinks False
```

(`runwayml/stable-diffusion-v1-5`, the original repo id hardcoded as the
runtime fallback in `backend/pipeline/loader.py`, was removed from Hugging
Face by Runway — `stable-diffusion-v1-5/stable-diffusion-v1-5` is the
community mirror with identical weights. If that id ever moves again, search
Hugging Face for "stable-diffusion-v1-5" and update the repo id above.)

**Option B — let it stream from Hugging Face at runtime.** If you skip this
step entirely, `backend/pipeline/loader.py` detects that `stable-diffusion-v1-5/`
has no real weight files and automatically falls back to downloading from
Hugging Face when the server starts. This works but needs internet on every
first cold start and depends on that fallback repo id staying valid.

## 10. Verify everything

```powershell
python scripts\verify_setup.py
```

Checks Python version, all required packages, CUDA/GPU availability,
xFormers, and folder structure. Fix anything it flags before continuing.

---

## 11. Run the app

**Full stack (backend + frontend, opens your browser automatically):**

```powershell
.\start.ps1
```

This starts the FastAPI backend on `http://localhost:5000`, serves
`frontend/` on `http://localhost:3000`, waits for the model to finish
loading, then opens the UI.

**Backend only:**

```powershell
backend\start_server.ps1
```

- Server: `http://localhost:5000`
- Swagger docs: `http://localhost:5000/docs`
- Health check: `http://localhost:5000/api/health`

The pipeline loads in a background thread after the server starts
(30–90 seconds on GPU, much longer on CPU). `/api/health` returns
`"status": "loading"` until the model is ready, then `"status": "ok"`.
`/api/generate` returns HTTP 503 until then.

## 12. Confirm it's actually using the trained model (not a fallback)

Watch the backend server log on startup for one of these lines:

- `Loading local trained ControlNet: ...final_model\controlnet` — **correct**, using your trained weights.
- `HuggingFace ControlNet downloaded: lllyasviel/sd-controlnet-canny` — **wrong model**, step 8 above wasn't done correctly.
- `Falling back to randomly initialized ControlNet` — **untrained**, output will be noise; step 8 wasn't done and there's no internet either.

And for the base model:

- `Loading local SD v1.5: ...stable-diffusion-v1-5` — using the local copy from step 9.
- `Falling back to HuggingFace download: runwayml/stable-diffusion-v1-5` — streaming from the Hub because no local copy was found.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `.safetensors` files are ~130 bytes | Git LFS not installed before clone | `git lfs install --local && git lfs pull` |
| Output image looks like colored noise | Trained ControlNet not found, random weights used | Redo step 8 (`checkpoints\final_model` → `final_model`) |
| `CUDA available: False` on a machine with an NVIDIA GPU | CPU-only torch wheel installed, or driver/CUDA mismatch | Reinstall the `+cu118` torch build matching your driver |
| Backend hangs on startup downloading SD v1.5 | No local copy (step 9 skipped) + slow/no internet | Do step 9 (Option A) to cache it locally |
| `runwayml/stable-diffusion-v1-5` 404s | Runway removed that repo from Hugging Face | Use the mirror `stable-diffusion-v1-5/stable-diffusion-v1-5` (step 9) |
| Frontend shows "API Offline" | Backend not started, or CORS origin mismatch | Start backend first; serve frontend over `http://localhost:3000` (not `file://`) — see `start.ps1` comments |
| Out of VRAM on a small GPU | Attention slicing/xFormers not active | Confirm xFormers installed (step 7); `backend/pipeline/loader.py` already enables attention slicing automatically |
