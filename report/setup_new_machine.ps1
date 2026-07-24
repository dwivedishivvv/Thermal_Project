# =============================================================================
# report/setup_new_machine.ps1
# ThermoVision AI — Full setup script for a FRESH clone on a NEW computer.
#
# Run this ONCE, right after "git clone", from the project root:
#   powershell -ExecutionPolicy Bypass -File report\setup_new_machine.ps1
#
# What it does, in order:
#   1.  Checks prerequisites (git, git-lfs, python)
#   2.  Confirms it is being run from the project root
#   3.  Pulls real Git LFS weight files (clone alone only fetches pointer files)
#   4.  Creates + activates a Python virtual environment (venv/)
#   5.  Installs PyTorch matching the machine's GPU (CUDA) or CPU-only
#   6.  Installs project + backend dependencies (requirements*.txt)
#   7.  Installs xFormers (optional, GPU only)
#   8.  Fixes the trained-model path: copies checkpoints/final_model -> final_model
#       (backend/config.py reads from final_model/, but only checkpoints/final_model/
#        is tracked in git — see note in Step 8 below)
#   9.  Downloads the Stable Diffusion v1.5 base weights locally
#  10.  Runs scripts/verify_setup.py as a final sanity check
#  11.  Prints how to launch the app
#
# Safe to re-run: every step skips work that is already done.
# =============================================================================

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectRoot

function Step($n, $title) {
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "  [$n] $title" -ForegroundColor White
    Write-Host "============================================================" -ForegroundColor Cyan
}
function Ok($msg)   { Write-Host "  [OK]   $msg" -ForegroundColor Green }
function Info($msg) { Write-Host "  [INFO] $msg" -ForegroundColor Yellow }
function Warn($msg) { Write-Host "  [WARN] $msg" -ForegroundColor DarkYellow }
function Fail($msg) { Write-Host "  [FAIL] $msg" -ForegroundColor Red }

Write-Host ""
Write-Host "############################################################" -ForegroundColor Magenta
Write-Host "#  ThermoVision AI -- New Machine Setup                    #" -ForegroundColor Magenta
Write-Host "#  Stable Diffusion v1.5 + ControlNet + LoRA (Thermal->RGB)#" -ForegroundColor Magenta
Write-Host "############################################################" -ForegroundColor Magenta
Write-Host "  Project root: $ProjectRoot"

# =============================================================================
# STEP 1 — Prerequisite tools
# =============================================================================
Step 1 "Checking prerequisites (git, git-lfs, python)"

function Require-Command($cmd, $installHint) {
    $found = Get-Command $cmd -ErrorAction SilentlyContinue
    if (-not $found) {
        Fail "'$cmd' not found on PATH."
        Fail "  -> $installHint"
        exit 1
    }
    Ok "$cmd found: $($found.Source)"
}

Require-Command "git" "Install Git from https://git-scm.com/downloads"
Require-Command "git-lfs" "Install Git LFS from https://git-lfs.com/ then run 'git lfs install'"
Require-Command "python" "Install Python 3.10 or 3.11 (64-bit) from https://www.python.org/downloads/ and check 'Add to PATH' during install"

$pyVersion = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ($pyVersion -notmatch "^3\.(10|11)$") {
    Warn "Detected Python $pyVersion. This project was built/tested on Python 3.10 / 3.11."
    Warn "Newer or older versions may fail to install torch/diffusers with the pinned versions below."
} else {
    Ok "Python $pyVersion"
}

# =============================================================================
# STEP 2 — Confirm we're at the project root
# =============================================================================
Step 2 "Verifying project structure"

if (-not (Test-Path (Join-Path $ProjectRoot "requirements.txt")) -or
    -not (Test-Path (Join-Path $ProjectRoot "backend\main.py"))) {
    Fail "This does not look like the Thermal_Project root ($ProjectRoot)."
    Fail "Run this script from inside the cloned repo: report\setup_new_machine.ps1"
    exit 1
}
Ok "requirements.txt and backend\main.py found."

# =============================================================================
# STEP 3 — Git LFS: pull real weight files
# =============================================================================
Step 3 "Pulling Git LFS weight files (ControlNet + LoRA safetensors)"

Info "A plain 'git clone' only fetches small LFS *pointer* files (~130 bytes)."
Info "Running 'git lfs pull' to fetch the real weights (~1.4 GB total)..."

& git lfs install --local | Out-Null
& git lfs pull
if ($LASTEXITCODE -ne 0) {
    Fail "git lfs pull failed. Check your internet connection and try again."
    exit 1
}

$cnFile = Join-Path $ProjectRoot "checkpoints\final_model\controlnet\diffusion_pytorch_model.safetensors"
if (Test-Path $cnFile) {
    $sizeMB = [math]::Round((Get-Item $cnFile).Length / 1MB, 1)
    if ($sizeMB -lt 10) {
        Fail "$cnFile is only $sizeMB MB -- this is still an LFS pointer, not the real weight file."
        Fail "Run 'git lfs pull' manually and re-run this script."
        exit 1
    }
    Ok "Trained ControlNet weights present ($sizeMB MB)."
} else {
    Fail "Expected file not found: $cnFile"
    exit 1
}

# =============================================================================
# STEP 4 — Virtual environment
# =============================================================================
Step 4 "Creating Python virtual environment (venv\)"

if (Test-Path "venv\Scripts\Activate.ps1") {
    Ok "venv already exists -- skipping creation."
} else {
    Info "Creating venv..."
    & python -m venv venv
    if ($LASTEXITCODE -ne 0) { Fail "Failed to create venv."; exit 1 }
    Ok "venv created."
}

Info "Activating venv..."
& ".\venv\Scripts\Activate.ps1"
Ok "venv activated: $(& python -c 'import sys; print(sys.executable)')"

& python -m pip install --upgrade pip setuptools wheel --quiet
Ok "pip/setuptools/wheel upgraded."

# =============================================================================
# STEP 5 — PyTorch (GPU-matched or CPU-only)
# =============================================================================
Step 5 "Installing PyTorch"

$hasNvidiaGpu = $false
try {
    & nvidia-smi | Out-Null
    if ($LASTEXITCODE -eq 0) { $hasNvidiaGpu = $true }
} catch { $hasNvidiaGpu = $false }

$torchOk = $false
try {
    $existing = & python -c "import torch; print(torch.__version__, torch.cuda.is_available())" 2>$null
    if ($LASTEXITCODE -eq 0) { $torchOk = $true; Ok "torch already installed: $existing" }
} catch {}

if (-not $torchOk) {
    if ($hasNvidiaGpu) {
        Info "NVIDIA GPU detected -- installing PyTorch 2.1.2 with CUDA 11.8..."
        Info "(If your driver only supports an older/newer CUDA, adjust the --index-url below"
        Info " to match: see https://pytorch.org/get-started/locally/)"
        & pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 torchaudio==2.1.2+cu118 `
            --index-url https://download.pytorch.org/whl/cu118
    } else {
        Warn "No NVIDIA GPU detected (nvidia-smi not found)."
        Warn "Installing CPU-only PyTorch. Inference will work but be VERY slow (minutes per image)."
        & pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2
    }
    if ($LASTEXITCODE -ne 0) { Fail "PyTorch installation failed."; exit 1 }
    Ok "PyTorch installed."
}

& python -c "import torch; print(f'  torch {torch.__version__} | CUDA available: {torch.cuda.is_available()}')"

# =============================================================================
# STEP 6 — Project + backend dependencies
# =============================================================================
Step 6 "Installing project dependencies (requirements.txt)"
& pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Fail "requirements.txt install failed."; exit 1 }
Ok "Core requirements installed."

Step 6 "Installing backend dependencies (backend\requirements_backend.txt)"
& pip install -r backend\requirements_backend.txt
if ($LASTEXITCODE -ne 0) { Fail "Backend requirements install failed."; exit 1 }
Ok "Backend requirements installed (FastAPI, uvicorn, etc.)."

# =============================================================================
# STEP 7 — xFormers (optional, GPU only, saves ~30% VRAM)
# =============================================================================
Step 7 "Installing xFormers (optional memory-efficient attention)"
if ($hasNvidiaGpu) {
    & pip install xformers==0.0.23.post1 --index-url https://download.pytorch.org/whl/cu118 --quiet
    if ($LASTEXITCODE -eq 0) { Ok "xFormers installed." }
    else { Warn "xFormers install failed -- not required, the app will fall back to standard attention." }
} else {
    Info "Skipping xFormers (no GPU)."
}

# =============================================================================
# STEP 8 — Fix trained-model path (checkpoints/final_model -> final_model)
# =============================================================================
Step 8 "Placing trained ControlNet + LoRA weights where the app expects them"

Info "backend\config.py loads the trained model from '.\final_model\'."
Info "That folder is .gitignore'd -- what's actually tracked in git (via LFS) is"
Info "'.\checkpoints\final_model\'. Copying it into place now..."

$src = Join-Path $ProjectRoot "checkpoints\final_model"
$dst = Join-Path $ProjectRoot "final_model"

if ((Test-Path (Join-Path $dst "controlnet\diffusion_pytorch_model.safetensors")) -and
    (Test-Path (Join-Path $dst "lora\adapter_model.safetensors"))) {
    Ok "final_model\ already populated -- skipping copy."
} else {
    Info "Copying checkpoints\final_model -> final_model ..."
    New-Item -ItemType Directory -Force -Path $dst | Out-Null
    Copy-Item -Path (Join-Path $src "*") -Destination $dst -Recurse -Force
    Ok "Trained weights copied to final_model\controlnet\ and final_model\lora\."
}

# =============================================================================
# STEP 9 — Stable Diffusion v1.5 base weights
# =============================================================================
Step 9 "Downloading Stable Diffusion v1.5 base weights"

Info "stable-diffusion-v1-5\ is NOT in git (too large for GitHub) -- downloading locally"
Info "so startup doesn't depend on a runtime Hugging Face fallback."

$sdDir = Join-Path $ProjectRoot "stable-diffusion-v1-5"
$sdReady = (Test-Path (Join-Path $sdDir "model_index.json")) -and
           (Get-ChildItem -Path (Join-Path $sdDir "unet") -Filter "*.safetensors" -ErrorAction SilentlyContinue) -and
           (Get-ChildItem -Path (Join-Path $sdDir "text_encoder") -Filter "*.safetensors" -ErrorAction SilentlyContinue) -and
           (Get-ChildItem -Path (Join-Path $sdDir "vae") -Filter "*.safetensors" -ErrorAction SilentlyContinue)

if ($sdReady) {
    Ok "stable-diffusion-v1-5\ already has full weights -- skipping download."
} else {
    & pip install "huggingface_hub[cli]" --quiet

    # runwayml/stable-diffusion-v1-5 was pulled from the Hub by Runway; the
    # community mirrors below host the identical weights. Try in order.
    $candidates = @(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "runwayml/stable-diffusion-v1-5"
    )
    $downloaded = $false
    foreach ($repo in $candidates) {
        Info "Trying to download '$repo' ..."
        & python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='$repo', local_dir=r'$sdDir', local_dir_use_symlinks=False, allow_patterns=['*.json','*.txt','*fp16*.safetensors','scheduler/*','tokenizer/*','feature_extractor/*'])"
        if ($LASTEXITCODE -eq 0) { $downloaded = $true; Ok "Downloaded base SD v1.5 weights from '$repo'."; break }
        Warn "'$repo' failed, trying next mirror..."
    }
    if (-not $downloaded) {
        Warn "Could not download SD v1.5 weights automatically."
        Warn "The app will still start: backend\pipeline\loader.py falls back to"
        Warn "streaming 'runwayml/stable-diffusion-v1-5' from Hugging Face at runtime"
        Warn "(needs internet on every cold start, and fails if that repo id is unavailable)."
        Warn "To fix manually, download SD v1.5 into: $sdDir"
    }
}

# =============================================================================
# STEP 10 — Verify setup
# =============================================================================
Step 10 "Running verify_setup.py sanity check"
& python scripts\verify_setup.py
if ($LASTEXITCODE -ne 0) {
    Warn "verify_setup.py reported issues above -- review before launching."
} else {
    Ok "All checks passed."
}

# =============================================================================
# DONE
# =============================================================================
Write-Host ""
Write-Host "############################################################" -ForegroundColor Magenta
Write-Host "#  Setup complete!                                          #" -ForegroundColor Magenta
Write-Host "############################################################" -ForegroundColor Magenta
Write-Host ""
Write-Host "  To launch the full app (backend + frontend, opens browser):" -ForegroundColor White
Write-Host "    .\start.ps1" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Or start just the backend API:" -ForegroundColor White
Write-Host "    backend\start_server.ps1" -ForegroundColor Cyan
Write-Host "    -> http://localhost:5000/api/health" -ForegroundColor Gray
Write-Host "    -> http://localhost:5000/docs" -ForegroundColor Gray
Write-Host ""
Write-Host "  First request after startup takes 30-90s while the model loads." -ForegroundColor Gray
Write-Host "  Poll /api/health until 'status': 'ok' before calling /api/generate." -ForegroundColor Gray
Write-Host ""
