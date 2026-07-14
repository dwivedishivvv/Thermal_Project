@echo off
:: =============================================================================
:: Thermal-to-RGB Project — Automated Environment Setup
:: Run this script from the Thermal_Project root directory.
:: =============================================================================

setlocal EnableDelayedExpansion

echo.
echo ============================================================
echo  Thermal-to-RGB Environment Setup
echo  Stable Diffusion v1.5 + ControlNet + LoRA
echo ============================================================
echo.

:: ---------------------------------------------------------------
:: Step 1: Check if virtual environment already exists
:: ---------------------------------------------------------------
if exist "venv\Scripts\activate.bat" (
    echo [INFO] Virtual environment already exists. Activating...
) else (
    echo [INFO] Creating Python 3.11 virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        echo         Make sure Python 3.11 is installed and on PATH.
        pause
        exit /b 1
    )
    echo [OK] Virtual environment created.
)

:: ---------------------------------------------------------------
:: Step 2: Activate virtual environment
:: ---------------------------------------------------------------
call venv\Scripts\activate.bat
echo [OK] Virtual environment activated.
echo.

:: ---------------------------------------------------------------
:: Step 3: Upgrade pip
:: ---------------------------------------------------------------
echo [INFO] Upgrading pip...
python -m pip install --upgrade pip setuptools wheel
echo.

:: ---------------------------------------------------------------
:: Step 4: Install PyTorch with CUDA 11.8 support
:: NOTE: Visit https://pytorch.org/get-started/locally/ for
::       the correct command matching your CUDA version.
::       CUDA 11.8 is compatible with most RTX GPUs.
:: ---------------------------------------------------------------
echo [INFO] Installing PyTorch 2.1.2 with CUDA 11.8...
pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 torchaudio==2.1.2+cu118 ^
    --index-url https://download.pytorch.org/whl/cu118
if errorlevel 1 (
    echo [ERROR] PyTorch installation failed.
    pause
    exit /b 1
)
echo [OK] PyTorch installed.
echo.

:: ---------------------------------------------------------------
:: Step 5: Install core project requirements
:: ---------------------------------------------------------------
echo [INFO] Installing project requirements...
pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Requirements installation failed.
    pause
    exit /b 1
)
echo [OK] Requirements installed.
echo.

:: ---------------------------------------------------------------
:: Step 6: Install xFormers (memory-efficient attention)
:: This significantly reduces VRAM usage during training.
:: ---------------------------------------------------------------
echo [INFO] Installing xFormers (memory-efficient attention)...
pip install xformers==0.0.23.post1 --index-url https://download.pytorch.org/whl/cu118
if errorlevel 1 (
    echo [WARNING] xFormers installation failed. Training will continue without it.
    echo           You can skip xFormers — it is optional but recommended.
) else (
    echo [OK] xFormers installed.
)
echo.

:: ---------------------------------------------------------------
:: Step 7: Verify GPU / CUDA availability
:: ---------------------------------------------------------------
echo [INFO] Verifying CUDA and GPU availability...
python -c "import torch; print(f'PyTorch version : {torch.__version__}'); print(f'CUDA available  : {torch.cuda.is_available()}'); print(f'GPU name        : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"No GPU detected\"}'); print(f'CUDA version    : {torch.version.cuda}')"
echo.

:: ---------------------------------------------------------------
:: Step 8: Create project folder structure
:: ---------------------------------------------------------------
echo [INFO] Creating project folder structure...

if not exist "checkpoints"             mkdir checkpoints
if not exist "checkpoints\final_model" mkdir checkpoints\final_model
if not exist "dataset\train\ir"        mkdir dataset\train\ir
if not exist "dataset\train\vis"       mkdir dataset\train\vis
if not exist "dataset\validation\ir"   mkdir dataset\validation\ir
if not exist "dataset\validation\vis"  mkdir dataset\validation\vis
if not exist "models"                  mkdir models
if not exist "outputs\validation"      mkdir outputs\validation
if not exist "outputs\inference"       mkdir outputs\inference
if not exist "scripts"                 mkdir scripts
if not exist "logs"                    mkdir logs
if not exist "configs"                 mkdir configs

echo [OK] Folder structure created.
echo.

:: ---------------------------------------------------------------
:: Done
:: ---------------------------------------------------------------
echo ============================================================
echo  Setup Complete!
echo ============================================================
echo.
echo  Next Steps:
echo  1. Place your IR images in:  dataset\train\ir\
echo  2. Place your VIS images in: dataset\train\vis\
echo  3. Do the same for:          dataset\validation\ir\ and vis\
echo  4. Download SD v1.5 weights (see Step 2 instructions)
echo  5. Run: python scripts\verify_setup.py
echo.
pause
