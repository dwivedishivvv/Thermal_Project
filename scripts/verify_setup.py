"""
verify_setup.py
===============
Verifies that all required packages and hardware resources are available
before starting training. Run this after setup_env.bat completes.

Usage:
    python scripts/verify_setup.py
"""

import sys
import os
import importlib
from pathlib import Path

# ── Rich for beautiful console output ────────────────────────────────────────
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich import print as rprint
    console = Console()
    HAS_RICH = True
except ImportError:
    HAS_RICH = False
    console = None


def section(title: str) -> None:
    """Print a section header."""
    if HAS_RICH:
        console.rule(f"[bold cyan]{title}[/bold cyan]")
    else:
        print(f"\n{'='*60}\n  {title}\n{'='*60}")


def ok(msg: str) -> None:
    prefix = "[bold green]  ✔[/bold green]" if HAS_RICH else "  [OK]"
    if HAS_RICH:
        console.print(f"{prefix} {msg}")
    else:
        print(f"  [OK] {msg}")


def warn(msg: str) -> None:
    prefix = "[bold yellow]  ⚠[/bold yellow]" if HAS_RICH else "  [WARN]"
    if HAS_RICH:
        console.print(f"{prefix} {msg}")
    else:
        print(f"  [WARN] {msg}")


def fail(msg: str) -> None:
    prefix = "[bold red]  ✘[/bold red]" if HAS_RICH else "  [FAIL]"
    if HAS_RICH:
        console.print(f"{prefix} {msg}")
    else:
        print(f"  [FAIL] {msg}")


# =============================================================================
# 1. Python Version Check
# =============================================================================
def check_python() -> bool:
    section("Python Version")
    version = sys.version_info
    msg = f"Python {version.major}.{version.minor}.{version.micro}"
    if version.major == 3 and version.minor >= 10:
        ok(msg)
        return True
    else:
        fail(f"{msg} — Python 3.10+ is required.")
        return False


# =============================================================================
# 2. Package Availability Check
# =============================================================================
REQUIRED_PACKAGES = {
    # package_name: import_name
    "torch": "torch",
    "torchvision": "torchvision",
    "diffusers": "diffusers",
    "transformers": "transformers",
    "accelerate": "accelerate",
    "peft": "peft",
    "PIL": "Pillow",
    "cv2": "opencv-python",
    "albumentations": "albumentations",
    "numpy": "numpy",
    "omegaconf": "omegaconf",
    "einops": "einops",
    "safetensors": "safetensors",
    "tensorboard": "tensorboard",
    "tqdm": "tqdm",
    "yaml": "PyYAML",
    "rich": "rich",
    "matplotlib": "matplotlib",
    "psutil": "psutil",
}

OPTIONAL_PACKAGES = {
    "xformers": "xformers",
}


def check_packages() -> bool:
    section("Package Verification")
    all_ok = True

    if HAS_RICH:
        table = Table(title="Required Packages", show_header=True, header_style="bold magenta")
        table.add_column("Package", style="cyan")
        table.add_column("Status", justify="center")
        table.add_column("Version", style="dim")

    results = []
    for import_name, pip_name in REQUIRED_PACKAGES.items():
        try:
            mod = importlib.import_module(import_name)
            ver = getattr(mod, "__version__", "unknown")
            results.append((pip_name, "✔ OK", ver, True))
        except ImportError:
            results.append((pip_name, "✘ MISSING", "—", False))
            all_ok = False

    for import_name, pip_name in OPTIONAL_PACKAGES.items():
        try:
            mod = importlib.import_module(import_name)
            ver = getattr(mod, "__version__", "unknown")
            results.append((f"{pip_name} (optional)", "✔ OK", ver, True))
        except ImportError:
            results.append((f"{pip_name} (optional)", "⚠ Not installed", "—", None))

    if HAS_RICH:
        for pip_name, status, ver, success in results:
            color = "green" if success is True else ("yellow" if success is None else "red")
            table.add_row(pip_name, f"[{color}]{status}[/{color}]", ver)
        console.print(table)
    else:
        for pip_name, status, ver, success in results:
            print(f"  {pip_name:40s} {status:15s} {ver}")

    return all_ok


# =============================================================================
# 3. CUDA / GPU Check
# =============================================================================
def check_cuda() -> bool:
    section("CUDA & GPU")
    try:
        import torch
        if torch.cuda.is_available():
            ok(f"CUDA is available — version: {torch.version.cuda}")
            ok(f"cuDNN version  : {torch.backends.cudnn.version()}")
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                vram_gb = props.total_memory / (1024 ** 3)
                ok(f"GPU [{i}]: {props.name} — VRAM: {vram_gb:.1f} GB")
                if vram_gb < 8:
                    warn("GPU has <8 GB VRAM. Use batch_size=1 and gradient_accumulation.")
                elif vram_gb >= 16:
                    ok(f"GPU [{i}] VRAM is sufficient for batch_size=2-4.")
            return True
        else:
            fail("CUDA is NOT available. Training requires a CUDA-enabled GPU.")
            fail("Check your PyTorch installation: pip install torch --index-url https://download.pytorch.org/whl/cu118")
            return False
    except Exception as e:
        fail(f"CUDA check failed: {e}")
        return False


# =============================================================================
# 4. xFormers Check
# =============================================================================
def check_xformers() -> None:
    section("xFormers (Optional)")
    try:
        import xformers
        import xformers.ops
        ok(f"xFormers {xformers.__version__} installed — memory-efficient attention enabled.")
    except ImportError:
        warn("xFormers not installed. Training will use standard attention (higher VRAM).")
        warn("Install with: pip install xformers==0.0.23.post1 --index-url https://download.pytorch.org/whl/cu118")


# =============================================================================
# 5. Project Folder Structure Check
# =============================================================================
REQUIRED_DIRS = [
    "checkpoints",
    "checkpoints/final_model",
    "dataset/train/ir",
    "dataset/train/vis",
    "dataset/validation/ir",
    "dataset/validation/vis",
    "models",
    "outputs/validation",
    "outputs/inference",
    "scripts",
    "logs",
    "configs",
]


def check_folder_structure() -> bool:
    section("Project Folder Structure")
    # Determine project root (parent of scripts/)
    root = Path(__file__).resolve().parent.parent
    all_ok = True
    for d in REQUIRED_DIRS:
        full = root / d
        if full.is_dir():
            ok(str(Path(d)))
        else:
            warn(f"Missing: {d} — creating it now...")
            full.mkdir(parents=True, exist_ok=True)
            ok(f"Created: {d}")
    return all_ok


# =============================================================================
# 6. Dataset Content Check
# =============================================================================
def check_dataset() -> None:
    section("Dataset Content")
    root = Path(__file__).resolve().parent.parent

    splits = {
        "train": ("dataset/train/ir", "dataset/train/vis"),
        "validation": ("dataset/validation/ir", "dataset/validation/vis"),
    }

    IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}

    for split, (ir_dir, vis_dir) in splits.items():
        ir_path = root / ir_dir
        vis_path = root / vis_dir

        ir_files = sorted([f for f in ir_path.iterdir() if f.suffix.lower() in IMAGE_EXTS]) \
            if ir_path.exists() else []
        vis_files = sorted([f for f in vis_path.iterdir() if f.suffix.lower() in IMAGE_EXTS]) \
            if vis_path.exists() else []

        if not ir_files and not vis_files:
            warn(f"[{split}] No images found yet — add your IR/VIS pairs before training.")
            continue

        ok(f"[{split}] IR images  : {len(ir_files)}")
        ok(f"[{split}] VIS images : {len(vis_files)}")

        # Pair matching check
        ir_names = {f.stem for f in ir_files}
        vis_names = {f.stem for f in vis_files}
        missing_vis = ir_names - vis_names
        missing_ir = vis_names - ir_names

        if missing_vis:
            warn(f"[{split}] {len(missing_vis)} IR images have no matching VIS: {list(missing_vis)[:5]}")
        if missing_ir:
            warn(f"[{split}] {len(missing_ir)} VIS images have no matching IR: {list(missing_ir)[:5]}")
        if not missing_vis and not missing_ir:
            ok(f"[{split}] All IR/VIS pairs are matched ✔")


# =============================================================================
# 7. Accelerate Config Check
# =============================================================================
def check_accelerate() -> None:
    section("Accelerate Configuration")
    try:
        from accelerate.utils import get_max_memory
        ok("Accelerate is importable.")
        warn("Run 'accelerate config' to set up distributed training config before training.")
        warn("For single-GPU: choose 'No' for multi-GPU, 'Yes' for fp16 mixed precision.")
    except Exception as e:
        warn(f"Accelerate check skipped: {e}")


# =============================================================================
# Main
# =============================================================================
def main():
    if HAS_RICH:
        console.print(Panel.fit(
            "[bold white]Thermal-to-RGB Project — Environment Verification[/bold white]\n"
            "[dim]Stable Diffusion v1.5 + ControlNet + LoRA[/dim]",
            style="bold blue"
        ))
    else:
        print("\n" + "="*60)
        print("  Thermal-to-RGB Project — Environment Verification")
        print("="*60)

    results = []
    results.append(("Python", check_python()))
    results.append(("Packages", check_packages()))
    results.append(("CUDA/GPU", check_cuda()))
    check_xformers()
    results.append(("Folders", check_folder_structure()))
    check_dataset()
    check_accelerate()

    # ── Summary ──────────────────────────────────────────────────────────────
    section("Summary")
    all_passed = all(r[1] for r in results)
    for name, passed in results:
        if passed:
            ok(f"{name} check passed")
        else:
            fail(f"{name} check FAILED")

    print()
    if all_passed:
        if HAS_RICH:
            console.print(Panel(
                "[bold green]✔ All checks passed! You are ready to proceed to Step 2.[/bold green]",
                style="green"
            ))
        else:
            print("  [SUCCESS] All checks passed! Proceed to Step 2.")
    else:
        if HAS_RICH:
            console.print(Panel(
                "[bold red]✘ Some checks failed. Fix the issues above before training.[/bold red]",
                style="red"
            ))
        else:
            print("  [FAIL] Fix the issues above before proceeding.")

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
