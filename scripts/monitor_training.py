# =============================================================================
# scripts/monitor_training.py
# Run this in a separate PowerShell window while training is running.
# Shows: GPU stats, checkpoint progress, estimated time remaining.
#
# Usage:
#   python scripts/monitor_training.py
# =============================================================================

import os
import sys
import time
import subprocess
from pathlib import Path
from datetime import datetime, timedelta

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS  = PROJECT_ROOT / "checkpoints"
LOG_FILE     = PROJECT_ROOT / "logs" / "training_run.log"

def clear():
    os.system("cls" if os.name == "nt" else "clear")

def gpu_stats():
    try:
        out = subprocess.check_output(
            ["C:\\Windows\\System32\\nvidia-smi.exe",
             "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL
        ).decode("utf-8", errors="replace").strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "name":      parts[0],
            "gpu_pct":   int(parts[1]),
            "mem_used":  int(parts[2]),
            "mem_total": int(parts[3]),
            "temp":      int(parts[4]),
        }
    except Exception:
        return None

def bar(pct, width=40, fill="█", empty="░"):
    filled = int(width * pct / 100)
    return fill * filled + empty * (width - filled)

def get_checkpoints():
    if not CHECKPOINTS.exists():
        return []
    return sorted([d for d in CHECKPOINTS.iterdir() if d.is_dir()])

def get_last_log_lines(n=8):
    if not LOG_FILE.exists():
        return []
    try:
        lines = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-n:]
    except Exception:
        return []

def eta_from_checkpoints(ckpts, total_epochs=30):
    """Estimate ETA from checkpoint timestamps."""
    if len(ckpts) < 2:
        return None
    t0 = ckpts[0].stat().st_mtime
    t1 = ckpts[-1].stat().st_mtime
    done  = len(ckpts)
    remaining = total_epochs - done
    if done < 1:
        return None
    secs_per_epoch = (t1 - t0) / max(done - 1, 1)
    eta_secs = secs_per_epoch * remaining
    return int(eta_secs), secs_per_epoch

start_time = time.time()

print("\n  Starting Training Monitor — press Ctrl+C to exit\n")
time.sleep(1)

while True:
    clear()
    now = datetime.now().strftime("%H:%M:%S")
    elapsed = int(time.time() - start_time)
    e_str = str(timedelta(seconds=elapsed))

    ckpts       = get_checkpoints()
    done_epochs = len(ckpts)
    total       = 30
    pct         = int(done_epochs / total * 100)
    gpu         = gpu_stats()

    print("=" * 62)
    print("  🔥  ThermoVision AI — Training Monitor")
    print(f"  📅  {now}   ⏱  Elapsed: {e_str}")
    print("=" * 62)

    # ── Overall progress ──────────────────────────────────────────
    print(f"\n  📊  EPOCH PROGRESS")
    print(f"  [{bar(pct)}] {done_epochs}/{total} epochs ({pct}%)")

    # ── ETA ───────────────────────────────────────────────────────
    eta_info = eta_from_checkpoints(ckpts, total)
    if eta_info:
        eta_secs, spe = eta_info
        eta_str = str(timedelta(seconds=eta_secs))
        spe_str = str(timedelta(seconds=int(spe)))
        print(f"  ⏳  ETA: ~{eta_str}   |   ~{spe_str} per epoch")
    elif done_epochs == 0:
        print("  ⏳  ETA: Waiting for first epoch checkpoint...")

    # ── GPU ───────────────────────────────────────────────────────
    print(f"\n  🖥️  GPU STATUS")
    if gpu:
        gpu_bar  = bar(gpu["gpu_pct"], width=30)
        mem_pct  = int(gpu["mem_used"] / gpu["mem_total"] * 100)
        mem_bar  = bar(mem_pct, width=30)
        status   = "✅ TRAINING" if gpu["gpu_pct"] > 60 else ("⚠️  LOW — may be stuck" if gpu["gpu_pct"] < 10 else "🔄 WORKING")
        print(f"  GPU: {gpu['name']}")
        print(f"  Util:   [{gpu_bar}] {gpu['gpu_pct']}%   {status}")
        print(f"  VRAM:   [{mem_bar}] {gpu['mem_used']}MB / {gpu['mem_total']}MB")
        print(f"  Temp:   {gpu['temp']}°C  {'🌡️ HOT' if gpu['temp'] > 80 else '✅ OK'}")
    else:
        print("  ⚠️  Could not read GPU stats")

    # ── Checkpoints ───────────────────────────────────────────────
    print(f"\n  💾  CHECKPOINTS SAVED")
    if ckpts:
        for ck in ckpts[-5:]:   # show last 5
            mtime = datetime.fromtimestamp(ck.stat().st_mtime).strftime("%H:%M:%S")
            print(f"    ✅  {ck.name:<30}  saved at {mtime}")
    else:
        print("  ⏳  None yet — first checkpoint saves after epoch 1")

    # ── Loss from log ─────────────────────────────────────────────
    print(f"\n  📋  RECENT LOG")
    for line in get_last_log_lines(6):
        if line.strip():
            print(f"  {line.strip()}")

    # ── Good signs summary ────────────────────────────────────────
    print(f"\n  ✅  HEALTHY SIGNS TO LOOK FOR:")
    print("      • GPU Utilization > 80%  (currently training)")
    print("      • VRAM used ~5.5–6.0 GB  (model loaded in memory)")
    print("      • New checkpoint every ~40–60 min")
    print("      • Loss drops: epoch1~0.13 → epoch10~0.08 → epoch30~0.05")

    print("\n" + "=" * 62)
    print("  Refreshing every 30s — Ctrl+C to stop")
    print("=" * 62)

    time.sleep(30)
