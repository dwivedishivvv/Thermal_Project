"""Measure quality-vs-speed across inference steps, via the running backend.
Same seed everywhere, so differences are purely from step count.
Delete after use.
"""
import io, time
import numpy as np
import requests
from PIL import Image

SRC   = r"dataset\processed\Desert\conditioning\desert.0.png"
STEPS = [8, 10, 15, 20, 25, 30, 50, 80]
REF   = 80  # treat the highest step count as the reference "best"

results = {}
for n in STEPS:
    with open(SRC, "rb") as f:
        t0 = time.time()
        r = requests.post(
            "http://localhost:5000/api/generate",
            files={"image": ("desert.0.png", f, "image/png")},
            data={"prompt": "", "negative_prompt": "", "guidance_scale": "7.5",
                  "num_steps": str(n), "controlnet_scale": "0.9", "seed": "42",
                  "auto_best": "false", "num_candidates": "3"},
            timeout=900,
        )
    r.raise_for_status()
    wall   = time.time() - t0
    server = float(r.headers.get("X-Elapsed-Seconds", 0))
    img    = Image.open(io.BytesIO(r.content)).convert("RGB")
    results[n] = {"img": img, "wall": wall, "server": server}
    print(f"  steps={n:>3}  server={server:>6.2f}s  wall={wall:>6.2f}s")

ref = np.asarray(results[REF]["img"], dtype=np.float32)

print()
print(f"{'steps':>5} | {'time':>7} | {'speedup':>7} | {'mean diff':>9} | {'PSNR':>7}")
print("-" * 52)
base = results[REF]["server"]
for n in STEPS:
    arr  = np.asarray(results[n]["img"], dtype=np.float32)
    diff = np.abs(arr - ref)
    mse  = float((diff ** 2).mean())
    psnr = float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)
    sp   = base / results[n]["server"]
    print(f"{n:>5} | {results[n]['server']:>6.2f}s | {sp:>6.2f}x | "
          f"{diff.mean():>9.2f} | {psnr:>6.1f}dB")

W = 384
grid = Image.new("RGB", (W * len(STEPS), W + 24), (18, 20, 26))
for i, n in enumerate(STEPS):
    grid.paste(results[n]["img"].resize((W, W), Image.LANCZOS), (i * W, 24))
grid.save("_step_sweep_grid.jpg", quality=94)
print()
print("Order:", " | ".join(f"{n} steps" for n in STEPS))
print("Saved -> _step_sweep_grid.jpg")
