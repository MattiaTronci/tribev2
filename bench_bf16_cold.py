"""Cold-run benchmark: fp32 vs bf16 with encoder features re-extracted.

Clears the neuralset extractor cache between passes so the V-JEPA 2 video
encoder (the dominant cost) runs fresh in each precision. Compares speed
and accuracy.
"""
import sys
import pathlib
if sys.platform == "win32":
    pathlib.PosixPath = pathlib.WindowsPath

import shutil
import time
from pathlib import Path
import numpy as np
import torch


def clear_extractor_cache(cache_dir: Path) -> int:
    n = 0
    for p in cache_dir.glob("neuralset.extractors.*"):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            n += 1
    return n


def run_pass(events, model, autocast: bool):
    t0 = time.time()
    if autocast:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            preds, _ = model.predict(events=events)
    else:
        preds, _ = model.predict(events=events)
    return preds, time.time() - t0


def main():
    project = Path(__file__).parent
    cache = project / "cache"
    video = cache / "sample_video.mp4"

    from tribev2.demo_utils import TribeModel

    print(f"PyTorch: {torch.__version__}  CUDA: {torch.cuda.is_available()}")
    print("Loading model...")
    model = TribeModel.from_pretrained("facebook/tribev2", cache_folder=str(cache))

    print("Building events df (transcription cached)...")
    df = model.get_events_dataframe(video_path=str(video))

    # ---- fp32 cold ----
    n = clear_extractor_cache(cache)
    print(f"\nCleared {n} extractor caches")
    print("=== fp32 COLD pass ===")
    preds_fp32, t_fp32 = run_pass(df, model, autocast=False)
    print(f"fp32 cold done in {t_fp32:.1f}s  shape={preds_fp32.shape}")

    # ---- bf16 cold ----
    n = clear_extractor_cache(cache)
    print(f"\nCleared {n} extractor caches")
    print("=== bf16 COLD pass ===")
    preds_bf16, t_bf16 = run_pass(df, model, autocast=True)
    print(f"bf16 cold done in {t_bf16:.1f}s  shape={preds_bf16.shape}")

    # ---- compare ----
    diff = preds_fp32 - preds_bf16
    abs_diff = np.abs(diff)
    fp32_std = preds_fp32.std()
    rmse = np.sqrt((diff ** 2).mean())

    per_voxel_r = []
    for v in range(preds_fp32.shape[1]):
        a, b = preds_fp32[:, v], preds_bf16[:, v]
        if a.std() > 1e-8 and b.std() > 1e-8:
            per_voxel_r.append(np.corrcoef(a, b)[0, 1])
    per_voxel_r = np.array(per_voxel_r)

    k = 1000
    top_fp32 = set(np.argsort(preds_fp32.mean(0))[-k:])
    top_bf16 = set(np.argsort(preds_bf16.mean(0))[-k:])
    overlap = len(top_fp32 & top_bf16) / k

    print("\n=== COLD-RUN accuracy comparison ===")
    print(f"max abs diff:         {abs_diff.max():.6f}")
    print(f"mean abs diff:        {abs_diff.mean():.6f}")
    print(f"RMSE:                 {rmse:.6f}")
    print(f"RMSE / fp32_std:      {rmse / fp32_std:.4%}")
    print(f"per-voxel r (mean):   {per_voxel_r.mean():.6f}")
    print(f"per-voxel r (min):    {per_voxel_r.min():.6f}")
    print(f"per-voxel r (median): {np.median(per_voxel_r):.6f}")
    print(f"top-{k} voxel overlap: {overlap:.2%}")

    print("\n=== COLD-RUN speed ===")
    print(f"fp32 cold: {t_fp32:.1f}s")
    print(f"bf16 cold: {t_bf16:.1f}s  (speedup: {t_fp32 / t_bf16:.2f}x)")
    print(f"VRAM peak (current): {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
