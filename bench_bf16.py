"""Compare fp32 vs bf16 inference accuracy on the cached Sintel features.

Runs `model.predict` twice with the same input — once in fp32, once wrapped
in `torch.amp.autocast(cuda, bfloat16)`. Reports per-voxel agreement.
Encoders are not re-run; cached features are reused identically for both passes.
This isolates the bf16 effect on the temporal transformer + projection head.
"""
import sys
import pathlib
if sys.platform == "win32":
    pathlib.PosixPath = pathlib.WindowsPath

from pathlib import Path
import time
import numpy as np
import torch


def main():
    project = Path(__file__).parent
    cache = project / "cache"
    video = cache / "sample_video.mp4"

    print(f"PyTorch: {torch.__version__}  CUDA: {torch.cuda.is_available()}")

    from tribev2.demo_utils import TribeModel

    print("Loading model...")
    model = TribeModel.from_pretrained("facebook/tribev2", cache_folder=str(cache))

    print("Building events df (cached)...")
    df = model.get_events_dataframe(video_path=str(video))

    print("\n=== fp32 pass ===")
    t0 = time.time()
    preds_fp32, _ = model.predict(events=df)
    t_fp32 = time.time() - t0
    print(f"fp32 done in {t_fp32:.2f}s  shape={preds_fp32.shape}  dtype={preds_fp32.dtype}")

    print("\n=== bf16 autocast pass ===")
    t0 = time.time()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        preds_bf16, _ = model.predict(events=df)
    t_bf16 = time.time() - t0
    print(f"bf16 done in {t_bf16:.2f}s  shape={preds_bf16.shape}")

    # Numerical comparison
    diff = preds_fp32 - preds_bf16
    abs_diff = np.abs(diff)
    fp32_std = preds_fp32.std()
    rmse = np.sqrt((diff ** 2).mean())

    # Per-voxel correlation across timesteps
    per_voxel_r = []
    for v in range(preds_fp32.shape[1]):
        a, b = preds_fp32[:, v], preds_bf16[:, v]
        if a.std() > 1e-8 and b.std() > 1e-8:
            per_voxel_r.append(np.corrcoef(a, b)[0, 1])
    per_voxel_r = np.array(per_voxel_r)

    # Top-K activated voxel preservation
    k = 1000
    top_fp32 = set(np.argsort(preds_fp32.mean(0))[-k:])
    top_bf16 = set(np.argsort(preds_bf16.mean(0))[-k:])
    overlap = len(top_fp32 & top_bf16) / k

    print("\n=== accuracy comparison ===")
    print(f"max abs diff:         {abs_diff.max():.6f}")
    print(f"mean abs diff:        {abs_diff.mean():.6f}")
    print(f"RMSE:                 {rmse:.6f}")
    print(f"RMSE / fp32_std:      {rmse / fp32_std:.4%}")
    print(f"per-voxel r (mean):   {per_voxel_r.mean():.6f}")
    print(f"per-voxel r (min):    {per_voxel_r.min():.6f}")
    print(f"per-voxel r (median): {np.median(per_voxel_r):.6f}")
    print(f"top-{k} voxel overlap: {overlap:.2%}")

    print("\n=== speed ===")
    print(f"fp32: {t_fp32:.2f}s")
    print(f"bf16: {t_bf16:.2f}s  (speedup: {t_fp32 / t_bf16:.2f}x)")

    np.save(project / "predictions_fp32.npy", preds_fp32)
    np.save(project / "predictions_bf16.npy", preds_bf16)
    print(f"\nSaved both arrays to predictions_fp32.npy and predictions_bf16.npy")


if __name__ == "__main__":
    main()
