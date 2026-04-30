"""Shared helpers for the example/benchmark scripts.

`setup_windows_path_compat` must be called *before* the YAML config is
deserialized (i.e. before `TribeModel.from_pretrained`), since the upstream
checkpoint serializes `pathlib.PosixPath` objects.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np


def setup_windows_path_compat() -> None:
    """Alias `pathlib.PosixPath` to `pathlib.WindowsPath` on Windows so YAML
    configs that serialize `PosixPath` instances (e.g. the released TRIBE
    checkpoint) deserialize without `NotImplementedError`."""
    if sys.platform == "win32":
        import pathlib

        pathlib.PosixPath = pathlib.WindowsPath  # type: ignore[misc]


def clear_extractor_cache(cache_dir: Path) -> int:
    """Remove the per-extractor cache subdirectories under *cache_dir*.

    Leaves the sample video, transcripts, and other top-level artifacts intact.
    Returns the number of subdirectories removed.
    """
    n = 0
    for p in cache_dir.glob("neuralset.extractors.*"):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            n += 1
    return n


def compute_accuracy_metrics(
    preds_a: np.ndarray, preds_b: np.ndarray, k: int = 1000
) -> dict[str, Any]:
    """Compare two prediction arrays of shape (n_timesteps, n_voxels).

    Returns a dict with max/mean/RMSE deviation, per-voxel Pearson correlation
    summary statistics (computed vectorized), and top-k brightest-voxel overlap.
    """
    diff = preds_a - preds_b
    abs_diff = np.abs(diff)
    rmse = float(np.sqrt((diff**2).mean()))
    fp32_std = float(preds_a.std())

    # Vectorized per-voxel Pearson r: (a_centered · b_centered) / (||a|| ||b||)
    a_c = preds_a - preds_a.mean(axis=0)
    b_c = preds_b - preds_b.mean(axis=0)
    num = (a_c * b_c).sum(axis=0)
    denom = np.sqrt((a_c**2).sum(axis=0) * (b_c**2).sum(axis=0))
    valid = denom > 1e-8
    per_voxel_r = num[valid] / denom[valid]

    top_a = set(np.argsort(preds_a.mean(axis=0))[-k:])
    top_b = set(np.argsort(preds_b.mean(axis=0))[-k:])
    overlap = len(top_a & top_b) / k

    return {
        "max_abs_diff": float(abs_diff.max()),
        "mean_abs_diff": float(abs_diff.mean()),
        "rmse": rmse,
        "rmse_pct": rmse / fp32_std if fp32_std > 0 else 0.0,
        "r_mean": float(per_voxel_r.mean()),
        "r_min": float(per_voxel_r.min()),
        "r_median": float(np.median(per_voxel_r)),
        "top_k_overlap": overlap,
        "k": k,
    }


def print_accuracy_metrics(metrics: dict[str, Any]) -> None:
    print(f"max abs diff:         {metrics['max_abs_diff']:.6f}")
    print(f"mean abs diff:        {metrics['mean_abs_diff']:.6f}")
    print(f"RMSE:                 {metrics['rmse']:.6f}")
    print(f"RMSE / fp32_std:      {metrics['rmse_pct']:.4%}")
    print(f"per-voxel r (mean):   {metrics['r_mean']:.6f}")
    print(f"per-voxel r (min):    {metrics['r_min']:.6f}")
    print(f"per-voxel r (median): {metrics['r_median']:.6f}")
    print(f"top-{metrics['k']} voxel overlap: {metrics['top_k_overlap']:.2%}")
