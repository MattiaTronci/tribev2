"""Compare fp32 vs bf16 inference accuracy on the cached Sintel features.

Runs `model.predict` twice with the same input — once in fp32, once wrapped
in `torch.amp.autocast(cuda, bfloat16)`. Reports per-voxel agreement.
Encoders are not re-run; cached features are reused identically for both passes.
This isolates the bf16 effect on the temporal transformer + projection head.
"""
from bench_utils import (
    compute_accuracy_metrics,
    print_accuracy_metrics,
    setup_windows_path_compat,
)

setup_windows_path_compat()

import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402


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

    print("\n=== accuracy comparison ===")
    print_accuracy_metrics(compute_accuracy_metrics(preds_fp32, preds_bf16))

    print("\n=== speed ===")
    print(f"fp32: {t_fp32:.2f}s")
    print(f"bf16: {t_bf16:.2f}s  (speedup: {t_fp32 / t_bf16:.2f}x)")

    np.save(project / "predictions_fp32.npy", preds_fp32)
    np.save(project / "predictions_bf16.npy", preds_bf16)
    print(f"\nSaved both arrays to predictions_fp32.npy and predictions_bf16.npy")


if __name__ == "__main__":
    main()
