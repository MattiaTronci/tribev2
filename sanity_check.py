"""Run the TRIBE v2 demo end-to-end on the Sintel sample video.

Run after `huggingface-cli login` with a token that has access to
meta-llama/Llama-3.2-3B and facebook/tribev2 (both gated).

Outputs predicted fMRI activity (n_timesteps, 20484 vertices) and saves
to predictions.npy in the project root.
"""
from bench_utils import setup_windows_path_compat

setup_windows_path_compat()

import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402


def main():
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name(0)}")
        print(f"VRAM (GB): {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f}")

    project = Path(__file__).parent
    cache = project / "cache"
    cache.mkdir(exist_ok=True)

    video = cache / "sample_video.mp4"
    assert video.exists(), f"Sample video missing at {video}"
    print(f"Sample video OK: {video.stat().st_size / 1e6:.1f} MB")

    print("Loading TribeModel from HuggingFace...")
    t0 = time.time()
    from tribev2.demo_utils import TribeModel

    model = TribeModel.from_pretrained("facebook/tribev2", cache_folder=str(cache))
    print(f"Loaded in {time.time() - t0:.1f}s")

    print("Building events dataframe...")
    t0 = time.time()
    df = model.get_events_dataframe(video_path=str(video))
    print(f"Events ready in {time.time() - t0:.1f}s, n_events={len(df)}")

    print("Running inference...")
    t0 = time.time()
    preds, segments = model.predict(events=df)
    print(f"Inference done in {time.time() - t0:.1f}s")
    print(f"Predictions shape: {preds.shape}  (n_timesteps, n_vertices)")
    print(f"Mean activity: {preds.mean():.4f}  std: {preds.std():.4f}")

    out = project / "predictions.npy"
    np.save(out, preds)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
