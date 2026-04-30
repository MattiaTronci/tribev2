"""Cold-run benchmark: fp32 vs bf16 with encoder features re-extracted.

Clears the neuralset extractor cache between passes so the V-JEPA 2 video
encoder (the dominant cost) runs fresh in each precision. Compares speed
and accuracy.
"""
from bench_utils import (
    clear_extractor_cache,
    compute_accuracy_metrics,
    print_accuracy_metrics,
    setup_windows_path_compat,
)

setup_windows_path_compat()

import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402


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

    n = clear_extractor_cache(cache)
    print(f"\nCleared {n} extractor caches")
    print("=== fp32 COLD pass ===")
    preds_fp32, t_fp32 = run_pass(df, model, autocast=False)
    print(f"fp32 cold done in {t_fp32:.1f}s  shape={preds_fp32.shape}")

    n = clear_extractor_cache(cache)
    print(f"\nCleared {n} extractor caches")
    print("=== bf16 COLD pass ===")
    preds_bf16, t_bf16 = run_pass(df, model, autocast=True)
    print(f"bf16 cold done in {t_bf16:.1f}s  shape={preds_bf16.shape}")

    print("\n=== COLD-RUN accuracy comparison ===")
    print_accuracy_metrics(compute_accuracy_metrics(preds_fp32, preds_bf16))

    print("\n=== COLD-RUN speed ===")
    print(f"fp32 cold: {t_fp32:.1f}s")
    print(f"bf16 cold: {t_bf16:.1f}s  (speedup: {t_fp32 / t_bf16:.2f}x)")
    print(f"VRAM peak (current): {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
