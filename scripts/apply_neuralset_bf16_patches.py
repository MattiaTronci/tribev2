"""Patch neuralset extractors to load encoders in bf16 on CUDA.

Run once after installing tribev2 to get a ~3-4x speedup on cold V-JEPA 2,
LLaMA 3.2-3B, and Wav2Vec-BERT inference. Negligible accuracy impact:
per-voxel correlation 0.99976, RMSE 2.4% of fp32 std (well below fMRI noise).

Idempotent — safe to run multiple times. Edits live in your site-packages
copy of neuralset; pip-reinstall of neuralset will revert them.

Usage:
    python -m scripts.apply_neuralset_bf16_patches
    # or:
    python scripts/apply_neuralset_bf16_patches.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


PATCH_MARKER = "# tribev2-bf16-patch"


def _patch(path: Path, old: str, new: str, description: str, sentinel: str) -> bool:
    """Replace `old` with `new` in `path` if not already patched.

    `sentinel` is a substring that exists in `new` but not in `old`; presence in
    the file means a previous run (or an equivalent manual edit) already applied
    the patch, so we skip without warning. A missing anchor signals a neuralset
    version mismatch and raises so the caller can react instead of silently
    skipping (which would leave the file half-patched).
    """
    text = path.read_text(encoding="utf-8")
    if sentinel in text:
        print(f"  [skip] {description} (already patched)")
        return False
    if old not in text:
        raise RuntimeError(
            f"Patch anchor not found in {path.name} for: {description}. "
            "neuralset version may have changed; please check the upstream "
            "source and update apply_neuralset_bf16_patches.py."
        )
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"  [ok]   {description}")
    return True


def main() -> int:
    spec = importlib.util.find_spec("neuralset")
    if spec is None or spec.origin is None:
        print("ERROR: neuralset not installed in this environment.")
        return 1
    root = Path(spec.origin).parent / "extractors"
    print(f"Patching neuralset at: {root}")

    # ---- video.py: V-JEPA 2 ----
    vp = root / "video.py"
    _patch(
        vp,
        old=(
            '        if "vjepa2" in model_name:\n'
            "            from transformers import AutoVideoProcessor as Processor\n"
            "\n"
            "        self.model = Model.from_pretrained"
        ),
        new=(
            '        if "vjepa2" in model_name:\n'
            "            from transformers import AutoVideoProcessor as Processor\n"
            f"            extra = {{'torch_dtype': torch.bfloat16}}  {PATCH_MARKER}\n"
            "\n"
            "        self.model = Model.from_pretrained"
        ),
        description="video.py: load V-JEPA 2 in bf16",
        sentinel="extra = {'torch_dtype': torch.bfloat16}",
    )
    _patch(
        vp,
        old=(
            "        inputs = inputs.to(self.model.device)\n"
            "        with torch.inference_mode():\n"
            "            pred = self.model(**inputs)"
        ),
        new=(
            "        inputs = inputs.to(self.model.device)\n"
            f"        for _k in list(inputs.keys()):  {PATCH_MARKER}\n"
            "            if torch.is_tensor(inputs[_k]) and inputs[_k].is_floating_point():\n"
            "                inputs[_k] = inputs[_k].to(self.model.dtype)\n"
            "        with torch.inference_mode():\n"
            "            pred = self.model(**inputs)"
        ),
        description="video.py: cast pixel inputs to model dtype",
        sentinel="for _k in list(inputs.keys()):",
    )
    _patch(
        vp,
        old=(
            '        if "xclip" in self.model_name and not self.layer_type:\n'
            "            out = out[[-1], ...]  # last batch/timepoint only\n"
            "        return out  # B x L x ..."
        ),
        new=(
            '        if "xclip" in self.model_name and not self.layer_type:\n'
            "            out = out[[-1], ...]  # last batch/timepoint only\n"
            f"        return out.float()  # B x L x ... {PATCH_MARKER}"
        ),
        description="video.py: cast hidden states back to fp32",
        sentinel="return out.float()",
    )

    # ---- text.py: LLaMA / general HF text ----
    tp = root / "text.py"
    _patch(
        tp,
        old=(
            '        if self.device != "accelerate":\n'
            "            model.to(self.device)\n"
            "        model.eval()"
        ),
        new=(
            '        if self.device != "accelerate":\n'
            "            model.to(self.device)\n"
            f"            if next(model.parameters()).is_cuda:  {PATCH_MARKER}\n"
            "                model = model.to(torch.bfloat16)\n"
            "        model.eval()"
        ),
        description="text.py: convert text encoder to bf16 on CUDA",
        sentinel="if next(model.parameters()).is_cuda:",
    )
    _patch(
        tp,
        old="                hidden_states = torch.stack([layer.cpu() for layer in states])",
        new=(
            "                hidden_states = torch.stack(\n"
            f"                    [layer.float().cpu() for layer in states]  {PATCH_MARKER}\n"
            "                )"
        ),
        description="text.py: cast hidden states back to fp32",
        sentinel="layer.float().cpu() for layer in states",
    )

    # ---- audio.py: Wav2Vec-BERT ----
    ap = root / "audio.py"
    _patch(
        ap,
        old="        _model = Wav2Vec2BertModel.from_pretrained(model_name)",
        new=(
            f"        _model = Wav2Vec2BertModel.from_pretrained(  {PATCH_MARKER}\n"
            "            model_name, torch_dtype=torch.bfloat16\n"
            "        )"
        ),
        description="audio.py: load Wav2Vec-BERT in bf16",
        sentinel="model_name, torch_dtype=torch.bfloat16",
    )
    _patch(
        ap,
        old=(
            "    def _process_wav(self, wav: torch.Tensor) -> torch.Tensor:\n"
            "        features = self._get_features(wav)\n"
            "        with torch.no_grad():\n"
            "            outputs = self.model(features.to(self.device), output_hidden_states=True)"
        ),
        new=(
            "    def _process_wav(self, wav: torch.Tensor) -> torch.Tensor:\n"
            "        features = self._get_features(wav)\n"
            f"        features = features.to(self.device)  {PATCH_MARKER}\n"
            "        _md = next(self.model.parameters()).dtype\n"
            "        if features.is_floating_point() and features.dtype != _md:\n"
            "            features = features.to(_md)\n"
            "        with torch.no_grad():\n"
            "            outputs = self.model(features, output_hidden_states=True)"
        ),
        description="audio.py: cast audio features to model dtype",
        sentinel="_md = next(self.model.parameters()).dtype",
    )
    _patch(
        ap,
        old="        out = out.squeeze(1).detach().cpu().clone().transpose(-1, -2).numpy()",
        new=(
            f"        out = out.squeeze(1).detach().float().cpu().clone().transpose(-1, -2).numpy()  {PATCH_MARKER}"
        ),
        description="audio.py: cast hidden states back to fp32 before .numpy()",
        sentinel="out.squeeze(1).detach().float().cpu().clone()",
    )

    print("\nDone. Run python sanity_check.py to verify.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
