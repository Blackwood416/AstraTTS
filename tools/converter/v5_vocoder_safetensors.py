"""Convert a trusted GPT-SoVITS V5 vocoder checkpoint to the native runtime bundle.

This is an offline conversion helper; the C# runtime reads only the resulting safetensors
file and does not execute Python or ONNX for the vocoder.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
try:
    from safetensors.torch import save_file
except ImportError:  # bundled runtime may not ship safetensors
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
    from _safetensors_compat import save_file

UPSAMPLE_RATES = (10, 6, 2, 2, 2)
UPSAMPLE_KERNELS = (20, 12, 4, 4, 4)
RESBLOCK_KERNELS = (3, 7, 11)


def load_state(path: Path) -> dict[str, torch.Tensor]:
    # Only trusted local .pth checkpoints should be passed here. weights_only=True keeps
    # conversion from deserializing arbitrary Python objects from the checkpoint.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("weight") if isinstance(checkpoint, dict) and isinstance(checkpoint.get("weight"), dict) else checkpoint
    if not isinstance(state, dict) or not state:
        raise TypeError("expected a non-empty vocoder state_dict")
    if any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise TypeError("vocoder state_dict contains non-tensor entries")
    return {str(key): value.detach().cpu().contiguous() for key, value in state.items()}


def validate_state(state: dict[str, torch.Tensor]) -> None:
    expected = {"conv_pre.weight", "conv_pre.bias", "conv_post.weight", "conv_post.bias"}
    for i in range(len(UPSAMPLE_RATES)):
        expected.update((f"ups.{i}.weight", f"ups.{i}.bias"))
    for block in range(len(UPSAMPLE_RATES) * len(RESBLOCK_KERNELS)):
        for group in ("convs1", "convs2"):
            for layer in range(3):
                expected.update((f"resblocks.{block}.{group}.{layer}.weight",
                                 f"resblocks.{block}.{group}.{layer}.bias"))

    missing = expected - state.keys()
    unexpected = state.keys() - expected
    if missing or unexpected:
        raise ValueError(f"vocoder state mismatch: missing={sorted(missing)[:8]}, unexpected={sorted(unexpected)[:8]}")
    if len(state) != 194:
        raise ValueError(f"expected 194 tensors after weight-norm removal, found {len(state)}")
    if any(t.dtype != torch.float32 for t in state.values()):
        dtypes = sorted({str(t.dtype) for t in state.values()})
        raise ValueError(f"native V5 vocoder currently requires F32 weights, got {dtypes}")

    for name, tensor in state.items():
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name}: non-finite values")

    shapes = {
        "conv_pre.weight": (512, 100, 7),
        "conv_post.weight": (1, 16, 7),
    }
    for i, (rate, kernel) in enumerate(zip(UPSAMPLE_RATES, UPSAMPLE_KERNELS)):
        shapes[f"ups.{i}.weight"] = (512 >> i, 512 >> (i + 1), kernel)
    for block, kernel in enumerate(RESBLOCK_KERNELS * len(UPSAMPLE_RATES)):
        channels = 512 >> ((block // len(RESBLOCK_KERNELS)) + 1)
        for group in ("convs1", "convs2"):
            for layer in range(3):
                shapes[f"resblocks.{block}.{group}.{layer}.weight"] = (channels, channels, kernel)
    for name, shape in shapes.items():
        if tuple(state[name].shape) != shape:
            raise ValueError(f"{name}: expected shape {shape}, got {tuple(state[name].shape)}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="trusted vocoder.pth checkpoint")
    parser.add_argument("--output", required=True, type=Path, help="destination vocoder.safetensors")
    parser.add_argument("--force", action="store_true", help="overwrite an existing destination")
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists() and not args.force:
        raise FileExistsError(f"destination exists (pass --force to overwrite): {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    state = load_state(source)
    validate_state(state)
    save_file(state, str(output), metadata={
        "schema": "astratts-v5-vocoder-inference-v1",
        "component": "vocoder_48k",
        "architecture": "GPT-SoVITS-V5-Generator",
        "format": "pt",
        "source_sha256": sha256_file(source),
        "output_sampling_rate": "48000",
        "upsample_factor": "480",
    })
    print(f"saved {output}: {len(state)} F32 tensors, {output.stat().st_size:,} bytes")
    print(f"source_sha256={sha256_file(source)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
