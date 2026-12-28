"""Convert a trusted GPT-SoVITS V5 vocoder checkpoint or ONNX graph to the native runtime bundle.

This is an offline conversion helper; the C# runtime reads only the resulting safetensors
file and does not execute Python or ONNX for the vocoder.
"""
from __future__ import annotations

import argparse
import hashlib
import pickle
import sys
from pathlib import Path
from typing import Any, Mapping

UPSAMPLE_RATES = (10, 6, 2, 2, 2)
UPSAMPLE_KERNELS = (20, 12, 4, 4, 4)
RESBLOCK_KERNELS = (3, 7, 11)

_ALLOWED_FLOATING_DTYPES = frozenset({
    "float16",
    "bfloat16",
    "float32",
    "torch.float16",
    "torch.bfloat16",
    "torch.float32",
})


def _save_safetensors(tensors: Mapping[str, Any], output: Path, metadata: Mapping[str, str]) -> None:
    try:
        from safetensors.numpy import save_file
    except ImportError:  # bundled runtime may not ship safetensors
        converter_dir = str(Path(__file__).resolve().parent)
        if converter_dir not in sys.path:
            sys.path.insert(0, converter_dir)
        from _safetensors_compat import save_file
    save_file(tensors, str(output), metadata=metadata)


def _expected_shapes() -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {
        "conv_pre.weight": (512, 100, 7),
        "conv_pre.bias": (512,),
        "conv_post.weight": (1, 16, 7),
        "conv_post.bias": (1,),
    }
    for i, (_rate, kernel) in enumerate(zip(UPSAMPLE_RATES, UPSAMPLE_KERNELS)):
        shapes[f"ups.{i}.weight"] = (512 >> i, 512 >> (i + 1), kernel)
        shapes[f"ups.{i}.bias"] = (512 >> (i + 1),)
    for block, kernel in enumerate(RESBLOCK_KERNELS * len(UPSAMPLE_RATES)):
        channels = 512 >> ((block // len(RESBLOCK_KERNELS)) + 1)
        for group in ("convs1", "convs2"):
            for layer in range(3):
                shapes[f"resblocks.{block}.{group}.{layer}.weight"] = (channels, channels, kernel)
                shapes[f"resblocks.{block}.{group}.{layer}.bias"] = (channels,)
    return shapes


def load_state(path: Path, *, allow_unsafe_pickle: bool = False) -> dict[str, Any]:
    """Load a trusted local PyTorch vocoder checkpoint (.pth/.pt).

    Enforces ``weights_only=True`` by default. Falling back to ``weights_only=False``
    requires explicit CLI opt-in via ``--allow-unsafe-pickle``.
    """
    import torch

    converter_dir = str(Path(__file__).resolve().parent)
    if converter_dir not in sys.path:
        sys.path.insert(0, converter_dir)
    from _safe_torch_load import safe_torch_load

    checkpoint = safe_torch_load(
        path,
        map_location="cpu",
        allow_unsafe_pickle=allow_unsafe_pickle,
        patch_pk_header=False,
        desc="vocoder checkpoint",
    )

    state = (
        checkpoint.get("weight")
        if isinstance(checkpoint, dict) and isinstance(checkpoint.get("weight"), dict)
        else checkpoint
    )
    if not isinstance(state, dict) or not state:
        raise TypeError("expected a non-empty vocoder state_dict")
    if any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise TypeError("vocoder state_dict contains non-tensor entries")
    return {str(key): value.detach().cpu().contiguous() for key, value in state.items()}


def load_onnx_state(path: Path) -> dict[str, Any]:
    """Load vocoder initializers from an exported ``vocoder_48k.onnx`` graph."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(path))
    state: dict[str, Any] = {}
    for init in model.graph.initializer:
        name = str(init.name)
        if name.startswith("gen."):
            name = name[len("gen."):]
        if name in state:
            raise ValueError(f"duplicate vocoder ONNX initializer after prefix stripping: {name}")
        state[name] = numpy_helper.to_array(init)
    if not state:
        raise ValueError(f"vocoder ONNX graph contains no initializers: {path}")
    return state


def _to_f32_array(name: str, value: Any) -> Any:
    import numpy as np

    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        dtype_name = str(getattr(value, "dtype", ""))
        if dtype_name not in _ALLOWED_FLOATING_DTYPES:
            raise ValueError(f"{name}: native V5 vocoder requires FP16/BF16/FP32 weights, got {dtype_name}")
        # Cast in PyTorch before .numpy() so bfloat16 tensors convert cleanly.
        tensor = value.detach().cpu()
        if dtype_name not in ("torch.float32", "float32"):
            tensor = tensor.float()
        arr = np.ascontiguousarray(tensor.contiguous().numpy(), dtype=np.float32)
    else:
        dtype = getattr(value, "dtype", None)
        dtype_name = getattr(dtype, "name", str(dtype))
        if dtype_name not in _ALLOWED_FLOATING_DTYPES:
            raise ValueError(f"{name}: native V5 vocoder requires FP16/BF16/FP32 weights, got {dtype_name}")
        arr = np.ascontiguousarray(value.astype(np.float32))

    if not np.isfinite(arr).all():
        raise ValueError(f"{name}: contains non-finite values (NaN or Inf)")
    return arr


def validate_state(state: Mapping[str, Any]) -> dict[str, Any]:
    weight_norm_keys = sorted(k for k in state.keys() if k.endswith((".weight_g", ".weight_v")))
    if weight_norm_keys:
        raise ValueError(
            "vocoder state still contains weight-norm tensors (call remove_weight_norm() first): "
            f"{weight_norm_keys[:8]}"
        )

    shapes = _expected_shapes()
    expected = set(shapes.keys())
    missing = expected - state.keys()
    unexpected = state.keys() - expected
    if missing or unexpected:
        raise ValueError(f"vocoder state mismatch: missing={sorted(missing)[:8]}, unexpected={sorted(unexpected)[:8]}")
    if len(state) != 194:
        raise ValueError(f"expected 194 tensors after weight-norm removal, found {len(state)}")

    validated: dict[str, Any] = {}
    for name, expected_shape in shapes.items():
        arr = _to_f32_array(name, state[name])
        if tuple(arr.shape) != expected_shape:
            raise ValueError(f"{name}: expected shape {expected_shape}, got {tuple(arr.shape)}")
        validated[name] = arr
    return validated


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="trusted vocoder.pth checkpoint or vocoder_48k.onnx")
    parser.add_argument("--output", required=True, type=Path, help="destination vocoder.safetensors")
    parser.add_argument("--force", action="store_true", help="overwrite an existing destination")
    parser.add_argument("--allow-unsafe-pickle", action="store_true",
                        help="CLI-only opt-in: allow weights_only=False fallback for trusted legacy checkpoints")
    args = parser.parse_args(argv)

    source = args.source.resolve()
    output = args.output.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists() and not args.force:
        raise FileExistsError(f"destination exists (pass --force to overwrite): {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    is_onnx = source.suffix.lower() == ".onnx"
    state = load_onnx_state(source) if is_onnx else load_state(source, allow_unsafe_pickle=args.allow_unsafe_pickle)
    validated = validate_state(state)
    digest = sha256_file(source)
    _save_safetensors(validated, output, metadata={
        "schema": "astratts-v5-vocoder-inference-v1",
        "component": "vocoder_48k",
        "architecture": "GPT-SoVITS-V5-Generator",
        "format": "onnx" if is_onnx else "pt",
        "source_sha256": digest,
        "output_sampling_rate": "48000",
        "upsample_factor": "480",
    })
    print(f"saved {output}: {len(validated)} F32 tensors, {output.stat().st_size:,} bytes")
    print(f"source_sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
