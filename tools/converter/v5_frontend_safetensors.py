"""Extract the trusted v5_frontend.onnx STFT windows and mel filter bank into safetensors.

v5_frontend.onnx is a weightless graph (no initializers): the Hann windows and mel filter bank
are embedded as Constant nodes. This offline helper validates their shapes and writes them to a
safetensors bundle so the native C# frontend can run the same reflect-pad STFT + mel pipeline.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
try:
    from safetensors.numpy import save_file
except ImportError:  # bundled runtime may not ship safetensors
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
    from _safetensors_compat import save_file

EXPECTED_SHAPES = {
    (2048,): "spec_window",
    (1280,): "mel_window",
    (100, 641): "mel_filter",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="trusted v5_frontend.onnx graph")
    parser.add_argument("--output", required=True, type=Path, help="destination v5_frontend.safetensors")
    parser.add_argument("--force", action="store_true", help="overwrite an existing destination")
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists() and not args.force:
        raise FileExistsError(f"destination exists (pass --force to overwrite): {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    model = onnx.load(str(source))
    if len(model.graph.initializer) != 0:
        raise ValueError(f"expected a weightless v5_frontend graph, found {len(model.graph.initializer)} initializers")

    tensors: dict[str, np.ndarray] = {}
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        for attribute in node.attribute:
            if attribute.name != "value" or attribute.type != onnx.AttributeProto.TENSOR:
                continue
            array = numpy_helper.to_array(attribute.t)
            shape = tuple(int(d) for d in array.shape)
            if shape not in EXPECTED_SHAPES:
                continue
            name = EXPECTED_SHAPES[shape]
            if name in tensors:
                raise ValueError(f"duplicate {name} constant in graph")
            converted = np.ascontiguousarray(array.astype(np.float32))
            if not np.isfinite(converted).all():
                raise ValueError(f"{name}: non-finite values")
            if name == "mel_filter" and (converted < 0).any():
                raise ValueError("mel_filter contains negative values")
            if name in ("spec_window", "mel_window") and (converted < 0).any():
                raise ValueError(f"{name} contains negative values")
            tensors[name] = converted

    missing = sorted(set(EXPECTED_SHAPES.values()) - set(tensors))
    if missing:
        raise ValueError(f"v5_frontend graph is missing constants: {missing}")
    if len(tensors) != len(EXPECTED_SHAPES):
        raise ValueError(f"expected {len(EXPECTED_SHAPES)} canonical tensors, got {len(tensors)}")

    save_file(tensors, str(output), metadata={
        "schema": "astratts-v5-frontend-inference-v1",
        "component": "v5_frontend",
        "architecture": "GPT-SoVITS-V5-STFT-MelFrontend",
        "format": "onnx-extracted",
        "spec_fft": "2048",
        "spec_hop": "640",
        "spec_pad": "704",
        "mel_fft": "1280",
        "mel_hop": "320",
        "mel_pad": "480",
        "source_sha256": sha256_file(source),
    })
    print(f"saved {output}: {len(tensors)} F32 tensors, {output.stat().st_size:,} bytes")
    print(f"source_sha256={sha256_file(source)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
