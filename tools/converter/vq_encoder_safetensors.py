"""Extract the trusted vq_encoder.onnx weights into a native safetensors bundle.

The exported graph stores the three weights as FP16 initializers that the ONNX graph casts to
FP32 before use. This offline helper writes the exact FP32 values consumed by the runtime graph
to a safetensors file with an AstraTTS bundle contract, so the C# VQ encoder needs no ONNX.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from safetensors.numpy import save_file

EXPECTED = {
    "ssl_proj.weight__fp16": (768, 768, 2),
    "ssl_proj.bias__fp16": (768,),
    "onnx::MatMul_53__fp16": (768, 1024),
}
RENAMED = {
    "ssl_proj.weight__fp16": "ssl_proj.weight",
    "ssl_proj.bias__fp16": "ssl_proj.bias",
    "onnx::MatMul_53__fp16": "quantizer.codebook",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="trusted vq_encoder.onnx graph")
    parser.add_argument("--output", required=True, type=Path, help="destination vq_encoder.safetensors")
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
    initializers = {tensor.name: tensor for tensor in model.graph.initializer}
    if set(initializers) != set(EXPECTED):
        missing = sorted(set(EXPECTED) - set(initializers))
        unexpected = sorted(set(initializers) - set(EXPECTED))
        raise ValueError(f"vq_encoder initializer mismatch: missing={missing}, unexpected={unexpected}")

    tensors: dict[str, np.ndarray] = {}
    for source_name, shape in EXPECTED.items():
        tensor = initializers[source_name]
        if tuple(tensor.dims) != shape:
            raise ValueError(f"{source_name}: expected shape {shape}, got {tuple(tensor.dims)}")
        array = numpy_helper.to_array(tensor)
        if array.dtype not in (np.float16, np.float32):
            raise ValueError(f"{source_name}: expected FP16/FP32, got {array.dtype}")
        converted = np.ascontiguousarray(array.astype(np.float32))
        if not np.isfinite(converted).all():
            raise ValueError(f"{source_name}: non-finite values")
        tensors[RENAMED[source_name]] = converted

    save_file(tensors, str(output), metadata={
        "schema": "astratts-vq-encoder-inference-v1",
        "component": "vq_encoder",
        "architecture": "GPT-SoVITS-VQEncoder",
        "format": "onnx-extracted",
        "source_sha256": sha256_file(source),
    })
    print(f"saved {output}: {len(tensors)} F32 tensors, {output.stat().st_size:,} bytes")
    print(f"source_sha256={sha256_file(source)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
