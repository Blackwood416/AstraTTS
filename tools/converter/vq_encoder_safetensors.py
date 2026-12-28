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
try:
    from safetensors.numpy import save_file
except ImportError:  # bundled runtime may not ship safetensors
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
    from _safetensors_compat import save_file

EXPECTED = {
    "ssl_proj.weight": (768, 768, 2),
    "ssl_proj.bias": (768,),
    "codebook": (768, 1024),
}


def _resolve(initializers, names):
    for name in names:
        if name in initializers:
            return name
    raise ValueError(f"missing initializer; looked for {names}")


def _find_by_shape(initializers, used, shape):
    for name, tensor in initializers.items():
        if name not in used and tuple(tensor.dims) == shape:
            return name
    raise ValueError(f"no initializer with shape {shape}")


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
    if len(initializers) != 3:
        raise ValueError(f"vq_encoder expected 3 initializers, got {len(initializers)}")

    # V5 stores FP16 weights with a __fp16 suffix; v2ProPlus stores F32 weights
    # with the original PyTorch names and an anonymous MatMul codebook weight.
    weight_names = [n for n in initializers if n.endswith("ssl_proj.weight") or n.endswith("ssl_proj.weight__fp16")]
    bias_names = [n for n in initializers if n.endswith("ssl_proj.bias") or n.endswith("ssl_proj.bias__fp16")]
    if len(weight_names) != 1 or len(bias_names) != 1:
        raise ValueError(f"unexpected vq_encoder initializers: {sorted(initializers)}")
    used = {weight_names[0], bias_names[0]}
    codebook_name = _find_by_shape(initializers, used, (768, 1024))
    mapping = {
        weight_names[0]: "ssl_proj.weight",
        bias_names[0]: "ssl_proj.bias",
        codebook_name: "quantizer.codebook",
    }
    shapes = {
        weight_names[0]: (768, 768, 2),
        bias_names[0]: (768,),
        codebook_name: (768, 1024),
    }

    tensors: dict[str, np.ndarray] = {}
    for source_name, shape in shapes.items():
        tensor = initializers[source_name]
        if tuple(tensor.dims) != shape:
            raise ValueError(f"{source_name}: expected shape {shape}, got {tuple(tensor.dims)}")
        array = numpy_helper.to_array(tensor)
        if array.dtype not in (np.float16, np.float32):
            raise ValueError(f"{source_name}: expected FP16/FP32, got {array.dtype}")
        converted = np.ascontiguousarray(array.astype(np.float32))
        if not np.isfinite(converted).all():
            raise ValueError(f"{source_name}: non-finite values")
        tensors[mapping[source_name]] = converted

    if len(tensors) != len(EXPECTED):
        raise ValueError(f"expected {len(EXPECTED)} canonical tensors, got {len(tensors)}")
    unused = sorted(set(initializers) - set(shapes))
    if unused:
        raise ValueError(f"unused initializers in vq_encoder.onnx: {unused[:8]}")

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
