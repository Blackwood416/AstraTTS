"""Extract the trusted ssl.onnx (HuBERT / Wav2Vec2) weights into a native safetensors bundle.

The exported graph stores all weights as FP32 initializers; anonymous projection weights are
identified through the MatMul nodes that consume them. This offline helper validates the exact
210-tensor contract and writes clean, block-local names for the C# SSL encoder.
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

LAYERS = 12
HIDDEN = 768
HEADS = 12
HEAD_DIM = 64
FFN = 3072
FEAT = 512
CONV_KERNELS = (10, 3, 3, 3, 3, 2, 2)
POS_GROUPS = 16


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def to_f32(tensor: onnx.TensorProto, name: str) -> np.ndarray:
    array = numpy_helper.to_array(tensor)
    if array.dtype != np.float32:
        raise ValueError(f"{name}: expected FP32, got {array.dtype}")
    converted = np.ascontiguousarray(array)
    if not np.isfinite(converted).all():
        raise ValueError(f"{name}: non-finite values")
    return converted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="trusted ssl.onnx graph")
    parser.add_argument("--output", required=True, type=Path, help="destination ssl.safetensors")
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
    graph = model.graph
    initializers = {tensor.name: tensor for tensor in graph.initializer}

    matmul_weight: dict[str, str] = {}
    for node in graph.node:
        if node.op_type == "MatMul" and len(node.input) >= 2 and node.input[1] in initializers:
            matmul_weight[node.name] = node.input[1]

    tensors: dict[str, np.ndarray] = {}
    used_initializers: set[str] = set()

    def take(init_name: str, out_name: str, expected_shape: tuple[int, ...]) -> np.ndarray:
        if init_name not in initializers:
            raise ValueError(f"{out_name}: missing initializer {init_name}")
        tensor = initializers[init_name]
        if tuple(tensor.dims) != expected_shape:
            raise ValueError(f"{out_name}: expected {expected_shape}, got {tuple(tensor.dims)}")
        used_initializers.add(init_name)
        value = to_f32(tensor, init_name)
        tensors[out_name] = value
        return value

    # Feature extractor conv layers.
    for i, kernel in enumerate(CONV_KERNELS):
        in_channels = 1 if i == 0 else FEAT
        take(f"model.feature_extractor.conv_layers.{i}.conv.weight",
             f"feature_extractor.conv.{i}.weight", (FEAT, in_channels, kernel))

    # First conv layer's channel affine (InstanceNorm scale/bias are constants 1/0 in the graph).
    norm_mul = matmul_weight.get("/model/feature_extractor/conv_layers.0/layer_norm/Mul")
    if norm_mul is None:
        # Mul node is not a MatMul; look it up by node name directly.
        for node in graph.node:
            if node.name == "/model/feature_extractor/conv_layers.0/layer_norm/Mul":
                norm_mul = node.input[1]
                break
    norm_add = None
    for node in graph.node:
        if node.name == "/model/feature_extractor/conv_layers.0/layer_norm/Add":
            norm_add = node.input[1]
            break
    if norm_mul is None or norm_add is None:
        raise ValueError("could not locate conv_layers.0 layer_norm affine tensors")
    take(norm_mul, "feature_extractor.conv0.norm.weight", (FEAT, 1))
    take(norm_add, "feature_extractor.conv0.norm.bias", (FEAT, 1))
    tensors["feature_extractor.conv0.norm.weight"] = tensors["feature_extractor.conv0.norm.weight"].reshape(FEAT)
    tensors["feature_extractor.conv0.norm.bias"] = tensors["feature_extractor.conv0.norm.bias"].reshape(FEAT)

    take("model.feature_projection.layer_norm.weight", "feature_projection.layer_norm.weight", (FEAT,))
    take("model.feature_projection.layer_norm.bias", "feature_projection.layer_norm.bias", (FEAT,))
    take(matmul_weight["/model/feature_projection/projection/MatMul"],
         "feature_projection.projection.weight", (FEAT, HIDDEN))
    take("model.feature_projection.projection.bias", "feature_projection.projection.bias", (HIDDEN,))

    take("model.encoder.pos_conv_embed.conv.bias", "encoder.pos_conv.bias", (HIDDEN,))
    take("model.encoder.pos_conv_embed.conv.parametrizations.weight.original0",
         "encoder.pos_conv.orig0", (1, 1, 128))
    take("model.encoder.pos_conv_embed.conv.parametrizations.weight.original1",
         "encoder.pos_conv.orig1", (HIDDEN, HIDDEN // POS_GROUPS, 128))
    take("model.encoder.layer_norm.weight", "encoder.layer_norm.weight", (HIDDEN,))
    take("model.encoder.layer_norm.bias", "encoder.layer_norm.bias", (HIDDEN,))

    for n in range(LAYERS):
        base = f"model.encoder.layers.{n}"
        out = f"encoder.layers.{n}"
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            take(matmul_weight[f"/model/encoder/layers.{n}/attention/{proj}/MatMul"],
                 f"{out}.attention.{proj}.weight", (HIDDEN, HIDDEN))
            take(f"{base}.attention.{proj}.bias", f"{out}.attention.{proj}.bias", (HIDDEN,))
        take(f"{base}.layer_norm.weight", f"{out}.layer_norm.weight", (HIDDEN,))
        take(f"{base}.layer_norm.bias", f"{out}.layer_norm.bias", (HIDDEN,))
        take(matmul_weight[f"/model/encoder/layers.{n}/feed_forward/intermediate_dense/MatMul"],
             f"{out}.feed_forward.intermediate.weight", (HIDDEN, FFN))
        take(f"{base}.feed_forward.intermediate_dense.bias", f"{out}.feed_forward.intermediate.bias", (FFN,))
        take(matmul_weight[f"/model/encoder/layers.{n}/feed_forward/output_dense/MatMul"],
             f"{out}.feed_forward.output.weight", (FFN, HIDDEN))
        take(f"{base}.feed_forward.output_dense.bias", f"{out}.feed_forward.output.bias", (HIDDEN,))
        take(f"{base}.final_layer_norm.weight", f"{out}.final_layer_norm.weight", (HIDDEN,))
        take(f"{base}.final_layer_norm.bias", f"{out}.final_layer_norm.bias", (HIDDEN,))

    expected_count = 210
    if len(tensors) != expected_count:
        raise ValueError(f"expected {expected_count} canonical tensors, got {len(tensors)}")
    unused = sorted(set(initializers) - used_initializers)
    if unused:
        raise ValueError(f"unused initializers in ssl.onnx: {unused[:8]}")

    save_file(tensors, str(output), metadata={
        "schema": "astratts-ssl-inference-v1",
        "component": "ssl",
        "architecture": "Wav2Vec2-HuBERT",
        "format": "onnx-extracted",
        "source_sha256": sha256_file(source),
    })
    print(f"saved {output}: {len(tensors)} F32 tensors, {output.stat().st_size:,} bytes")
    print(f"source_sha256={sha256_file(source)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
