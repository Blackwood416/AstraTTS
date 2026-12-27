"""Extract the trusted cfm_cond.onnx weights into a native safetensors bundle.

cfm_cond.onnx stores the DiT text-conditioning weights as FP16 initializers that are cast to
FP32 at the start of the graph, plus one embedded [4096, 512] text position embedding Constant.
This offline helper writes the exact FP32 values consumed by the runtime graph.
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

BLOCKS = 4
CHANNELS = 512
HIDDEN = 1024
POS_SHAPE = (4096, 512)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def to_f32(tensor: onnx.TensorProto, name: str) -> np.ndarray:
    array = numpy_helper.to_array(tensor)
    if array.dtype not in (np.float16, np.float32):
        raise ValueError(f"{name}: expected FP16/FP32, got {array.dtype}")
    converted = np.ascontiguousarray(array.astype(np.float32))
    if not np.isfinite(converted).all():
        raise ValueError(f"{name}: non-finite values")
    return converted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="trusted cfm_cond.onnx graph")
    parser.add_argument("--output", required=True, type=Path, help="destination cfm_cond.safetensors")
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
    cast_source = {
        node.output[0]: node.input[0]
        for node in graph.node
        if node.op_type == "Cast" and node.input and node.input[0] in initializers
    }

    # Map the anonymous MatMul weights by the consumer node that uses them.
    matmul_weights: dict[str, str] = {}
    for node in graph.node:
        if node.op_type != "MatMul":
            continue
        if "pwconv1/MatMul" in node.name or "pwconv2/MatMul" in node.name:
            raw = node.input[1]
            weight_name = cast_source.get(raw, raw)
            if weight_name not in initializers:
                raise ValueError(f"{node.name}: weight {raw} is not an initializer")
            matmul_weights[node.name] = weight_name

    expected_shapes = {
        "dit.input_embed.proj.weight": (1024, 712),
        "dit.input_embed.proj.bias": (1024,),
    }
    for block in range(BLOCKS):
        prefix = f"dit.text_embed.text_blocks.{block}"
        expected_shapes.update({
            f"{prefix}.dwconv.weight": (512, 1, 7),
            f"{prefix}.dwconv.bias": (512,),
            f"{prefix}.norm.weight": (512,),
            f"{prefix}.norm.bias": (512,),
            f"{prefix}.pwconv1.bias": (1024,),
            f"{prefix}.grn.gamma": (1, 1, 1024),
            f"{prefix}.grn.beta": (1, 1, 1024),
            f"{prefix}.pwconv2.bias": (512,),
        })

    tensors: dict[str, np.ndarray] = {}
    used: set[str] = set()
    for name, shape in expected_shapes.items():
        init_name = cast_source.get(name, name)
        if init_name not in initializers:
            raise ValueError(f"{name}: initializer not found (cast source {init_name})")
        tensor = initializers[init_name]
        if tuple(tensor.dims) != shape:
            raise ValueError(f"{name}: expected shape {shape}, got {tuple(tensor.dims)}")
        value = to_f32(tensor, name)
        used.add(init_name)
        short = name.replace("dit.", "").replace("text_embed.text_blocks.", "text_blocks.")
        tensors[short] = value

    # Position embedding: the only large Constant tensor in the graph ([4096, 512]).
    pos_embed = None
    for node in graph.node:
        if node.op_type != "Constant":
            continue
        for attribute in node.attribute:
            if attribute.name != "value" or attribute.type != onnx.AttributeProto.TENSOR:
                continue
            array = numpy_helper.to_array(attribute.t)
            if tuple(int(d) for d in array.shape) == POS_SHAPE:
                if pos_embed is not None:
                    raise ValueError("duplicate position embedding constant")
                pos_embed = np.ascontiguousarray(array.astype(np.float32))
    if pos_embed is None:
        raise ValueError("cfm_cond graph is missing the [4096,512] position embedding constant")
    if not np.isfinite(pos_embed).all():
        raise ValueError("pos_embed: non-finite values")
    tensors["pos_embed"] = pos_embed

    # Validate the anonymous projection weights and rename them into block-local names.
    for block in range(BLOCKS):
        pw1_node = f"/text_embed/text_blocks/text_blocks.{block}/pwconv1/MatMul"
        pw2_node = f"/text_embed/text_blocks/text_blocks.{block}/pwconv2/MatMul"
        if pw1_node not in matmul_weights or pw2_node not in matmul_weights:
            raise ValueError(f"missing pwconv MatMul weight mapping for block {block}")
        pw1_init = matmul_weights[pw1_node]
        pw2_init = matmul_weights[pw2_node]
        pw1 = to_f32(initializers[pw1_init], pw1_init)
        pw2 = to_f32(initializers[pw2_init], pw2_init)
        if pw1.shape != (512, 1024) or pw2.shape != (1024, 512):
            raise ValueError(f"block {block}: unexpected pwconv shapes {pw1.shape} / {pw2.shape}")
        used.update((pw1_init, pw2_init))
        tensors[f"text_blocks.{block}.pwconv1.weight"] = pw1
        tensors[f"text_blocks.{block}.pwconv2.weight"] = pw2

    expected_count = 3 + BLOCKS * 10
    if len(tensors) != expected_count:
        raise ValueError(f"expected {expected_count} canonical tensors, got {len(tensors)}")
    unused = sorted(set(initializers) - used)
    if unused:
        raise ValueError(f"unused initializers in cfm_cond.onnx: {unused[:8]}")

    save_file(tensors, str(output), metadata={
        "schema": "astratts-cfm-cond-inference-v1",
        "component": "cfm_cond",
        "architecture": "GPT-SoVITS-V5-DiT-Condition",
        "format": "onnx-extracted",
        "source_sha256": sha256_file(source),
    })
    print(f"saved {output}: {len(tensors)} F32 tensors, {output.stat().st_size:,} bytes")
    print(f"source_sha256={sha256_file(source)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
