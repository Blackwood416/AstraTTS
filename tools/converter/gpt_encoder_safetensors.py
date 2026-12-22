"""Extract the trusted gpt_encoder.onnx weights into a native safetensors bundle.

The graph is a 24-layer GPT text encoder (hidden 512, 16 heads x 32, FFN 2048, ReLU,
text vocab 732, audio/prompt vocab 1025, predict vocab 1025, cache length 2000). Weights
are F32 initializers; the four anonymous per-layer MatMul weights are mapped through the
consuming MatMul node names (/MatMul, /MatMul_{6n+3}, /MatMul_{6n+4}, /MatMul_{6n+5}),
and the [4000, 512] sinusoidal position table is extracted from its Constant node.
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

LAYERS = 24
HIDDEN = 512
HEADS = 16
HEAD_DIM = 32
FFN = 2048
TEXT_VOCAB = 732
AUDIO_VOCAB = 1025
PREDICT_VOCAB = 1025
MAX_POS = 4000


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
    parser.add_argument("--source", required=True, type=Path, help="trusted gpt_encoder.onnx graph")
    parser.add_argument("--output", required=True, type=Path, help="destination gpt_encoder.safetensors")
    parser.add_argument("--force", action="store_true", help="overwrite an existing destination")
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists() and not args.force:
        raise FileExistsError(f"destination exists (pass --force to overwrite): {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    model = onnx.load(str(source), load_external_data=False)
    graph = model.graph
    initializers = {tensor.name: tensor for tensor in graph.initializer}

    tensors: dict[str, np.ndarray] = {}
    used: set[str] = set()

    def take(init_name: str, out_name: str, expected_shape: tuple[int, ...]) -> None:
        if init_name not in initializers:
            raise ValueError(f"{out_name}: missing initializer {init_name}")
        tensor = initializers[init_name]
        if tuple(tensor.dims) != expected_shape:
            raise ValueError(f"{out_name}: expected {expected_shape}, got {tuple(tensor.dims)}")
        used.add(init_name)
        tensors[out_name] = to_f32(tensor, init_name)

    def matmul_weight(node_name: str, expected_shape: tuple[int, ...], out_name: str) -> None:
        for node in graph.node:
            if node.op_type == "MatMul" and node.name == node_name:
                if len(node.input) < 2 or node.input[1] not in initializers:
                    raise ValueError(f"{node_name}: second input is not an initializer")
                take(node.input[1], out_name, expected_shape)
                return
        raise ValueError(f"MatMul node not found: {node_name}")

    # Sinusoidal position table stored as a Constant node (not an initializer).
    pos_table = None
    for node in graph.node:
        if node.op_type == "Constant" and node.name == "/ar_text_position/Constant_2":
            pos_table = numpy_helper.to_array(node.attribute[0].t).astype(np.float32, copy=False)
            break
    if pos_table is None or pos_table.shape != (1, MAX_POS, HIDDEN):
        raise ValueError(f"unexpected position table: {None if pos_table is None else pos_table.shape}")
    tensors["position_table"] = np.ascontiguousarray(pos_table.reshape(MAX_POS, HIDDEN))
    if not np.isfinite(tensors["position_table"]).all():
        raise ValueError("position_table: non-finite values")

    take("t2s_model.model.ar_text_position.alpha", "text_alpha", (1,))
    take("t2s_model.model.ar_audio_position.alpha", "audio_alpha", (1,))
    take("t2s_model.model.ar_text_embedding.word_embeddings.weight",
         "text_embedding", (TEXT_VOCAB, HIDDEN))
    take("t2s_model.model.ar_audio_embedding.word_embeddings.weight",
         "audio_embedding", (AUDIO_VOCAB, HIDDEN))
    matmul_weight("/bert_proj/MatMul", (1024, HIDDEN), "bert_proj.weight")
    take("t2s_model.model.bert_proj.bias", "bert_proj.bias", (HIDDEN,))
    matmul_weight("/ar_predict_layer/MatMul", (HIDDEN, PREDICT_VOCAB), "predict.weight")

    for n in range(LAYERS):
        base = f"t2s_model.model.h.layers.{n}"
        out = f"layers.{n}"
        mm_base = 6 * n
        in_proj_node = "/MatMul" if n == 0 else f"/MatMul_{mm_base}"
        matmul_weight(in_proj_node, (HIDDEN, 3 * HIDDEN), f"{out}.in_proj.weight")
        matmul_weight(f"/MatMul_{mm_base + 3}", (HIDDEN, HIDDEN), f"{out}.out_proj.weight")
        matmul_weight(f"/MatMul_{mm_base + 4}", (HIDDEN, FFN), f"{out}.linear1.weight")
        matmul_weight(f"/MatMul_{mm_base + 5}", (FFN, HIDDEN), f"{out}.linear2.weight")
        take(f"{base}.self_attn.in_proj_bias", f"{out}.in_proj.bias", (3 * HIDDEN,))
        take(f"{base}.self_attn.out_proj.bias", f"{out}.out_proj.bias", (HIDDEN,))
        take(f"{base}.linear1.bias", f"{out}.linear1.bias", (FFN,))
        take(f"{base}.linear2.bias", f"{out}.linear2.bias", (HIDDEN,))
        take(f"{base}.norm1.weight", f"{out}.norm1.weight", (HIDDEN,))
        take(f"{base}.norm1.bias", f"{out}.norm1.bias", (HIDDEN,))
        take(f"{base}.norm2.weight", f"{out}.norm2.weight", (HIDDEN,))
        take(f"{base}.norm2.bias", f"{out}.norm2.bias", (HIDDEN,))

    expected_count = 8 + LAYERS * 12
    if len(tensors) != expected_count:
        raise ValueError(f"expected {expected_count} canonical tensors, got {len(tensors)}")
    unused = sorted(set(initializers) - used)
    if unused:
        raise ValueError(f"unused initializers in gpt_encoder.onnx: {unused[:8]}")

    save_file(tensors, str(output), metadata={
        "schema": "astratts-gpt-encoder-inference-v1",
        "component": "gpt_encoder",
        "architecture": "GPT-SoVITS-V2/V5-AR-Text-Encoder",
        "format": "onnx-extracted",
        "source_sha256": sha256_file(source),
    })
    print(f"saved {output}: {len(tensors)} F32 tensors, {output.stat().st_size:,} bytes")
    print(f"source_sha256={sha256_file(source)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
