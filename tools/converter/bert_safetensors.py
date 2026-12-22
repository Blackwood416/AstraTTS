"""Extract the trusted RoBERTa / BERT ONNX weights into a native safetensors bundle.

Supports both:
  * roberta.onnx (shared/v1_extra/bert/roberta.onnx, FP16 weights, inputs input_ids /
    attention_mask / repeats -> phone_features) - the model used by the V2/V5 text frontend;
  * bert.onnx (model_dir/bert.onnx, FP32 weights, inputs input_ids / attention_mask /
    token_type_ids -> hidden_states) - the encoder exposed by InferenceEngineV2.ExtractBERT.

Both graphs share the same 357 weight values; anonymous MatMul weights are mapped through the
MatMul node names that consume them, so the same canonical tensor names are produced.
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

LAYERS = 22
HIDDEN = 1024
HEADS = 16
HEAD_DIM = 64
FFN = 4096
VOCAB = 21128
MAX_POSITIONS = 512
TOKEN_TYPES = 2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def to_f32(tensor: onnx.TensorProto, name: str) -> np.ndarray:
    array = numpy_helper.to_array(tensor)
    if array.dtype not in (np.float32, np.float16):
        raise ValueError(f"{name}: expected FP32 or FP16, got {array.dtype}")
    converted = np.ascontiguousarray(array, dtype=np.float32)
    if not np.isfinite(converted).all():
        raise ValueError(f"{name}: non-finite values")
    return converted


def canonical_named(name: str) -> str:
    if name.startswith("bert_model.bert."):
        body = name[len("bert_model.bert."):]
    elif name.startswith("bert.bert."):
        body = name[len("bert.bert."):]
    else:
        raise ValueError(f"unexpected named initializer: {name}")
    for old, new in (
        ("embeddings.LayerNorm.", "embeddings.layer_norm."),
        ("attention.output.LayerNorm.", "attention.output.layer_norm."),
        ("output.LayerNorm.", "output.layer_norm."),
    ):
        if old in body:
            body = body.replace(old, new)
    return body


def canonical_matmul(node_name: str) -> str:
    for prefix in ("/bert_model/bert/", "/bert/bert/"):
        if node_name.startswith(prefix):
            body = node_name[len(prefix):]
            break
    else:
        raise ValueError(f"unexpected MatMul node name: {node_name}")
    if body.endswith("/MatMul"):
        body = body[:-len("/MatMul")]
    return body.replace("/", ".") + ".weight"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path,
                        help="trusted roberta.onnx (shared) or bert.onnx (model dir)")
    parser.add_argument("--output", required=True, type=Path, help="destination bert.safetensors")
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

    # Embeddings (named initializers).
    for suffix, shape in (
        ("embeddings.word_embeddings.weight", (VOCAB, HIDDEN)),
        ("embeddings.position_embeddings.weight", (MAX_POSITIONS, HIDDEN)),
        ("embeddings.token_type_embeddings.weight", (TOKEN_TYPES, HIDDEN)),
        ("embeddings.layer_norm.weight", (HIDDEN,)),
        ("embeddings.layer_norm.bias", (HIDDEN,)),
    ):
        init = None
        for prefix in ("bert_model.bert.", "bert.bert."):
            candidate = prefix + suffix.replace("layer_norm", "LayerNorm")
            if candidate in initializers:
                init = candidate
                break
        if init is None:
            raise ValueError(f"missing embedding initializer for {suffix}")
        take(init, suffix, shape)

    # Anonymous MatMul weights mapped through the consuming MatMul node name.
    matmul_weight: dict[str, str] = {}
    for node in graph.node:
        if node.op_type == "MatMul" and len(node.input) >= 2 and node.input[1] in initializers:
            matmul_weight[canonical_matmul(node.name)] = node.input[1]

    def named(prefix: str, suffix: str) -> str:
        for candidate in (
            f"bert_model.bert.{prefix}{suffix}",
            f"bert.bert.{prefix}{suffix}",
        ):
            if candidate in initializers:
                return candidate
        raise ValueError(f"missing named initializer {prefix}{suffix}")

    for n in range(LAYERS):
        base = f"encoder.layer.{n}"
        for proj in ("query", "key", "value"):
            take(matmul_weight[f"{base}.attention.self.{proj}.weight"],
                 f"{base}.attention.self.{proj}.weight", (HIDDEN, HIDDEN))
            take(named(f"encoder.layer.{n}.attention.self.{proj}.", "bias"),
                 f"{base}.attention.self.{proj}.bias", (HIDDEN,))
        take(matmul_weight[f"{base}.attention.output.dense.weight"],
             f"{base}.attention.output.dense.weight", (HIDDEN, HIDDEN))
        take(named(f"encoder.layer.{n}.attention.output.dense.", "bias"),
             f"{base}.attention.output.dense.bias", (HIDDEN,))
        take(named(f"encoder.layer.{n}.attention.output.LayerNorm.", "weight"),
             f"{base}.attention.output.layer_norm.weight", (HIDDEN,))
        take(named(f"encoder.layer.{n}.attention.output.LayerNorm.", "bias"),
             f"{base}.attention.output.layer_norm.bias", (HIDDEN,))
        take(matmul_weight[f"{base}.intermediate.dense.weight"],
             f"{base}.intermediate.dense.weight", (HIDDEN, FFN))
        take(named(f"encoder.layer.{n}.intermediate.dense.", "bias"),
             f"{base}.intermediate.dense.bias", (FFN,))
        take(matmul_weight[f"{base}.output.dense.weight"],
             f"{base}.output.dense.weight", (FFN, HIDDEN))
        take(named(f"encoder.layer.{n}.output.dense.", "bias"),
             f"{base}.output.dense.bias", (HIDDEN,))
        take(named(f"encoder.layer.{n}.output.LayerNorm.", "weight"),
             f"{base}.output.layer_norm.weight", (HIDDEN,))
        take(named(f"encoder.layer.{n}.output.LayerNorm.", "bias"),
             f"{base}.output.layer_norm.bias", (HIDDEN,))

    if len(tensors) != 357:
        raise ValueError(f"expected 357 canonical tensors, got {len(tensors)}")
    unused = sorted(set(initializers) - used)
    if unused:
        raise ValueError(f"unused initializers in {source.name}: {unused[:8]}")

    save_file(tensors, str(output), metadata={
        "schema": "astratts-bert-inference-v1",
        "component": "bert",
        "architecture": "RoBERTa-large",
        "format": "onnx-extracted",
        "source_sha256": sha256_file(source),
    })
    print(f"saved {output}: {len(tensors)} F32 tensors, {output.stat().st_size:,} bytes")
    print(f"source_sha256={sha256_file(source)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
