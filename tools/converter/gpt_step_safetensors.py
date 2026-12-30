"""Extract the trusted gpt_step.onnx (quantized GPT step) into a native safetensors bundle.

The graph stores 97 MatMulInteger weights as symmetric int8 tensors with per-output-channel
scales (all zero_points are 0), plus F32 embeddings/biases/LayerNorm weights and the
[4000,512] sinusoidal position table. Quantized weights are transposed to [out, in] so the
native GEMV reads each output channel contiguously.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
FFN = 2048
AUDIO_VOCAB = 1025
PREDICT_VOCAB = 1025
MAX_POS = 4000


_PASSTHROUGH_OPS = frozenset({"Cast", "Mul", "Reshape", "Transpose", "Squeeze", "Unsqueeze", "DequantizeLinear"})


def _build_consumers(nodes) -> dict[str, list]:
    consumers: dict[str, list] = {}
    for node in nodes:
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(node)
    return consumers


def _validate_position_table(
    pos: np.ndarray,
    output_name: str,
    consumers: dict[str, list],
) -> None:
    if not np.isfinite(pos).all():
        raise ValueError("position_table: non-finite values")
    max_abs = float(np.abs(pos).max())
    if max_abs > 1.0 + 1e-5:
        raise ValueError(f"position_table: sinusoidal values out of [-1, 1] range (max abs {max_abs:.6g})")
    if max_abs < 0.99:
        raise ValueError(f"position_table: unexpectedly small sinusoidal amplitude (max abs {max_abs:.6g})")
    if pos.shape[0] > 1 and bool(np.allclose(pos[0], pos[1])):
        raise ValueError("position_table: consecutive position rows are identical")
    if not consumers.get(output_name):
        raise ValueError(f"position_table: constant output {output_name!r} has no consuming nodes in graph")


def _verify_linear_consumer(
    node,
    expected_bias: str | None,
    consumers: dict[str, list],
    graph_outputs: set[str],
    cast_source: dict[str, str] | None = None,
) -> None:
    if not node.output:
        raise ValueError(f"{node.name}: node has no output")
    out_name = node.output[0]
    direct = consumers.get(out_name, [])
    if expected_bias is None:
        if not direct and out_name not in graph_outputs:
            raise ValueError(f"{node.name}: output {out_name!r} is neither consumed nor a graph output")
        return

    if not direct:
        raise ValueError(f"{node.name}: output {out_name!r} has no consuming nodes")
    expected_biases = {expected_bias, f"{expected_bias}__fp16"}
    frontier = list(direct)
    visited: set[int] = set()
    for _ in range(6):
        next_frontier = []
        for consumer in frontier:
            cid = id(consumer)
            if cid in visited:
                continue
            visited.add(cid)
            if consumer.op_type == "Add" and any(
                inp in expected_biases or (cast_source is not None and cast_source.get(inp) in expected_biases)
                for inp in consumer.input
            ):
                return
            if consumer.op_type in _PASSTHROUGH_OPS:
                for out in consumer.output:
                    next_frontier.extend(consumers.get(out, []))
        frontier = next_frontier
    raise ValueError(
        f"{node.name}: output {out_name!r} does not reach Add consumer with bias {expected_bias!r}"
    )


def symmetric_per_channel_quantize_int8(weight_in_out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel int8 quantization for ONNX MatMulInteger ``[in, out]`` weights."""
    if weight_in_out.ndim != 2:
        raise ValueError(f"expected 2D weight for int8 quantization, got shape {weight_in_out.shape}")
    w = np.asarray(weight_in_out, dtype=np.float32)
    if not np.isfinite(w).all():
        raise ValueError("non-finite values in weight before int8 quantization")
    max_abs = np.max(np.abs(w), axis=0)
    scale = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scale[None, :]), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scale)


def get_linear_mappings(quantized: bool) -> list[tuple[str, str, str, int, int]]:
    """Return the 97 linear projection mappings for gpt_step.onnx.

    Each tuple is ``(node_name, canonical_out_prefix, pt_state_dict_key, expected_in, expected_out)``.
    """
    mappings: list[tuple[str, str, str, int, int]] = []
    suffix = "_quant" if quantized else ""
    for n in range(LAYERS):
        out = f"layers.{n}"
        mm_base = 6 * n
        in_proj_node = f"/MatMul{suffix}" if n == 0 else f"/MatMul_{mm_base}{suffix}"
        mappings.extend([
            (in_proj_node, f"{out}.in_proj", f"h.layers.{n}.self_attn.in_proj_weight", HIDDEN, 3 * HIDDEN),
            (f"/MatMul_{mm_base + 3}{suffix}", f"{out}.out_proj", f"h.layers.{n}.self_attn.out_proj.weight", HIDDEN, HIDDEN),
            (f"/MatMul_{mm_base + 4}{suffix}", f"{out}.linear1", f"h.layers.{n}.linear1.weight", HIDDEN, FFN),
            (f"/MatMul_{mm_base + 5}{suffix}", f"{out}.linear2", f"h.layers.{n}.linear2.weight", FFN, HIDDEN),
        ])
    mappings.append((
        f"/ar_predict_layer/MatMul{suffix}",
        "predict",
        "ar_predict_layer.weight",
        HIDDEN,
        PREDICT_VOCAB,
    ))
    return mappings


def _load_provenance_metadata(provenance_json: Path | None, component: str, ckpt_kind: str) -> dict[str, str]:
    if provenance_json is None:
        return {}
    try:
        data = json.loads(provenance_json.read_text(encoding="utf-8"))
    except Exception:
        return {}
    prov = data.get("provenance") if isinstance(data, dict) else None
    if not isinstance(prov, dict):
        return {}
    extra: dict[str, str] = {}
    ckpt = (prov.get("checkpoints") or {}).get(ckpt_kind)
    if isinstance(ckpt, dict) and isinstance(ckpt.get("sha256"), str):
        extra["checkpoint_sha256"] = ckpt["sha256"]
    injected = (prov.get("injected_tensors") or {}).get(component)
    if isinstance(injected, dict):
        if "matched" in injected:
            extra["injected_tensors"] = str(injected["matched"])
        if "anonymous_matched" in injected:
            extra["anonymous_injected_tensors"] = str(injected["anonymous_matched"])
    sv = prov.get("sv_emb")
    if isinstance(sv, dict):
        if isinstance(sv.get("source"), str):
            extra["sv_emb_source"] = sv["source"]
        if isinstance(sv.get("sha256"), str):
            extra["sv_emb_sha256"] = sv["sha256"]
    return extra


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="trusted gpt_step.onnx graph")
    parser.add_argument("--output", required=True, type=Path, help="destination gpt_step.safetensors")
    parser.add_argument("--force", action="store_true", help="overwrite an existing destination")
    parser.add_argument("--provenance-json", type=Path, default=None, help="optional config.json with V2 provenance")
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
    cast_source = {
        node.output[0]: node.input[0]
        for node in graph.node
        if node.op_type == "Cast" and node.input and node.output and node.input[0] in initializers
    }

    consumers = _build_consumers(graph.node)
    graph_outputs = {out.name for out in graph.output}

    tensors: dict[str, np.ndarray] = {}
    used: set[str] = set()

    def resolve_init(name: str) -> str | None:
        if name in initializers:
            return name
        if name in cast_source:
            return cast_source[name]
        fp16_name = name + "__fp16"
        if fp16_name in initializers:
            return fp16_name
        return None

    def to_f32(name: str, expected_shape: tuple[int, ...]) -> np.ndarray:
        resolved = resolve_init(name)
        if resolved is None:
            raise ValueError(f"missing initializer {name}")
        tensor = initializers[resolved]
        if tuple(tensor.dims) != expected_shape:
            raise ValueError(f"{resolved}: expected {expected_shape}, got {tuple(tensor.dims)}")
        arr = numpy_helper.to_array(tensor)
        if arr.dtype not in (np.float16, np.float32):
            raise ValueError(f"{resolved}: expected FP16/FP32, got {arr.dtype}")
        arr = np.ascontiguousarray(arr.astype(np.float32, copy=False))
        if not np.isfinite(arr).all():
            raise ValueError(f"{resolved}: non-finite values")
        used.add(resolved)
        return arr

    def take_f32(name: str, out_name: str, expected_shape: tuple[int, ...]) -> None:
        tensors[out_name] = to_f32(name, expected_shape)

    def take_quant(
        node_name: str,
        out_name: str,
        expected_in: int,
        expected_out: int,
        expected_bias: str | None = None,
    ) -> None:
        node = next((n for n in graph.node if n.op_type == "MatMulInteger" and n.name == node_name), None)
        if node is None:
            raise ValueError(f"MatMulInteger node not found: {node_name}")
        _verify_linear_consumer(node, expected_bias, consumers, graph_outputs, cast_source)
        q_name = node.input[1]
        if not q_name.endswith("_quantized"):
            raise ValueError(f"{node_name}: unexpected quantized weight name {q_name}")
        base = q_name[: -len("_quantized")]
        scale_name = base + "_scale"
        zp_name = base + "_zero_point"
        if q_name not in initializers or scale_name not in initializers or zp_name not in initializers:
            raise ValueError(f"{node_name}: missing quantized tensors for {base}")
        q = numpy_helper.to_array(initializers[q_name])
        if q.dtype != np.int8 or q.shape != (expected_in, expected_out):
            raise ValueError(f"{q_name}: expected int8 {(expected_in, expected_out)}, got {q.dtype} {q.shape}")
        scale = numpy_helper.to_array(initializers[scale_name])
        if scale.dtype != np.float32 or scale.shape != (expected_out,):
            raise ValueError(f"{scale_name}: unexpected shape/dtype {scale.shape} {scale.dtype}")
        if not np.isfinite(scale).all():
            raise ValueError(f"{scale_name}: non-finite values")
        zp = numpy_helper.to_array(initializers[zp_name])
        if zp.size != expected_out or np.any(zp != 0):
            raise ValueError(f"{zp_name}: only symmetric (zero) quantization is supported")
        used.update((q_name, scale_name, zp_name))
        tensors[out_name + ".weight"] = np.ascontiguousarray(q.T)  # [out, in] int8
        tensors[out_name + ".scale"] = np.ascontiguousarray(scale)

    def take_dense(
        node_name: str,
        out_name: str,
        expected_in: int,
        expected_out: int,
        expected_bias: str | None = None,
    ) -> None:
        node = next((n for n in graph.node if n.op_type == "MatMul" and n.name == node_name), None)
        if node is None:
            raise ValueError(f"MatMul node not found: {node_name}")
        _verify_linear_consumer(node, expected_bias, consumers, graph_outputs, cast_source)
        raw_w_name = node.input[1] if len(node.input) >= 2 else ""
        w_name = raw_w_name if raw_w_name in initializers else cast_source.get(raw_w_name)
        if w_name is None:
            raise ValueError(f"{node_name}: weight {raw_w_name} is not an initializer")
        w = numpy_helper.to_array(initializers[w_name])
        if w.dtype not in (np.float16, np.float32) or w.shape != (expected_in, expected_out):
            raise ValueError(f"{w_name}: expected FP16/FP32 {(expected_in, expected_out)}, got {w.dtype} {w.shape}")
        w = np.ascontiguousarray(w.astype(np.float32, copy=False))
        if not np.isfinite(w).all():
            raise ValueError(f"{w_name}: non-finite values")
        used.add(w_name)
        # Native F32 GEMV reads each output row contiguously.
        tensors[out_name + ".weight"] = np.ascontiguousarray(w.T)  # [out, in] F32

    quantized_graph = any(n.op_type == "MatMulInteger" for n in graph.node)
    take_weight = take_quant if quantized_graph else take_dense

    pos_table = None
    pos_output_name = None
    for node in graph.node:
        if node.op_type == "Constant" and node.output[0] == "/Constant_52_output_0":
            pos_table = numpy_helper.to_array(node.attribute[0].t).astype(np.float32, copy=False)
            pos_output_name = node.output[0]
            break
    if pos_table is None or pos_table.shape != (1, MAX_POS, HIDDEN):
        raise ValueError(f"unexpected position table: {None if pos_table is None else pos_table.shape}")
    tensors["position_table"] = np.ascontiguousarray(pos_table.reshape(MAX_POS, HIDDEN))
    _validate_position_table(tensors["position_table"], pos_output_name, consumers)

    take_f32("t2s_model.model.ar_audio_position.alpha", "audio_alpha", (1,))
    take_f32("t2s_model.model.ar_audio_embedding.word_embeddings.weight",
             "audio_embedding", (AUDIO_VOCAB, HIDDEN))

    for n in range(LAYERS):
        base = f"t2s_model.model.h.layers.{n}"
        out = f"layers.{n}"
        mm_base = 6 * n
        in_proj_node = "/MatMul_quant" if (quantized_graph and n == 0) else ("/MatMul" if n == 0 else f"/MatMul_{mm_base}_quant" if quantized_graph else f"/MatMul_{mm_base}")
        take_weight(in_proj_node, f"{out}.in_proj", HIDDEN, 3 * HIDDEN, expected_bias=f"{base}.self_attn.in_proj_bias")
        take_weight(f"/MatMul_{mm_base + 3}_quant" if quantized_graph else f"/MatMul_{mm_base + 3}", f"{out}.out_proj", HIDDEN, HIDDEN, expected_bias=f"{base}.self_attn.out_proj.bias")
        take_weight(f"/MatMul_{mm_base + 4}_quant" if quantized_graph else f"/MatMul_{mm_base + 4}", f"{out}.linear1", HIDDEN, FFN, expected_bias=f"{base}.linear1.bias")
        take_weight(f"/MatMul_{mm_base + 5}_quant" if quantized_graph else f"/MatMul_{mm_base + 5}", f"{out}.linear2", FFN, HIDDEN, expected_bias=f"{base}.linear2.bias")
        take_f32(f"{base}.self_attn.in_proj_bias", f"{out}.in_proj.bias", (3 * HIDDEN,))
        take_f32(f"{base}.self_attn.out_proj.bias", f"{out}.out_proj.bias", (HIDDEN,))
        take_f32(f"{base}.linear1.bias", f"{out}.linear1.bias", (FFN,))
        take_f32(f"{base}.linear2.bias", f"{out}.linear2.bias", (HIDDEN,))
        take_f32(f"{base}.norm1.weight", f"{out}.norm1.weight", (HIDDEN,))
        take_f32(f"{base}.norm1.bias", f"{out}.norm1.bias", (HIDDEN,))
        take_f32(f"{base}.norm2.weight", f"{out}.norm2.weight", (HIDDEN,))
        take_f32(f"{base}.norm2.bias", f"{out}.norm2.bias", (HIDDEN,))

    take_weight("/ar_predict_layer/MatMul_quant" if quantized_graph else "/ar_predict_layer/MatMul", "predict", HIDDEN, PREDICT_VOCAB)

    expected_count = 3 + LAYERS * (16 if quantized_graph else 12) + (2 if quantized_graph else 1)
    if len(tensors) != expected_count:
        raise ValueError(f"expected {expected_count} canonical tensors, got {len(tensors)}")
    unused = sorted(set(initializers) - used)
    if unused:
        raise ValueError(f"unused initializers in gpt_step.onnx: {unused[:8]}")

    schema = "astratts-gpt-step-inference-v1" if quantized_graph else "astratts-gpt-step-f32-inference-v1"
    metadata = {
        "schema": schema,
        "component": "gpt_step",
        "architecture": "GPT-SoVITS-V2/V5-AR-Step",
        "format": "onnx-extracted",
        "source_sha256": sha256_file(source),
    }
    metadata.update(_load_provenance_metadata(args.provenance_json, "gpt_step", "gpt"))
    save_file(tensors, str(output), metadata=metadata)
    print(f"saved {output}: {len(tensors)} tensors ({'I8/F32' if quantized_graph else 'F32'}), {output.stat().st_size:,} bytes")
    print(f"source_sha256={sha256_file(source)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
