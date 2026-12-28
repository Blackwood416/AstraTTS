"""Extract the trusted cfm_step.onnx (V5 22-layer DiT) into a native safetensors bundle.

Weights are FP16 (cast to FP32 by Cast nodes) or FP32 in the ONNX graph; anonymous MatMul
weights are mapped through their consuming MatMul nodes. Gemm weights (time MLP / AdaLN /
norm_out) keep their ONNX [out, in] layout for the native matrix-vector path; MatMul weights
stay [in, out]. input_embed.proj keeps only columns 0:100 (the x projection; columns 100:712
are used by cfm_cond's static conditioning).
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

BLOCKS = 22
HIDDEN = 1024
HEADS = 16
HEAD_DIM = 64
FFN = 2048
MEL = 100


_PASSTHROUGH_OPS = frozenset({"Cast", "Reshape", "Transpose", "Unsqueeze", "Squeeze"})


def _build_consumers(nodes) -> dict[str, list]:
    consumers: dict[str, list] = {}
    for node in nodes:
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(node)
    return consumers


def _validate_frequency_constant(
    name: str,
    arr: np.ndarray,
    output_name: str,
    consumers: dict[str, list],
) -> None:
    if not np.isfinite(arr).all():
        raise ValueError(f"{name}: non-finite values")
    if float(arr.min()) <= 0.0 or float(arr.max()) > 1.0 + 1e-5:
        raise ValueError(
            f"{name}: expected positive frequencies in (0, 1], got range [{float(arr.min()):.6g}, {float(arr.max()):.6g}]"
        )
    if arr.size > 1 and not bool(np.all(np.diff(arr) < 0)):
        raise ValueError(f"{name}: expected strictly decreasing frequency schedule")

    direct = consumers.get(output_name, [])
    if not direct:
        raise ValueError(f"{name}: constant output {output_name!r} has no consuming nodes in graph")

    # Follow shape/cast passthroughs to confirm the frequency table feeds a multiplicative op.
    frontier = list(direct)
    visited: set[int] = set()
    found_mul = False
    for _ in range(6):
        if not frontier:
            break
        next_frontier = []
        for node in frontier:
            node_id = id(node)
            if node_id in visited:
                continue
            visited.add(node_id)
            if node.op_type in ("Mul", "MatMul", "Einsum"):
                found_mul = True
                break
            if node.op_type in _PASSTHROUGH_OPS:
                for out in node.output:
                    next_frontier.extend(consumers.get(out, []))
        if found_mul:
            break
        frontier = next_frontier
    if not found_mul:
        raise ValueError(
            f"{name}: constant output {output_name!r} does not reach a Mul/MatMul/Einsum consumer"
        )


def _verify_matmul_bias_consumer(
    node,
    expected_bias_init: str,
    consumers: dict[str, list],
    cast_source: dict[str, str],
) -> None:
    if not node.output:
        raise ValueError(f"{node.name}: MatMul node has no output")
    frontier = list(consumers.get(node.output[0], []))
    if not frontier:
        raise ValueError(f"{node.name}: MatMul output {node.output[0]!r} has no consuming nodes")
    visited: set[int] = set()
    for _ in range(4):
        next_frontier = []
        for consumer in frontier:
            cid = id(consumer)
            if cid in visited:
                continue
            visited.add(cid)
            if consumer.op_type == "Add":
                if any(
                    inp == expected_bias_init or cast_source.get(inp) == expected_bias_init
                    for inp in consumer.input
                ):
                    return
            if consumer.op_type in _PASSTHROUGH_OPS:
                for out in consumer.output:
                    next_frontier.extend(consumers.get(out, []))
        frontier = next_frontier
    raise ValueError(
        f"{node.name}: MatMul output {node.output[0]!r} does not reach Add consumer with bias {expected_bias_init!r}"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="trusted cfm_step.onnx graph")
    parser.add_argument("--output", required=True, type=Path, help="destination cfm_step.safetensors")
    parser.add_argument("--force", action="store_true", help="overwrite an existing destination")
    args = parser.parse_args(argv)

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

    consumers = _build_consumers(graph.node)

    cast_source: dict[str, str] = {}
    for node in graph.node:
        if node.op_type == "Cast" and len(node.input) == 1 and node.input[0] in initializers:
            cast_source[node.output[0]] = node.input[0]

    matmul_source: dict[str, str] = {}
    matmul_nodes: dict[str, object] = {}
    for node in graph.node:
        if node.op_type == "MatMul" and len(node.input) >= 2:
            src = node.input[1]
            if src in cast_source:
                matmul_source[node.name] = cast_source[src]
                matmul_nodes[node.name] = node
            elif src in initializers:
                matmul_source[node.name] = src
                matmul_nodes[node.name] = node

    tensors: dict[str, np.ndarray] = {}
    used: set[str] = set()

    def take_f32(init_name: str, out_name: str, expected_shape: tuple[int, ...], transpose: bool = False) -> np.ndarray:
        if init_name not in initializers:
            raise ValueError(f"{out_name}: missing initializer {init_name}")
        tensor = initializers[init_name]
        if tuple(tensor.dims) != expected_shape:
            raise ValueError(f"{out_name}: expected {expected_shape}, got {tuple(tensor.dims)}")
        arr = numpy_helper.to_array(tensor)
        if arr.dtype not in (np.float16, np.float32):
            raise ValueError(f"{init_name}: expected FP16/FP32, got {arr.dtype}")
        arr = np.ascontiguousarray(arr.astype(np.float32))
        if transpose:
            arr = np.ascontiguousarray(arr.T)
        if not np.isfinite(arr).all():
            raise ValueError(f"{out_name}: non-finite values")
        used.add(init_name)
        tensors[out_name] = arr
        return arr

    def take_matmul(
        node_name: str,
        out_name: str,
        expected_shape: tuple[int, ...],
        expected_bias_init: str | None = None,
    ) -> None:
        if node_name not in matmul_source:
            raise ValueError(f"MatMul node not found or unbacked: {node_name}")
        if expected_bias_init is not None:
            _verify_matmul_bias_consumer(matmul_nodes[node_name], expected_bias_init, consumers, cast_source)
        take_f32(matmul_source[node_name], out_name, expected_shape)

    def named(suffix: str) -> str:
        plain = "dit." + suffix
        if plain in cast_source:
            return cast_source[plain]
        fp16_name = plain + "__fp16"
        if fp16_name in initializers:
            return fp16_name
        if plain in initializers:
            return plain
        raise ValueError(f"missing named initializer {plain} (or {fp16_name})")

    # Constants.
    for node in graph.node:
        if node.op_type == "Constant" and node.output[0] == "/time_embed/time_embed/Constant_2_output_0":
            arr = numpy_helper.to_array(node.attribute[0].t)
            if arr.shape != (1, 128):
                raise ValueError(f"time_freq: unexpected shape {arr.shape}")
            freq = np.ascontiguousarray(arr.astype(np.float32).reshape(128))
            _validate_frequency_constant("time_freq", freq, node.output[0], consumers)
            tensors["time_freq"] = freq
        elif node.op_type == "Constant" and node.output[0] == "/Constant_8_output_0":
            arr = numpy_helper.to_array(node.attribute[0].t)
            if arr.shape != (32,):
                raise ValueError(f"rope_freq: unexpected shape {arr.shape}")
            freq = np.ascontiguousarray(arr.astype(np.float32))
            _validate_frequency_constant("rope_freq", freq, node.output[0], consumers)
            tensors["rope_freq"] = freq
    if "time_freq" not in tensors:
        raise ValueError("cfm_step.onnx is missing required time_freq constant")
    if "rope_freq" not in tensors:
        raise ValueError("cfm_step.onnx is missing required rope_freq constant")

    # Time embedding MLP (Gemm transB=1 -> [out, in]).
    take_f32(named("time_embed.time_mlp.0.weight"), "time_mlp.0.weight", (1024, 256))
    take_f32(named("time_embed.time_mlp.0.bias"), "time_mlp.0.bias", (1024,))
    take_f32(named("time_embed.time_mlp.2.weight"), "time_mlp.2.weight", (1024, 1024))
    take_f32(named("time_embed.time_mlp.2.bias"), "time_mlp.2.bias", (1024,))

    # input_embed.proj: columns 0:100 transposed to [100, 1024].
    proj = take_f32(named("input_embed.proj.weight"), "input_embed.proj.full", (1024, 712))
    del tensors["input_embed.proj.full"]
    tensors["input_embed.proj.weight"] = np.ascontiguousarray(proj[:, :MEL].T)

    # Grouped positional convolutions.
    for idx in (0, 2):
        take_f32(named(f"input_embed.conv_pos_embed.conv1d.{idx}.weight"),
                 f"conv_pos.{idx}.weight", (1024, 64, 31))
        take_f32(named(f"input_embed.conv_pos_embed.conv1d.{idx}.bias"),
                 f"conv_pos.{idx}.bias", (1024,))

    # Final AdaLN + projection.
    take_f32(named("norm_out.linear.weight"), "norm_out.linear.weight", (2048, 1024))
    take_f32(named("norm_out.linear.bias"), "norm_out.linear.bias", (2048,))
    proj_out_bias = named("proj_out.bias")
    take_f32(proj_out_bias, "proj_out.bias", (MEL,))
    take_matmul("/proj_out/MatMul", "proj_out.weight", (1024, MEL), expected_bias_init=proj_out_bias)

    # Transformer blocks.
    for n in range(BLOCKS):
        base = f"transformer_blocks.{n}"
        out = f"blocks.{n}"
        take_f32(named(f"{base}.attn_norm.linear.weight"), f"{out}.attn_norm.weight", (6144, 1024))
        take_f32(named(f"{base}.attn_norm.linear.bias"), f"{out}.attn_norm.bias", (6144,))
        for proj_name in ("to_q", "to_k", "to_v"):
            bias_init = named(f"{base}.attn.{proj_name}.bias")
            take_matmul(f"/{base}/attn/{proj_name}/MatMul", f"{out}.{proj_name}.weight", (1024, 1024), expected_bias_init=bias_init)
            take_f32(bias_init, f"{out}.{proj_name}.bias", (1024,))
        to_out_bias = named(f"{base}.attn.to_out.0.bias")
        take_matmul(f"/{base}/attn/to_out.0/MatMul", f"{out}.to_out.weight", (1024, 1024), expected_bias_init=to_out_bias)
        take_f32(to_out_bias, f"{out}.to_out.bias", (1024,))
        ff1_bias = named(f"{base}.ff.ff.0.0.bias")
        take_matmul(f"/{base}/ff/ff/ff.0/ff.0.0/MatMul", f"{out}.ff1.weight", (1024, FFN), expected_bias_init=ff1_bias)
        take_f32(ff1_bias, f"{out}.ff1.bias", (FFN,))
        ff2_bias = named(f"{base}.ff.ff.2.bias")
        take_matmul(f"/{base}/ff/ff/ff.2/MatMul", f"{out}.ff2.weight", (FFN, 1024), expected_bias_init=ff2_bias)
        take_f32(ff2_bias, f"{out}.ff2.bias", (1024,))

    expected_count = 15 + BLOCKS * 14
    if len(tensors) != expected_count:
        raise ValueError(f"expected {expected_count} canonical tensors, got {len(tensors)}")
    unused = sorted(set(initializers) - used)
    if unused:
        raise ValueError(f"unused initializers in cfm_step.onnx: {unused[:8]}")

    save_file(tensors, str(output), metadata={
        "schema": "astratts-cfm-step-inference-v1",
        "component": "cfm_step",
        "architecture": "GPT-SoVITS-V5-DiT",
        "format": "onnx-extracted",
        "source_sha256": sha256_file(source),
    })
    print(f"saved {output}: {len(tensors)} F32 tensors, {output.stat().st_size:,} bytes")
    print(f"source_sha256={sha256_file(source)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
