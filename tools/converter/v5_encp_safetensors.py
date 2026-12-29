#!/usr/bin/env python3
"""Convert v5_encp.onnx (GPT-SoVITS V5 decode_encp) into a native safetensors bundle.

The ONNX graph contains two inlined copies of decode_encp (reference and target),
sharing the same FP16 weights.  This script extracts every weight once as F32 with
canonical names matching the native C# implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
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

SCHEMA = "astratts-v5-encp-inference-v1"
COMPONENT = "v5_encp"
EXPECTED_TENSOR_COUNT = 292

# Anonymous MatMul weights in ref_enc (ONNX MatMul layout [in, out]).
_REF_MATMUL_MAP = {
    "/ref_enc/spectral/spectral.0/fc/MatMul": "ref_enc.spectral.0.fc.weight",
    "/ref_enc/spectral/spectral.3/fc/MatMul": "ref_enc.spectral.3.fc.weight",
    "/ref_enc/slf_attn/w_qs/MatMul": "ref_enc.slf_attn.w_qs.weight",
    "/ref_enc/slf_attn/w_ks/MatMul": "ref_enc.slf_attn.w_ks.weight",
    "/ref_enc/slf_attn/w_vs/MatMul": "ref_enc.slf_attn.w_vs.weight",
    "/ref_enc/slf_attn/fc/MatMul": "ref_enc.slf_attn.fc.weight",
    "/ref_enc/fc/fc/MatMul": "ref_enc.fc.fc.weight",
}

_EXPECTED = {
    "ref_enc.spectral.0.fc.weight": (704, 128),
    "ref_enc.spectral.0.fc.bias": (128,),
    "ref_enc.spectral.3.fc.weight": (128, 128),
    "ref_enc.spectral.3.fc.bias": (128,),
    "ref_enc.temporal.0.conv1.conv.weight": (256, 128, 5),
    "ref_enc.temporal.0.conv1.conv.bias": (256,),
    "ref_enc.temporal.1.conv1.conv.weight": (256, 128, 5),
    "ref_enc.temporal.1.conv1.conv.bias": (256,),
    "ref_enc.slf_attn.w_qs.weight": (128, 128),
    "ref_enc.slf_attn.w_qs.bias": (128,),
    "ref_enc.slf_attn.w_ks.weight": (128, 128),
    "ref_enc.slf_attn.w_ks.bias": (128,),
    "ref_enc.slf_attn.w_vs.weight": (128, 128),
    "ref_enc.slf_attn.w_vs.bias": (128,),
    "ref_enc.slf_attn.fc.weight": (128, 128),
    "ref_enc.slf_attn.fc.bias": (128,),
    "ref_enc.fc.fc.weight": (128, 512),
    "ref_enc.fc.fc.bias": (512,),
    "quantizer.vq.layers.0._codebook.embed": (1024, 768),
    "enc_p.ssl_proj.weight": (192, 768, 1),
    "enc_p.ssl_proj.bias": (192,),
    "enc_p.text_embedding.weight": (732, 192),
    "enc_p.mrte.c_pre.weight": (512, 192, 1),
    "enc_p.mrte.c_pre.bias": (512,),
    "enc_p.mrte.text_pre.weight": (512, 192, 1),
    "enc_p.mrte.text_pre.bias": (512,),
    "enc_p.mrte.c_post.weight": (192, 512, 1),
    "enc_p.mrte.c_post.bias": (192,),
    "enc_p.mrte.cross_attention.conv_q.weight": (512, 512, 1),
    "enc_p.mrte.cross_attention.conv_q.bias": (512,),
    "enc_p.mrte.cross_attention.conv_k.weight": (512, 512, 1),
    "enc_p.mrte.cross_attention.conv_k.bias": (512,),
    "enc_p.mrte.cross_attention.conv_v.weight": (512, 512, 1),
    "enc_p.mrte.cross_attention.conv_v.bias": (512,),
    "enc_p.mrte.cross_attention.conv_o.weight": (512, 512, 1),
    "enc_p.mrte.cross_attention.conv_o.bias": (512,),
    "bridge.0.weight": (512, 192, 1),
    "bridge.0.bias": (512,),
    "wns1.pre.weight": (512, 512, 1),
    "wns1.pre.bias": (512,),
    "wns1.enc.cond_layer.weight": (8192, 512, 1),
    "wns1.enc.cond_layer.bias": (8192,),
    "wns1.proj.weight": (512, 512, 1),
    "wns1.proj.bias": (512,),
}


def _resolve_initializer(name, initializers, cast_src):
    if name in cast_src:
        return cast_src[name]
    if name in initializers:
        return name
    return None


def _load_f32_initializer(tensor, label: str) -> np.ndarray:
    arr = numpy_helper.to_array(tensor)
    if arr.dtype not in (np.float16, np.float32):
        raise ValueError(f"{label}: expected FP16/FP32, got {arr.dtype}")
    arr = np.ascontiguousarray(arr.astype(np.float32, copy=False))
    if not np.isfinite(arr).all():
        raise ValueError(f"{label}: non-finite values")
    return arr


def convert(source: Path, output: Path, force: bool = False) -> dict:
    if output.exists() and not force:
        raise SystemExit(f"refusing to overwrite {output} (use --force)")
    raw = source.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    model = onnx.load_model_from_string(raw)
    graph = model.graph
    initializers = {t.name: t for t in graph.initializer}

    cast_src = {}
    for node in graph.node:
        if node.op_type == "Cast" and node.input and node.input[0] in initializers:
            cast_src[node.output[0]] = node.input[0]

    tensors: dict[str, np.ndarray] = {}
    used: set[str] = set()
    for t in graph.initializer:
        if t.name.startswith("onnx::"):
            continue
        name = t.name[:-len("__fp16")] if t.name.endswith("__fp16") else t.name
        arr = _load_f32_initializer(t, name)
        used.add(t.name)
        tensors[name] = arr

    # Anonymous weights consumed by ref_enc MatMul and wns1 Conv nodes.
    for node in graph.node:
        if node.op_type == "MatMul" and node.name in _REF_MATMUL_MAP:
            src = _resolve_initializer(node.input[1], initializers, cast_src)
            if src is None:
                raise SystemExit(f"missing MatMul weight for {node.name}")
            dst = _REF_MATMUL_MAP[node.name]
            arr = _load_f32_initializer(initializers[src], dst)
            if dst in tensors:
                raise SystemExit(f"duplicate weight {dst}")
            used.add(src)
            tensors[dst] = arr
        elif node.op_type == "Conv" and node.name.startswith("/enc/"):
            src = _resolve_initializer(node.input[1], initializers, cast_src)
            if src is None:
                raise SystemExit(f"missing Conv weight for {node.name}")
            # /enc/cond_layer/Conv, /enc/in_layers.N/Conv, /enc/res_skip_layers.N/Conv
            # (the second inlined decode copy appends _1 to node names; verify aliases match)
            parts = node.name.split("/")
            layer = parts[2]
            if layer.endswith("_1") and layer[:-2].startswith(("in_layers.", "res_skip_layers.")):
                layer = layer[:-2]
            dst = f"wns1.enc.{layer}.weight"
            arr = _load_f32_initializer(initializers[src], dst)
            used.add(src)
            if dst in tensors:
                if arr.shape != tensors[dst].shape or not np.array_equal(arr, tensors[dst]):
                    raise ValueError(
                        f"{dst}: duplicate Conv alias {node.name} ({src}) mismatch "
                        f"(expected shape {tensors[dst].shape}, got {arr.shape})"
                    )
                continue
            tensors[dst] = arr

    for name, shape in _EXPECTED.items():
        if name not in tensors:
            raise SystemExit(f"missing tensor {name}")
        if tuple(tensors[name].shape) != shape:
            raise SystemExit(f"{name}: shape {tensors[name].shape} != {shape}")
        if tensors[name].dtype != np.float32:
            raise SystemExit(f"{name}: dtype {tensors[name].dtype}")

    # Conformer blocks: encoder_ssl (3), encoder_text (6), encoder2 (3), plus MRTE.
    for prefix, layers in (("enc_p.encoder_ssl", 3), ("enc_p.encoder_text", 6), ("enc_p.encoder2", 3)):
        for i in range(layers):
            base = f"{prefix}.attn_layers.{i}"
            for suffix, shape in (
                ("emb_rel_k", (1, 9, 96)), ("emb_rel_v", (1, 9, 96)),
                ("conv_q.weight", (192, 192, 1)), ("conv_q.bias", (192,)),
                ("conv_k.weight", (192, 192, 1)), ("conv_k.bias", (192,)),
                ("conv_v.weight", (192, 192, 1)), ("conv_v.bias", (192,)),
                ("conv_o.weight", (192, 192, 1)), ("conv_o.bias", (192,)),
            ):
                key = f"{base}.{suffix}"
                if key not in tensors or tuple(tensors[key].shape) != shape:
                    raise SystemExit(f"bad or missing {key}")
            for norm in ("norm_layers_1", "norm_layers_2"):
                for suffix in ("gamma", "beta"):
                    key = f"{prefix}.{norm}.{i}.{suffix}"
                    if key not in tensors or tuple(tensors[key].shape) != (192,):
                        raise SystemExit(f"bad or missing {key}")
            for conv, shapes in (
                ("conv_1", ((768, 192, 3), (768,))),
                ("conv_2", ((192, 768, 3), (192,))),
            ):
                for suffix, shape in zip(("weight", "bias"), shapes):
                    key = f"{prefix}.ffn_layers.{i}.{conv}.{suffix}"
                    if key not in tensors or tuple(tensors[key].shape) != shape:
                        raise SystemExit(f"bad or missing {key}")

    for i in range(8):
        wkey = f"wns1.enc.in_layers.{i}.weight"
        bkey = f"wns1.enc.in_layers.{i}.bias"
        if tuple(tensors[wkey].shape) != (1024, 512, 5) or tuple(tensors[bkey].shape) != (1024,):
            raise SystemExit(f"bad in_layers.{i}")
        rw = f"wns1.enc.res_skip_layers.{i}.weight"
        rb = f"wns1.enc.res_skip_layers.{i}.bias"
        out_ch = 1024 if i < 7 else 512
        if tuple(tensors[rw].shape) != (out_ch, 512, 1) or tuple(tensors[rb].shape) != (out_ch,):
            raise SystemExit(f"bad res_skip_layers.{i}")

    for name, arr in tensors.items():
        if not np.isfinite(arr).all():
            raise ValueError(f"{name}: non-finite values")
    if len(tensors) != EXPECTED_TENSOR_COUNT:
        raise ValueError(f"expected {EXPECTED_TENSOR_COUNT} canonical tensors, got {len(tensors)}")
    unused = sorted(set(initializers) - used)
    if unused:
        raise ValueError(f"unused initializers in v5_encp.onnx: {unused[:8]}")

    metadata = {
        "schema": SCHEMA,
        "component": COMPONENT,
        "format": "onnx",
        "source": source.name,
        "source_sha256": sha,
        "architecture": "GPT-SoVITS-V5-encp",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output), metadata=metadata)
    total = sum(a.size for a in tensors.values())
    return {
        "tensors": len(tensors),
        "params": total,
        "bytes": output.stat().st_size,
        "source_sha256": sha,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    info = convert(Path(args.source), Path(args.output), args.force)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
