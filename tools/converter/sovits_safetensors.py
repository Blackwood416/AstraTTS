"""Extract v2ProPlus sovits.onnx into a native safetensors bundle.

The ONNX graph contains:
  * MelStyleEncoder (ref_enc) + sv_emb Gemm + PReLU + ge_to512 projection
  * ResidualVectorQuantizer codebook lookup (1024 x 768) + nearest x2 resize
  * TextEncoder enc_p (Conformer SSL/text/encoder2, MRTE cross-attention, proj 192->384)
  * ResidualCouplingBlock flow (4 weight-normed WaveNet coupling layers)
  * VITS Generator dec (weight-normed ConvTranspose1d + ResBlock1 stacks + conv_post)

Weight normalization (weight_g / weight_v) is folded into a plain .weight tensor using the
same L2 norm over dims (1, 2) as the ONNX ReduceL2 nodes.  All names are canonicalized by
stripping the ``vq_model.`` prefix; anonymous MatMul weights are mapped through the node
names that consume them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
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

SCHEMA = "astratts-sovits-v2-inference-v1"
COMPONENT = "sovits"

LAYERS = 6
HIDDEN = 192
HEADS = 2
HEAD_DIM = 96
FFN = 768
TEXT_VOCAB = 732
REF_STYLE_DIM = 1024
SV_DIM = 20480
GIN_CHANNELS = 1024
FLOW_COUNT = 4
FLOW_HIDDEN = 192
FLOW_KERNEL = 5
FLOW_LAYERS = 4
DEC_CHANNELS = 768
UPSAMPLE_RATES = (10, 8, 2, 2, 2)
UPSAMPLE_KERNELS = (20, 16, 8, 2, 2)
RESBLOCK_KERNELS = (3, 7, 11)

# Anonymous MatMul weights -> canonical tensor names (shared with v2_converter.py).
MATMUL_MAP = {
    "/ref_enc/spectral/spectral.0/fc/MatMul": "ref_enc.spectral.0.fc.weight",
    "/ref_enc/spectral/spectral.3/fc/MatMul": "ref_enc.spectral.3.fc.weight",
    "/ref_enc/slf_attn/w_qs/MatMul": "ref_enc.slf_attn.w_qs.weight",
    "/ref_enc/slf_attn/w_ks/MatMul": "ref_enc.slf_attn.w_ks.weight",
    "/ref_enc/slf_attn/w_vs/MatMul": "ref_enc.slf_attn.w_vs.weight",
    "/ref_enc/slf_attn/fc/MatMul": "ref_enc.slf_attn.fc.weight",
    "/ref_enc/fc/fc/MatMul": "ref_enc.fc.fc.weight",
    "/ge_to512/MatMul": "ge_to512.weight",
}
_MATMUL_MAP = MATMUL_MAP
PRELU_NODE_NAME = "/prelu/PRelu"
PRELU_WEIGHT_KEY = "prelu.weight"


def _load_provenance_metadata(provenance_json: Path | None, component: str, ckpt_kind: str) -> dict[str, str]:
    if provenance_json is None or not provenance_json.is_file():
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


def _load_f32_initializer(tensor, label: str) -> np.ndarray:
    arr = numpy_helper.to_array(tensor)
    if arr.dtype not in (np.float16, np.float32):
        raise ValueError(f"{label}: expected FP16/FP32, got {arr.dtype}")
    return np.ascontiguousarray(arr.astype(np.float32, copy=False))


def _take_initializer(initializers, name, tensors, used, out_name=None):
    if name not in initializers:
        raise ValueError(f"missing initializer {name}")
    arr = _load_f32_initializer(initializers[name], name)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name}: non-finite values")
    used.add(name)
    tensors[out_name or name] = arr


def _fold_weight_norm(initializers, base, tensors, used):
    """Fold weight_v / weight_g -> weight (ONNX ReduceL2 over dims 1,2)."""
    g_name = base + ".weight_g"
    if g_name not in initializers and (g_name + "__fp16") in initializers:
        g_name = g_name + "__fp16"
    v_name = base + ".weight_v"
    if v_name not in initializers and (v_name + "__fp16") in initializers:
        v_name = v_name + "__fp16"
    if g_name not in initializers or v_name not in initializers:
        raise ValueError(f"missing weight_norm tensors for {base}")
    g = _load_f32_initializer(initializers[g_name], g_name)
    v = _load_f32_initializer(initializers[v_name], v_name)
    if g.ndim != 3 or v.ndim != 3 or g.shape[1:] != (1, 1) or g.shape[0] != v.shape[0]:
        raise ValueError(f"{base}: unexpected weight_norm shapes g={g.shape} v={v.shape}")
    norm = np.sqrt(np.sum(v * v, axis=(1, 2), keepdims=True))
    if np.any(norm == 0):
        raise ValueError(f"{base}: zero weight_norm norm")
    w = v * (g / norm)
    if not np.isfinite(w).all():
        raise ValueError(f"{base}: non-finite folded weight")
    used.add(g_name)
    used.add(v_name)
    out_base = base[len("vq_model."):] if base.startswith("vq_model.") else base
    tensors[out_base + ".weight"] = np.ascontiguousarray(w)


def convert(source: Path, output: Path, force: bool = False, provenance_json: Path | None = None) -> dict:
    if output.exists() and not force:
        raise SystemExit(f"refusing to overwrite {output} (use --force)")
    raw = source.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    model = onnx.load_model_from_string(raw)
    graph = model.graph
    initializers = {t.name: t for t in graph.initializer}
    cast_source = {
        node.output[0]: node.input[0]
        for node in graph.node
        if node.op_type == "Cast" and node.input and node.output and node.input[0] in initializers
    }
    used: set[str] = set()
    tensors: dict[str, np.ndarray] = {}

    # 1. Fold all weight_norm pairs into plain Conv1d / ConvTranspose1d weights.
    wn_bases: set[str] = set()
    for name in initializers:
        if name.endswith(".weight_v"):
            wn_bases.add(name[: -len(".weight_v")])
        elif name.endswith(".weight_v__fp16"):
            wn_bases.add(name[: -len(".weight_v__fp16")])
    for base in sorted(wn_bases):
        if not base.startswith("vq_model."):
            raise ValueError(f"unexpected weight_norm prefix: {base}")
        _fold_weight_norm(initializers, base, tensors, used)

    # 2. Copy all remaining named initializers, stripping the vq_model. prefix.
    for t in graph.initializer:
        if t.name in used:
            continue
        if t.name.startswith("onnx::"):
            continue
        canonical_name = t.name[:-len("__fp16")] if t.name.endswith("__fp16") else t.name
        if canonical_name in ("vq_model.flow.flows.1.pre.weight",):
            # Flip nodes have no weights; nothing to copy.
            continue
        if not canonical_name.startswith("vq_model."):
            raise ValueError(f"unexpected named initializer: {t.name}")
        out_name = canonical_name[len("vq_model."):]
        _take_initializer(initializers, t.name, tensors, used, out_name)

    # 3. Anonymous weights consumed by MatMul / PRelu.
    for node in graph.node:
        if node.op_type == "MatMul" and node.name in _MATMUL_MAP:
            raw_w_name = node.input[1] if len(node.input) >= 2 else ""
            w_name = raw_w_name if raw_w_name in initializers else cast_source.get(raw_w_name)
            if w_name is None:
                raise ValueError(f"{node.name}: weight {raw_w_name} is not an initializer")
            out_name = _MATMUL_MAP[node.name]
            _take_initializer(initializers, w_name, tensors, used, out_name)
        elif node.op_type == "PRelu" and node.name == PRELU_NODE_NAME:
            raw_w_name = node.input[1] if len(node.input) >= 2 else ""
            w_name = raw_w_name if raw_w_name in initializers else cast_source.get(raw_w_name)
            if w_name is None:
                raise ValueError(f"{node.name}: weight {raw_w_name} is not an initializer")
            out_name = PRELU_WEIGHT_KEY
            _take_initializer(initializers, w_name, tensors, used, out_name)

    # 4. dec.conv_post has no bias in PyTorch (is_bias=False); provide an explicit zero bias
    #    so the shared Conv1d layer can consume a uniform .weight/.bias contract.
    if "dec.conv_post.bias" not in tensors:
        w = tensors.get("dec.conv_post.weight")
        if w is None:
            raise ValueError("missing dec.conv_post.weight")
        tensors["dec.conv_post.bias"] = np.zeros((w.shape[0],), dtype=np.float32)

    # 5. Validate the canonical contract.
    expected: dict[str, tuple[int, ...]] = {
        "quantizer.vq.layers.0._codebook.embed": (1024, 768),
        "enc_p.ssl_proj.weight": (HIDDEN, 768, 1),
        "enc_p.ssl_proj.bias": (HIDDEN,),
        "enc_p.text_embedding.weight": (TEXT_VOCAB, HIDDEN),
        "enc_p.proj.weight": (HIDDEN * 2, HIDDEN, 1),
        "enc_p.proj.bias": (HIDDEN * 2,),
        "enc_p.mrte.c_pre.weight": (512, HIDDEN, 1),
        "enc_p.mrte.c_pre.bias": (512,),
        "enc_p.mrte.text_pre.weight": (512, HIDDEN, 1),
        "enc_p.mrte.text_pre.bias": (512,),
        "enc_p.mrte.c_post.weight": (HIDDEN, 512, 1),
        "enc_p.mrte.c_post.bias": (HIDDEN,),
        "enc_p.mrte.cross_attention.conv_q.weight": (512, 512, 1),
        "enc_p.mrte.cross_attention.conv_q.bias": (512,),
        "enc_p.mrte.cross_attention.conv_k.weight": (512, 512, 1),
        "enc_p.mrte.cross_attention.conv_k.bias": (512,),
        "enc_p.mrte.cross_attention.conv_v.weight": (512, 512, 1),
        "enc_p.mrte.cross_attention.conv_v.bias": (512,),
        "enc_p.mrte.cross_attention.conv_o.weight": (512, 512, 1),
        "enc_p.mrte.cross_attention.conv_o.bias": (512,),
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
        "ref_enc.fc.fc.weight": (128, REF_STYLE_DIM),
        "ref_enc.fc.fc.bias": (REF_STYLE_DIM,),
        "sv_emb.weight": (GIN_CHANNELS, SV_DIM),
        "sv_emb.bias": (GIN_CHANNELS,),
        "prelu.weight": (GIN_CHANNELS, 1),
        "ge_to512.weight": (GIN_CHANNELS, 512),
        "ge_to512.bias": (512,),
        "dec.conv_pre.weight": (DEC_CHANNELS, HIDDEN, 7),
        "dec.conv_pre.bias": (DEC_CHANNELS,),
        "dec.cond.weight": (DEC_CHANNELS, GIN_CHANNELS, 1),
        "dec.cond.bias": (DEC_CHANNELS,),
        "dec.conv_post.weight": (1, 24, 7),
        "dec.conv_post.bias": (1,),
    }
    for i, rate in enumerate(UPSAMPLE_RATES):
        in_c = DEC_CHANNELS >> i
        out_c = DEC_CHANNELS >> (i + 1)
        k = UPSAMPLE_KERNELS[i]
        expected[f"dec.ups.{i}.weight"] = (in_c, out_c, k)
        expected[f"dec.ups.{i}.bias"] = (out_c,)
        for j in range(3):
            ch = out_c
            rk = RESBLOCK_KERNELS[j]
            for grp in ("convs1", "convs2"):
                for l in range(3):
                    expected[f"dec.resblocks.{i * 3 + j}.{grp}.{l}.weight"] = (ch, ch, rk)
                    expected[f"dec.resblocks.{i * 3 + j}.{grp}.{l}.bias"] = (ch,)
    for fi in range(FLOW_COUNT):
        idx = fi * 2
        p = f"flow.flows.{idx}"
        expected[f"{p}.pre.weight"] = (FLOW_HIDDEN, HIDDEN // 2, 1)
        expected[f"{p}.pre.bias"] = (FLOW_HIDDEN,)
        expected[f"{p}.post.weight"] = (HIDDEN // 2, FLOW_HIDDEN, 1)
        expected[f"{p}.post.bias"] = (HIDDEN // 2,)
        expected[f"{p}.enc.cond_layer.weight"] = (FLOW_LAYERS * 2 * FLOW_HIDDEN, GIN_CHANNELS, 1)
        expected[f"{p}.enc.cond_layer.bias"] = (FLOW_LAYERS * 2 * FLOW_HIDDEN,)
        for l in range(FLOW_LAYERS):
            expected[f"{p}.enc.in_layers.{l}.weight"] = (FLOW_HIDDEN * 2, FLOW_HIDDEN, FLOW_KERNEL)
            expected[f"{p}.enc.in_layers.{l}.bias"] = (FLOW_HIDDEN * 2,)
            out_c = FLOW_HIDDEN * 2 if l < FLOW_LAYERS - 1 else FLOW_HIDDEN
            expected[f"{p}.enc.res_skip_layers.{l}.weight"] = (out_c, FLOW_HIDDEN, 1)
            expected[f"{p}.enc.res_skip_layers.{l}.bias"] = (out_c,)
    for i in range(LAYERS):
        for prefix, layers in (("encoder_ssl", 3), ("encoder_text", 6), ("encoder2", 3)):
            if i >= layers:
                continue
            p = f"enc_p.{prefix}"
            a = f"{p}.attn_layers.{i}"
            for q in ("conv_q", "conv_k", "conv_v", "conv_o"):
                expected[f"{a}.{q}.weight"] = (HIDDEN, HIDDEN, 1)
                expected[f"{a}.{q}.bias"] = (HIDDEN,)
            expected[f"{a}.emb_rel_k"] = (1, 9, HEAD_DIM)
            expected[f"{a}.emb_rel_v"] = (1, 9, HEAD_DIM)
            expected[f"{p}.ffn_layers.{i}.conv_1.weight"] = (FFN, HIDDEN, 3)
            expected[f"{p}.ffn_layers.{i}.conv_1.bias"] = (FFN,)
            expected[f"{p}.ffn_layers.{i}.conv_2.weight"] = (HIDDEN, FFN, 3)
            expected[f"{p}.ffn_layers.{i}.conv_2.bias"] = (HIDDEN,)
            for norm in ("norm_layers_1", "norm_layers_2"):
                expected[f"{p}.{norm}.{i}.gamma"] = (HIDDEN,)
                expected[f"{p}.{norm}.{i}.beta"] = (HIDDEN,)

    missing = sorted(set(expected) - set(tensors))
    unexpected = sorted(set(tensors) - set(expected))
    if missing or unexpected:
        raise ValueError(f"sovits tensor contract mismatch: missing={missing[:12]}, unexpected={unexpected[:12]}")
    for name, shape in expected.items():
        if tuple(tensors[name].shape) != shape:
            raise ValueError(f"{name}: expected {shape}, got {tuple(tensors[name].shape)}")
        if not np.isfinite(tensors[name]).all():
            raise ValueError(f"{name}: non-finite values")

    unused = sorted(set(initializers) - used)
    if unused:
        raise ValueError(f"unused initializers in sovits.onnx: {unused[:8]}")

    metadata = {
        "schema": SCHEMA,
        "component": COMPONENT,
        "architecture": "GPT-SoVITS-V2ProPlus-SoVITS",
        "format": "onnx-extracted",
        "source_sha256": sha,
        "sampling_rate": "32000",
    }
    metadata.update(_load_provenance_metadata(provenance_json, COMPONENT, "sovits"))
    save_file(tensors, str(output), metadata=metadata)
    print(f"saved {output}: {len(tensors)} F32 tensors, {output.stat().st_size:,} bytes")
    print(f"source_sha256={sha}")
    return {"tensors": len(tensors), "source_sha256": sha}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="trusted sovits.onnx graph")
    parser.add_argument("--output", required=True, type=Path, help="destination sovits.safetensors")
    parser.add_argument("--force", action="store_true", help="overwrite an existing destination")
    parser.add_argument("--provenance-json", type=Path, default=None, help="optional config.json with V2 provenance")
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    convert(source, output, args.force, provenance_json=args.provenance_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
