"""Extract the trusted vq_encoder.onnx weights into a native safetensors bundle.

The exported graph stores the three weights as FP16 initializers that the ONNX graph casts to
FP32 before use. This offline helper writes the exact FP32 values consumed by the runtime graph
to a safetensors file with an AstraTTS bundle contract, so the C# VQ encoder needs no ONNX.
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

EXPECTED = {
    "ssl_proj.weight": (768, 768, 2),
    "ssl_proj.bias": (768,),
    "codebook": (768, 1024),
}
CODEBOOK_PT_KEY = "quantizer.vq.layers.0._codebook.embed"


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


def resolve_vq_encoder_initializers(initializers: dict[str, onnx.TensorProto]) -> list[tuple[str, str, str, tuple[int, ...], bool]]:
    """Resolve the 3 initializers in vq_encoder.onnx (shared with v2_converter.py).

    Returns a list of ``(init_name, canonical_out_name, pt_state_dict_key, onnx_shape, transpose)``.
    """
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
    return [
        (weight_names[0], "ssl_proj.weight", "ssl_proj.weight", (768, 768, 2), False),
        (bias_names[0], "ssl_proj.bias", "ssl_proj.bias", (768,), False),
        (codebook_name, "quantizer.codebook", CODEBOOK_PT_KEY, (768, 1024), True),
    ]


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="trusted vq_encoder.onnx graph")
    parser.add_argument("--output", required=True, type=Path, help="destination vq_encoder.safetensors")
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

    model = onnx.load(str(source))
    initializers = {tensor.name: tensor for tensor in model.graph.initializer}
    resolved = resolve_vq_encoder_initializers(initializers)

    tensors: dict[str, np.ndarray] = {}
    for source_name, out_name, _pt_key, shape, _transpose in resolved:
        tensor = initializers[source_name]
        if tuple(tensor.dims) != shape:
            raise ValueError(f"{source_name}: expected shape {shape}, got {tuple(tensor.dims)}")
        array = numpy_helper.to_array(tensor)
        if array.dtype not in (np.float16, np.float32):
            raise ValueError(f"{source_name}: expected FP16/FP32, got {array.dtype}")
        converted = np.ascontiguousarray(array.astype(np.float32))
        if not np.isfinite(converted).all():
            raise ValueError(f"{source_name}: non-finite values")
        tensors[out_name] = converted

    if len(tensors) != len(EXPECTED):
        raise ValueError(f"expected {len(EXPECTED)} canonical tensors, got {len(tensors)}")
    resolved_names = {item[0] for item in resolved}
    unused = sorted(set(initializers) - resolved_names)
    if unused:
        raise ValueError(f"unused initializers in vq_encoder.onnx: {unused[:8]}")

    metadata = {
        "schema": "astratts-vq-encoder-inference-v1",
        "component": "vq_encoder",
        "architecture": "GPT-SoVITS-VQEncoder",
        "format": "onnx-extracted",
        "source_sha256": sha256_file(source),
    }
    metadata.update(_load_provenance_metadata(args.provenance_json, "vq_encoder", "sovits"))
    save_file(tensors, str(output), metadata=metadata)
    print(f"saved {output}: {len(tensors)} F32 tensors, {output.stat().st_size:,} bytes")
    print(f"source_sha256={sha256_file(source)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
