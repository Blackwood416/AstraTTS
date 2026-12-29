"""
AstraTTS V2 引擎 ONNX 模型转换器
================================
将微调好的 GPT-SoVITS 权重转换为 AstraTTS V2 引擎可直接加载的原生 ONNX / safetensors 模型包。

支持两个模型族：

1. **v2 / v2Pro / v2ProPlus**（严格节点感知模板注入路径）
   校验 V2ProPlus 权重结构后，按图节点与参数名把全部命名权重、匿名 MatMul/PRelu/codebook
   权重以及量化 MatMulInteger 权重完整注入到 ``resources/models_v2/default`` 的模板图里，
   并生成或校验 ``sv_emb.npy`` 及完整溯源元数据。

2. **v5turbo / v5dev**（真实导出路径，实现在 ``v5_export.py``）
   v5 使用条件流匹配 (CFM) + DiT 主干 + 独立 48 kHz 声码器，结构上与 v2 完全不同，
   因此不能用模板注入，必须从上游 ``SynthesizerTrnV3`` / ``Generator`` 实例化后重新导出。

用法::

    # v2 / v2ProPlus（通过 --ref_audio 计算 sv_emb.npy 或传 --sv_emb）
    python v2_converter.py --gpt <gpt.ckpt> --sovits <sovits.pth> --ref_audio <ref.wav> --out <dir>

    # v5turbo / v5dev（需要 --vocoder；版本通常必须显式声明）
    python v2_converter.py --sovits s2Gv5turbo.pth --vocoder vocoder.pth \\
        --out resources/models_v2/v5turbo --model_version v5turbo
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import shutil
import sys
import wave
from io import BytesIO
from pathlib import Path
from typing import Any

# Embedded Windows Python ignores the script directory (python311._pth), so make
# sibling converter modules importable when invoked by the Web converter runtime.
_CONVERTER_DIR = str(Path(__file__).resolve().parent)
if _CONVERTER_DIR not in sys.path:
    sys.path.insert(0, _CONVERTER_DIR)

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

try:
    import torch
except ImportError:  # pragma: no cover - optional for pure-NumPy audio/FBank helpers
    torch = None  # type: ignore[assignment]

from v5_export import UnsupportedCheckpointVersionError

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger("v2_converter")

SV_EMB_ELEMENTS = 20480
PROVENANCE_SCHEMA = "astratts-v2-provenance-v1"
SV_EMB_FEATURE_PIPELINE = "kaldi_fbank_80_v1"
SV_EMB_RESAMPLER = "bandlimited_sinc_16k"

_TRAINABLE_DTYPES = {
    TensorProto.FLOAT,
    TensorProto.FLOAT16,
    TensorProto.BFLOAT16,
    TensorProto.DOUBLE,
}

_REQUIRED_V2_SOVITS_KEYS = (
    "ssl_proj.weight",
    "ssl_proj.bias",
    "quantizer.vq.layers.0._codebook.embed",
    "enc_p.ssl_proj.weight",
    "enc_p.text_embedding.weight",
    "ref_enc.spectral.0.fc.weight",
    "ge_to512.weight",
    "sv_emb.weight",
    "prelu.weight",
)

_REQUIRED_V2_GPT_KEYS = (
    "ar_text_embedding.word_embeddings.weight",
    "ar_audio_embedding.word_embeddings.weight",
    "ar_text_position.alpha",
    "ar_audio_position.alpha",
    "bert_proj.weight",
    "bert_proj.bias",
    "ar_predict_layer.weight",
    "h.layers.0.self_attn.in_proj_weight",
    "h.layers.23.linear2.weight",
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_checkpoint(path: str, desc: str = "Model", *, allow_unsafe_pickle: bool = False) -> dict:
    from _safe_torch_load import safe_torch_load

    if not os.path.isfile(path):
        raise FileNotFoundError(f"{desc} file not found: {path}")

    size_mb = os.path.getsize(path) / (1024 * 1024)
    logger.info(f"Loading {desc}: {os.path.basename(path)} ({size_mb:.2f} MB)...")

    try:
        ckpt = safe_torch_load(
            path,
            map_location="cpu",
            allow_unsafe_pickle=allow_unsafe_pickle,
            patch_pk_header=True,
            logger_obj=logger,
            desc=desc,
        )
    except Exception as e:
        logger.error(f"Failed to load checkpoint {path}: {e}")
        raise e

    return ckpt


def extract_state_dict(ckpt: dict, prefix: str = "") -> dict[str, Any]:
    if isinstance(ckpt, dict):
        if "weight" in ckpt:
            weights = ckpt["weight"]
        elif "state_dict" in ckpt:
            weights = ckpt["state_dict"]
        else:
            weights = ckpt
    else:
        weights = ckpt

    torch_mod = sys.modules.get("torch")
    tensor_type = getattr(torch_mod, "Tensor", None) if torch_mod is not None else None
    cleaned: dict[str, Any] = {}
    for k, v in weights.items():
        if isinstance(v, np.ndarray):
            arr: Any = v
        elif tensor_type is not None and isinstance(v, tensor_type):
            arr = v.detach().cpu()
        else:
            continue
        clean_k = k
        if clean_k.startswith("module."):
            clean_k = clean_k[7:]
        if clean_k.startswith("_orig_mod."):
            clean_k = clean_k[10:]
        cleaned[clean_k] = arr
    return cleaned


def _lookup_state_dict(
    state_dict: dict[str, Any],
    key: str,
    key_prefixes: list[str] | None = None,
) -> tuple[str | None, Any]:
    candidates = [key]
    if key.endswith("__fp16"):
        candidates.append(key[: -len("__fp16")])

    for cand in candidates:
        if cand in state_dict:
            return cand, state_dict[cand]
        for p in (key_prefixes or []):
            prefixed = f"{p}.{cand}"
            if prefixed in state_dict:
                return prefixed, state_dict[prefixed]
            if cand.startswith(f"{p}."):
                stripped = cand[len(p) + 1 :]
                if stripped in state_dict:
                    return stripped, state_dict[stripped]
    return None, None


def _to_numpy(tensor: Any) -> np.ndarray:
    if isinstance(tensor, np.ndarray):
        return tensor
    if hasattr(tensor, "detach"):
        t = tensor.detach().cpu()
        if str(getattr(t, "dtype", "")) in ("torch.bfloat16", "bfloat16") and hasattr(t, "float"):
            t = t.float()
        return t.numpy()
    return np.asarray(tensor)


def validate_v2_checkpoints(gpt_sd: dict[str, Any], sovits_sd: dict[str, Any]) -> None:
    """Validate that the checkpoints belong to the V2ProPlus family before writing any files."""
    sovits_prefixes = ["vq_model", "model"]
    gpt_prefixes = ["t2s_model", "t2s_model.model", "model"]

    # Reject v3/v4 checkpoints even if convert_v2 is called directly.
    for key in sovits_sd:
        bare = key
        for p in sovits_prefixes:
            if bare.startswith(f"{p}."):
                bare = bare[len(p) + 1 :]
                break
        if bare.startswith("cfm.estimator.d_embed."):
            raise UnsupportedCheckpointVersionError(
                "checkpoint 是 v3/v4 系列（含 cfm.estimator.d_embed.* step-embedding 参数），"
                "不是 v5 也不是 v2ProPlus。请使用对应的 v3/v4 转换流程。"
            )

    # Reject v5 CFM checkpoints routed into v2 template injection.
    if _lookup_state_dict(sovits_sd, "cfm.estimator.proj_out.weight", sovits_prefixes)[0] is not None:
        raise UnsupportedCheckpointVersionError(
            "checkpoint 是 v5 CFM 系列（含 cfm.estimator.proj_out.weight），"
            "不能走 v2ProPlus 模板注入流程；请提供 --vocoder 或 --model_version v5turbo|v5dev。"
        )

    missing_sovits = [
        k for k in _REQUIRED_V2_SOVITS_KEYS
        if _lookup_state_dict(sovits_sd, k, sovits_prefixes)[0] is None
    ]
    for base in ("dec.conv_pre", "dec.conv_post"):
        has_wn = (
            _lookup_state_dict(sovits_sd, f"{base}.weight_g", sovits_prefixes)[0] is not None
            and _lookup_state_dict(sovits_sd, f"{base}.weight_v", sovits_prefixes)[0] is not None
        )
        has_plain = _lookup_state_dict(sovits_sd, f"{base}.weight", sovits_prefixes)[0] is not None
        if not (has_wn or has_plain):
            missing_sovits.append(f"{base}.weight_g/.weight_v")

    if missing_sovits:
        raise ValueError(
            "SoVITS checkpoint 缺少必需的 v2ProPlus 参数，无法生成 v2ProPlus 配置: "
            + ", ".join(missing_sovits[:12])
        )

    missing_gpt = [
        k for k in _REQUIRED_V2_GPT_KEYS
        if _lookup_state_dict(gpt_sd, k, gpt_prefixes)[0] is None
    ]
    if missing_gpt:
        raise ValueError(
            "GPT checkpoint 缺少必需的 v2ProPlus 参数，无法生成 v2ProPlus 配置: "
            + ", ".join(missing_gpt[:12])
        )


def _symmetric_per_channel_quantize_int8(weight_in_out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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


def _adapt_and_validate_array(
    arr: np.ndarray,
    init_shape: tuple[int, ...],
    *,
    init_name: str,
    pt_key: str,
    transpose: bool = False,
    shape_adapter: str | None = None,
    expected_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values in state_dict tensor {pt_key!r} for {init_name!r}")

    adapted = arr
    if shape_adapter == "prelu":
        if adapted.ndim == 1 and init_shape == (adapted.shape[0], 1):
            adapted = adapted.reshape(adapted.shape[0], 1)
    elif shape_adapter == "codebook":
        if adapted.ndim == 3 and adapted.shape[0] == 1:
            adapted = adapted[0]

    if transpose:
        if adapted.ndim != 2:
            raise ValueError(
                f"Expected 2D tensor for transposed injection {init_name!r} ({pt_key!r}), "
                f"got shape {tuple(adapted.shape)}"
            )
        adapted = adapted.T

    target_shape = expected_shape if expected_shape is not None else init_shape
    if tuple(adapted.shape) != target_shape or (init_shape and tuple(adapted.shape) != init_shape):
        raise ValueError(
            f"Shape mismatch for {init_name!r} (from {pt_key!r}): "
            f"ONNX expects {init_shape}"
            + (f" (contract {expected_shape})" if expected_shape and expected_shape != init_shape else "")
            + f", got {tuple(adapted.shape)}"
            + (" after transpose" if transpose else "")
        )
    return adapted


def _infer_graph_kind(template_onnx_path: str | Path) -> str | None:
    stem = Path(template_onnx_path).stem.lower()
    if stem in ("gpt_encoder", "gpt_step", "sovits", "vq_encoder"):
        return stem
    return None


def _build_graph_node_specs(
    graph: onnx.GraphProto,
    initializers: dict[str, onnx.TensorProto],
    graph_kind: str | None,
) -> tuple[
    dict[str, tuple[str, tuple[int, ...] | None, bool, str | None]],
    dict[str, tuple[str, tuple[int, ...], bool, str | None]],
    dict[str, tuple[str, tuple[int, int], str, str]],
]:
    """Return ``(anonymous_specs, explicit_named_specs, quant_specs)`` from shared extractor mappings."""
    anonymous_specs: dict[str, tuple[str, tuple[int, ...] | None, bool, str | None]] = {}
    explicit_named_specs: dict[str, tuple[str, tuple[int, ...], bool, str | None]] = {}
    quant_specs: dict[str, tuple[str, tuple[int, int], str, str]] = {}

    if not graph_kind:
        return anonymous_specs, explicit_named_specs, quant_specs

    nodes_by_op_name = {(node.op_type, node.name): node for node in graph.node}

    if graph_kind == "gpt_encoder":
        from gpt_encoder_safetensors import get_matmul_mappings

        for node_name, _out_name, pt_key, expected_shape in get_matmul_mappings():
            node = nodes_by_op_name.get(("MatMul", node_name))
            if node is None:
                raise ValueError(f"gpt_encoder.onnx missing expected MatMul node: {node_name}")
            if len(node.input) < 2 or node.input[1] not in initializers:
                raise ValueError(f"gpt_encoder.onnx node {node_name}: weight input is not an initializer")
            anonymous_specs[node.input[1]] = (pt_key, expected_shape, True, None)

    elif graph_kind == "gpt_step":
        from gpt_step_safetensors import get_linear_mappings

        quantized = any(n.op_type == "MatMulInteger" for n in graph.node)
        for node_name, _out_prefix, pt_key, expected_in, expected_out in get_linear_mappings(quantized):
            if quantized:
                node = nodes_by_op_name.get(("MatMulInteger", node_name))
                if node is None:
                    raise ValueError(f"gpt_step.onnx missing expected MatMulInteger node: {node_name}")
                q_name = node.input[1]
                if not q_name.endswith("_quantized"):
                    raise ValueError(f"gpt_step.onnx node {node_name}: unexpected quantized weight name {q_name}")
                base = q_name[: -len("_quantized")]
                scale_name = base + "_scale"
                zp_name = base + "_zero_point"
                if q_name not in initializers or scale_name not in initializers or zp_name not in initializers:
                    raise ValueError(f"gpt_step.onnx node {node_name}: missing quantized initializers for {base}")
                quant_specs[q_name] = (pt_key, (expected_in, expected_out), scale_name, zp_name)
            else:
                node = nodes_by_op_name.get(("MatMul", node_name))
                if node is None:
                    raise ValueError(f"gpt_step.onnx missing expected MatMul node: {node_name}")
                if len(node.input) < 2 or node.input[1] not in initializers:
                    raise ValueError(f"gpt_step.onnx node {node_name}: weight input is not an initializer")
                anonymous_specs[node.input[1]] = (pt_key, (expected_in, expected_out), True, None)

    elif graph_kind == "sovits":
        from sovits_safetensors import MATMUL_MAP, PRELU_NODE_NAME, PRELU_WEIGHT_KEY

        for node_name, pt_key in MATMUL_MAP.items():
            node = nodes_by_op_name.get(("MatMul", node_name))
            if node is None:
                raise ValueError(f"sovits.onnx missing expected MatMul node: {node_name}")
            if len(node.input) < 2 or node.input[1] not in initializers:
                raise ValueError(f"sovits.onnx node {node_name}: weight input is not an initializer")
            anonymous_specs[node.input[1]] = (pt_key, None, True, None)

        prelu_node = nodes_by_op_name.get(("PRelu", PRELU_NODE_NAME))
        if prelu_node is None:
            raise ValueError(f"sovits.onnx missing expected PRelu node: {PRELU_NODE_NAME}")
        if len(prelu_node.input) < 2 or prelu_node.input[1] not in initializers:
            raise ValueError(f"sovits.onnx node {PRELU_NODE_NAME}: slope input is not an initializer")
        anonymous_specs[prelu_node.input[1]] = (PRELU_WEIGHT_KEY, None, False, "prelu")

        for codebook_init in (
            "vq_model.quantizer.vq.layers.0._codebook.embed",
            "quantizer.vq.layers.0._codebook.embed",
        ):
            if codebook_init in initializers:
                explicit_named_specs[codebook_init] = (
                    "quantizer.vq.layers.0._codebook.embed",
                    (1024, 768),
                    False,
                    "codebook",
                )

    elif graph_kind == "vq_encoder":
        from vq_encoder_safetensors import resolve_vq_encoder_initializers

        for init_name, _out_name, pt_key, expected_shape, transpose in resolve_vq_encoder_initializers(initializers):
            if transpose:
                anonymous_specs[init_name] = (pt_key, expected_shape, True, "codebook")
            else:
                explicit_named_specs[init_name] = (pt_key, expected_shape, False, None)

    return anonymous_specs, explicit_named_specs, quant_specs


def inject_weights_into_model(
    template_onnx_path: str,
    state_dict: dict[str, Any],
    *,
    key_prefixes: list[str] | None = None,
    graph_kind: str | None = None,
) -> tuple[onnx.ModelProto, dict[str, int]]:
    """Inject PyTorch weights into an ONNX template in memory with strict node-aware checks."""
    resolved_kind = graph_kind or _infer_graph_kind(template_onnx_path)
    model = onnx.load(template_onnx_path, load_external_data=False)
    graph = model.graph
    initializers = {init.name: init for init in graph.initializer}

    anonymous_specs, explicit_named_specs, quant_specs = _build_graph_node_specs(
        graph, initializers, resolved_kind
    )

    handled: set[str] = set()
    matched = 0
    anonymous_matched = 0
    quantized_matched = 0

    # 1. Quantized MatMulInteger weights (symmetric per-channel int8 re-quantization).
    for q_name, (pt_key, expected_shape, scale_name, zp_name) in quant_specs.items():
        found_key, matched_tensor = _lookup_state_dict(state_dict, pt_key, key_prefixes)
        if matched_tensor is None:
            raise ValueError(
                f"{Path(template_onnx_path).name}: missing required state_dict key {pt_key!r} "
                f"for quantized initializer {q_name!r}"
            )
        q_init = initializers[q_name]
        scale_init = initializers[scale_name]
        zp_init = initializers[zp_name]

        arr = _to_numpy(matched_tensor).astype(np.float32, copy=False)
        w_in_out = _adapt_and_validate_array(
            arr,
            tuple(q_init.dims),
            init_name=q_name,
            pt_key=found_key or pt_key,
            transpose=True,
            expected_shape=expected_shape,
        )
        q_arr, scale_arr = _symmetric_per_channel_quantize_int8(w_in_out)
        if tuple(scale_init.dims) != scale_arr.shape:
            raise ValueError(
                f"Shape mismatch for {scale_name!r}: ONNX expects {tuple(scale_init.dims)}, got {scale_arr.shape}"
            )
        existing_zp = numpy_helper.to_array(zp_init)
        zp_arr = np.zeros(existing_zp.shape, dtype=existing_zp.dtype)

        q_init.CopyFrom(numpy_helper.from_array(q_arr, name=q_name))
        scale_init.CopyFrom(numpy_helper.from_array(scale_arr, name=scale_name))
        zp_init.CopyFrom(numpy_helper.from_array(zp_arr, name=zp_name))

        handled.update((q_name, scale_name, zp_name))
        matched += 3
        anonymous_matched += 1
        quantized_matched += 1

    # 2. Anonymous MatMul / PRelu / codebook initializers and explicit named specs.
    for is_anonymous, spec_map in ((True, anonymous_specs), (False, explicit_named_specs)):
        for init_name, (pt_key, expected_shape, transpose, shape_adapter) in spec_map.items():
            found_key, matched_tensor = _lookup_state_dict(state_dict, pt_key, key_prefixes)
            if matched_tensor is None:
                raise ValueError(
                    f"{Path(template_onnx_path).name}: missing required state_dict key {pt_key!r} "
                    f"for initializer {init_name!r}"
                )
            init = initializers[init_name]
            target_dtype = np.float16 if init.data_type == TensorProto.FLOAT16 else np.float32
            arr = _to_numpy(matched_tensor)
            adapted = _adapt_and_validate_array(
                arr,
                tuple(init.dims),
                init_name=init_name,
                pt_key=found_key or pt_key,
                transpose=transpose,
                shape_adapter=shape_adapter,
                expected_shape=expected_shape,
            )
            new_init = numpy_helper.from_array(
                np.ascontiguousarray(adapted, dtype=target_dtype),
                name=init_name,
            )
            init.CopyFrom(new_init)
            handled.add(init_name)
            matched += 1
            if is_anonymous:
                anonymous_matched += 1

    # 3. Remaining named initializers.
    unmatched_trainable: list[str] = []
    non_trainable_skipped = 0
    for init in graph.initializer:
        init_name = init.name
        if init_name in handled:
            continue

        found_key, matched_tensor = _lookup_state_dict(state_dict, init_name, key_prefixes)
        if matched_tensor is None:
            is_trainable = init.data_type in _TRAINABLE_DTYPES or init_name.startswith("onnx::")
            if is_trainable:
                unmatched_trainable.append(init_name)
            else:
                non_trainable_skipped += 1
            continue

        target_dtype = np.float16 if init.data_type == TensorProto.FLOAT16 else np.float32
        arr = _to_numpy(matched_tensor)
        adapted = _adapt_and_validate_array(
            arr,
            tuple(init.dims),
            init_name=init_name,
            pt_key=found_key or init_name,
            transpose=False,
        )
        new_init = numpy_helper.from_array(
            np.ascontiguousarray(adapted, dtype=target_dtype),
            name=init_name,
        )
        init.CopyFrom(new_init)
        handled.add(init_name)
        matched += 1

    if unmatched_trainable:
        raise ValueError(
            f"{Path(template_onnx_path).name}: {len(unmatched_trainable)} unmatched trainable initializer(s): "
            f"{unmatched_trainable[:10]}"
        )

    total_inits = len(graph.initializer) - non_trainable_skipped
    stats = {
        "matched": matched,
        "anonymous_matched": anonymous_matched,
        "quantized_matched": quantized_matched,
        "non_trainable_skipped": non_trainable_skipped,
        "total": total_inits,
        "unmatched": 0,
    }
    return model, stats


def inject_weights_to_onnx(
    template_onnx_path: str,
    state_dict: dict[str, Any],
    output_onnx_path: str,
    key_prefixes: list[str] | None = None,
    graph_kind: str | None = None,
) -> dict[str, int]:
    logger.info(f"Injecting weights into {Path(template_onnx_path).name} -> {Path(output_onnx_path).name}...")
    model, stats = inject_weights_into_model(
        template_onnx_path,
        state_dict,
        key_prefixes=key_prefixes,
        graph_kind=graph_kind,
    )
    out_parent = os.path.dirname(os.path.abspath(output_onnx_path))
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)
    onnx.save(model, output_onnx_path)
    match_pct = (stats["matched"] / stats["total"]) * 100 if stats["total"] > 0 else 100.0
    logger.info(
        f"  Matched {stats['matched']}/{stats['total']} initializers ({match_pct:.1f}%, "
        f"anonymous={stats['anonymous_matched']}, quantized={stats['quantized_matched']})."
    )
    return stats


def _resample_poly_numpy(
    samples: np.ndarray,
    orig_sr: int,
    target_sr: int,
    *,
    num_zeros: int = 16,
    beta: float = 8.0,
    rolloff: float = 0.945,
) -> np.ndarray:
    """Bandlimited Kaiser-windowed sinc polyphase resampler in pure NumPy."""
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"Sample rates must be positive, got orig_sr={orig_sr}, target_sr={target_sr}")
    x = np.asarray(samples, dtype=np.float64).reshape(-1)
    if x.size == 0 or orig_sr == target_sr:
        return np.ascontiguousarray(x, dtype=np.float32)

    g = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    target_len = max(1, int(math.ceil(x.size * up / down)))

    scale = min(1.0, up / down)
    cutoff = rolloff * scale
    half_width = num_zeros / cutoff
    half_taps = int(math.ceil(half_width))
    j_offsets = np.arange(-half_taps + 1, half_taps + 1, dtype=np.int64)
    num_taps = j_offsets.size

    pad_left = half_taps - 1
    pad_right = half_taps + 1
    x_pad = np.pad(x, (pad_left, pad_right), mode="constant")

    m = np.arange(target_len, dtype=np.int64)
    m_down = m * down
    n0 = m_down // up
    phases = m_down % up
    i0_beta = float(np.i0(beta))

    if up <= 1024:
        d = np.arange(up, dtype=np.float64)[:, None] / up
        dt = d - j_offsets[None, :]
        u = dt / half_width
        mask = np.abs(u) <= 1.0
        window = np.zeros_like(u)
        window[mask] = np.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - u[mask] ** 2))) / i0_beta
        kernels = cutoff * np.sinc(cutoff * dt) * window
        row_sums = kernels.sum(axis=1, keepdims=True)
        kernels = np.where(row_sums != 0.0, kernels / row_sums, kernels)

        out = np.zeros(target_len, dtype=np.float64)
        base_idx = n0 + pad_left + j_offsets[0]
        for tap_idx in range(num_taps):
            out += x_pad[base_idx + tap_idx] * kernels[phases, tap_idx]
    else:
        out = np.empty(target_len, dtype=np.float64)
        chunk_size = 4096
        for start in range(0, target_len, chunk_size):
            end = min(target_len, start + chunk_size)
            d_chunk = (phases[start:end].astype(np.float64) / up)[:, None]
            dt = d_chunk - j_offsets[None, :]
            u = dt / half_width
            mask = np.abs(u) <= 1.0
            window = np.zeros_like(u)
            window[mask] = np.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - u[mask] ** 2))) / i0_beta
            k_chunk = cutoff * np.sinc(cutoff * dt) * window
            row_sums = k_chunk.sum(axis=1, keepdims=True)
            k_chunk = np.where(row_sums != 0.0, k_chunk / row_sums, k_chunk)
            idx = (n0[start:end] + pad_left)[:, None] + j_offsets[None, :]
            out[start:end] = np.sum(x_pad[idx] * k_chunk, axis=1)

    return np.ascontiguousarray(out, dtype=np.float32)


def resample_audio(samples: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    """Resample mono audio from ``orig_sr`` to ``target_sr`` with anti-aliasing."""
    if orig_sr == target_sr:
        return np.ascontiguousarray(samples, dtype=np.float32)
    try:
        from scipy.signal import resample_poly as _scipy_resample_poly  # type: ignore[import-not-found]
    except ImportError:
        return _resample_poly_numpy(samples, orig_sr, target_sr)

    g = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    resampled = _scipy_resample_poly(
        np.asarray(samples, dtype=np.float64).reshape(-1),
        up,
        down,
        window=("kaiser", 8.0),
    )
    return np.ascontiguousarray(resampled, dtype=np.float32)


def _kaldi_mel_filterbank(
    num_mel_bins: int = 80,
    n_fft: int = 512,
    sample_rate: int = 16000,
    low_freq: float = 20.0,
    high_freq: float = 0.0,
) -> np.ndarray:
    """Compute Kaldi-compatible triangular Mel filterbank in continuous Mel space.

    Matches ``torchaudio.compliance.kaldi.get_mel_banks`` with zero-padded Nyquist bin,
    returning shape ``(num_mel_bins, n_fft // 2 + 1)`` float64.
    """
    num_fft_bins = n_fft // 2
    nyquist = 0.5 * sample_rate
    resolved_high = nyquist + high_freq if high_freq <= 0.0 else high_freq
    if low_freq < 0.0 or low_freq >= nyquist:
        raise ValueError(f"Invalid low_freq={low_freq} for sample_rate={sample_rate}")
    if resolved_high <= low_freq or resolved_high > nyquist:
        raise ValueError(f"Invalid high_freq={high_freq} (resolved {resolved_high}) for sample_rate={sample_rate}")

    fft_bin_width = sample_rate / float(n_fft)
    mel_low = 1127.0 * np.log(1.0 + low_freq / 700.0)
    mel_high = 1127.0 * np.log(1.0 + resolved_high / 700.0)
    mel_delta = (mel_high - mel_low) / (num_mel_bins + 1)

    bin_idx = np.arange(num_mel_bins, dtype=np.float64)[:, None]
    left_mel = mel_low + bin_idx * mel_delta
    center_mel = mel_low + (bin_idx + 1.0) * mel_delta
    right_mel = mel_low + (bin_idx + 2.0) * mel_delta

    fft_freqs = fft_bin_width * np.arange(num_fft_bins, dtype=np.float64)[None, :]
    mel_freqs = 1127.0 * np.log(1.0 + fft_freqs / 700.0)

    up_slope = (mel_freqs - left_mel) / (center_mel - left_mel)
    down_slope = (right_mel - mel_freqs) / (right_mel - center_mel)
    filters = np.maximum(0.0, np.minimum(up_slope, down_slope))

    # Pad Nyquist bin (k = n_fft // 2) with zeros to match Kaldi / torchaudio.
    return np.pad(filters, ((0, 0), (0, 1)), mode="constant")


def load_audio_16k(audio_path: str | Path) -> np.ndarray:
    """Load an audio file as mono float32 waveform at 16 kHz."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Reference audio not found: {path}")

    samples: np.ndarray | None = None
    sample_rate: int | None = None

    try:
        with wave.open(str(path), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)

        if sampwidth == 1:
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sampwidth == 2:
            data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sampwidth == 3:
            raw_bytes = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            signed = (
                raw_bytes[:, 0].astype(np.int32)
                | (raw_bytes[:, 1].astype(np.int32) << 8)
                | (raw_bytes[:, 2].astype(np.int32) << 16)
            )
            signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
            data = signed.astype(np.float32) / 8388608.0
        elif sampwidth == 4:
            data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)
        samples = data
    except wave.Error:
        samples = None

    if samples is None:
        try:
            import soundfile as sf  # type: ignore[import-not-found]

            data, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = data.mean(axis=1)
            samples = np.asarray(data, dtype=np.float32)
        except Exception as exc:
            raise ValueError(f"Unable to read reference audio {path}: {exc}") from exc

    if samples.size == 0 or sample_rate is None or sample_rate <= 0:
        raise ValueError(f"Reference audio is empty or has invalid sample rate: {path}")

    if sample_rate != 16000:
        samples = resample_audio(samples, sample_rate, 16000)

    return np.ascontiguousarray(samples, dtype=np.float32)


def compute_fbank_80(
    audio_16k: np.ndarray,
    sample_rate: int = 16000,
    *,
    num_mel_bins: int = 80,
    frame_length_ms: float = 25.0,
    frame_shift_ms: float = 10.0,
    preemphasis_coefficient: float = 0.97,
    low_freq: float = 20.0,
    high_freq: float = 0.0,
) -> np.ndarray:
    """Compute Kaldi-compatible 80-bin log-Mel FBank features ``[1, T, 80]`` float32 for ERes2NetV2 ``sv.onnx``.

    Matches ``torchaudio.compliance.kaldi.fbank`` defaults
    (``sample_frequency=16000``, ``num_mel_bins=80``, ``frame_length=25.0``, ``frame_shift=10.0``,
    ``dither=0.0``, ``preemphasis_coefficient=0.97``, ``remove_dc_offset=True``,
    ``window_type="povey"``, ``low_freq=20.0``, ``high_freq=0.0``) followed by per-utterance CMVN.
    """
    waveform = np.asarray(audio_16k, dtype=np.float64).reshape(-1)
    frame_length = int(sample_rate * frame_length_ms * 0.001)  # 400
    frame_shift = int(sample_rate * frame_shift_ms * 0.001)    # 160
    n_fft = 1 << (frame_length - 1).bit_length()               # 512

    if waveform.size < frame_length:
        waveform = np.pad(waveform, (0, frame_length - waveform.size))

    num_frames = (waveform.size - frame_length) // frame_shift + 1
    indices = np.arange(frame_length)[None, :] + np.arange(num_frames)[:, None] * frame_shift
    frames = waveform[indices]

    # Per-frame DC offset removal (Kaldi remove_dc_offset=True)
    frames = frames - np.mean(frames, axis=1, keepdims=True)

    # Kaldi pre-emphasis (0.97) with replicated first sample per frame
    if preemphasis_coefficient != 0.0:
        prev = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
        frames = frames - preemphasis_coefficient * prev

    # Povey window: hann(L, periodic=False) ** 0.85
    hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(frame_length, dtype=np.float64) / (frame_length - 1))
    window = np.power(hann, 0.85)
    windowed = frames * window[None, :]

    # Power spectrum [T, n_fft // 2 + 1]
    spec = np.abs(np.fft.rfft(windowed, n=n_fft, axis=1)) ** 2

    # Continuous Mel-frequency triangular filterbank
    filters = _kaldi_mel_filterbank(
        num_mel_bins=num_mel_bins,
        n_fft=n_fft,
        sample_rate=sample_rate,
        low_freq=low_freq,
        high_freq=high_freq,
    )

    # Kaldi energy floor (float32 eps), natural log, and per-utterance CMVN
    eps = float(np.finfo(np.float32).eps)
    mel_energies = np.maximum(spec @ filters.T, eps)
    fbank = np.log(mel_energies).astype(np.float32)
    fbank = fbank - np.mean(fbank, axis=0, keepdims=True)
    return np.ascontiguousarray(fbank[None, :, :], dtype=np.float32)


def validate_sv_emb_array(arr: np.ndarray, source_desc: str) -> np.ndarray:
    if arr.dtype != np.float32:
        raise ValueError(f"{source_desc}: expected float32 speaker embedding, got {arr.dtype}")
    if arr.size != SV_EMB_ELEMENTS:
        raise ValueError(
            f"{source_desc}: expected {SV_EMB_ELEMENTS} float32 elements, got {arr.size} (shape {arr.shape})"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{source_desc}: speaker embedding contains non-finite values")
    return np.ascontiguousarray(arr.reshape(1, SV_EMB_ELEMENTS), dtype=np.float32)


def compute_sv_emb_from_audio(
    ref_audio_path: str | Path,
    templates_dir: Path,
    sv_model_path: str | Path | None = None,
) -> np.ndarray:
    """Compute a (1, 20480) float32 speaker embedding from ``ref_audio_path`` using ``sv.onnx``."""
    sv_onnx = Path(sv_model_path) if sv_model_path else (templates_dir / "sv.onnx")
    if not sv_onnx.is_file():
        raise FileNotFoundError(
            f"Cannot compute sv_emb.npy from --ref_audio: speaker encoder model not found at {sv_onnx}. "
            "Provide --sv_model <path/to/sv.onnx>, supply a precomputed --sv_emb <path/to/sv_emb.npy>, "
            "or place sv.onnx in the templates directory."
        )

    audio_16k = load_audio_16k(ref_audio_path)
    model = onnx.load(str(sv_onnx))
    if not model.graph.input:
        raise ValueError(f"Invalid sv.onnx model (no graph inputs): {sv_onnx}")
    inp = model.graph.input[0]
    input_name = inp.name
    input_rank = len(inp.type.tensor_type.shape.dim)
    if input_rank == 2:
        feed_array = np.ascontiguousarray(audio_16k[None, :], dtype=np.float32)
    else:
        feed_array = compute_fbank_80(audio_16k)

    raw_out: np.ndarray | None = None
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        sess = ort.InferenceSession(str(sv_onnx), providers=["CPUExecutionProvider"])
        raw_out = np.asarray(sess.run(None, {input_name: feed_array})[0], dtype=np.float32)
    except ImportError:
        from onnx.reference import ReferenceEvaluator

        evaluator = ReferenceEvaluator(model)
        raw_out = np.asarray(evaluator.run(None, {input_name: feed_array})[0], dtype=np.float32)

    return validate_sv_emb_array(raw_out, f"sv.onnx({Path(ref_audio_path).name})")


def prepare_sv_emb(
    templates_dir: Path,
    *,
    ref_audio: str | None = None,
    sv_emb_path: str | None = None,
    sv_model_path: str | None = None,
    allow_template_sv_emb: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Resolve and validate speaker embedding in memory before writing any output files."""
    if ref_audio and sv_emb_path:
        raise ValueError("Pass either --ref_audio or --sv_emb, not both.")

    if ref_audio:
        logger.info(f"Computing sv_emb.npy from reference audio: {ref_audio}...")
        emb = compute_sv_emb_from_audio(ref_audio, templates_dir, sv_model_path=sv_model_path)
        meta: dict[str, Any] = {
            "source": "ref_audio",
            "ref_audio": os.path.basename(ref_audio),
            "ref_audio_sha256": sha256_file(ref_audio),
            "feature_pipeline": SV_EMB_FEATURE_PIPELINE,
            "resampler": SV_EMB_RESAMPLER,
            "elements": SV_EMB_ELEMENTS,
            "dtype": "float32",
        }
        return emb, meta

    if sv_emb_path:
        src = Path(sv_emb_path)
        if not src.is_file():
            raise FileNotFoundError(f"Speaker embedding file not found: {src}")
        arr = np.load(str(src), allow_pickle=False)
        emb = validate_sv_emb_array(arr, str(src))
        meta = {
            "source": "explicit_sv_emb",
            "sv_emb_file": src.name,
            "elements": SV_EMB_ELEMENTS,
            "dtype": "float32",
        }
        return emb, meta

    if allow_template_sv_emb:
        tmpl_sv = templates_dir / "sv_emb.npy"
        if not tmpl_sv.is_file():
            raise FileNotFoundError(f"Template sv_emb.npy not found in {templates_dir}")
        arr = np.load(str(tmpl_sv), allow_pickle=False)
        emb = validate_sv_emb_array(arr, str(tmpl_sv))
        logger.warning(
            "Using template sv_emb.npy fallback (--allow_template_sv_emb explicitly enabled): %s",
            tmpl_sv,
        )
        meta = {
            "source": "template_fallback",
            "template_fallback": True,
            "elements": SV_EMB_ELEMENTS,
            "dtype": "float32",
        }
        return emb, meta

    raise ValueError(
        "v2ProPlus conversion requires speaker embedding input: pass --ref_audio <wav> to compute sv_emb.npy, "
        "--sv_emb <path/to/sv_emb.npy> to supply an explicit 20480-element float32 embedding, "
        "or --allow_template_sv_emb to explicitly opt into copying the template sv_emb.npy."
    )


def generate_config_json(
    sovits_ckpt: dict,
    gpt_ckpt: dict,
    template_config_path: str,
    output_path: str,
    provenance: dict[str, Any] | None = None,
):
    logger.info(f"Generating config.json -> {output_path}...")
    base_config: dict[str, Any] = {}
    if os.path.isfile(template_config_path):
        with open(template_config_path, "r", encoding="utf-8") as f:
            base_config = json.load(f)

    # Extract config from SoVITS ckpt if available
    if isinstance(sovits_ckpt, dict):
        if "config" in sovits_ckpt and isinstance(sovits_ckpt["config"], dict):
            for k, v in sovits_ckpt["config"].items():
                base_config[k] = v
        if "symbol_to_id" in sovits_ckpt and isinstance(sovits_ckpt["symbol_to_id"], dict):
            base_config["symbol_to_id"] = sovits_ckpt["symbol_to_id"]

    # Ensure model.version is v2ProPlus (only called after validate_v2_checkpoints passes)
    if "model" not in base_config or not isinstance(base_config["model"], dict):
        base_config["model"] = {}
    base_config["model"]["version"] = "v2ProPlus"

    if "export_options" not in base_config:
        base_config["export_options"] = {"max_len": 2000, "dynamic_axes": True}

    if provenance is not None:
        base_config["provenance"] = provenance

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(base_config, f, indent=2, ensure_ascii=False)
    logger.info("  config.json generated successfully.")


def copy_or_link_base_models(template_dir: Path, out_dir: Path):
    # Legacy sv.onnx is intentionally excluded: TtsEngineV2 requires sv_emb.npy and no longer runs sv.onnx.
    for base_file in ["bert.onnx", "ssl.onnx"]:
        src = template_dir / base_file
        dst = out_dir / base_file
        if src.exists() and not dst.exists():
            logger.info(f"Copying base model: {base_file}...")
            shutil.copy2(str(src), str(dst))


def _normalize_canonical_path(path: str | Path) -> str:
    """Resolve symlinks and normalize path case on case-insensitive platforms."""
    resolved = os.path.realpath(os.path.abspath(os.fspath(path)))
    normalized = os.path.normcase(resolved)
    if sys.platform == "darwin":
        normalized = normalized.casefold()
    return normalized


def is_same_directory_path(path_a: str | Path | None, path_b: str | Path | None) -> bool:
    """Return True when two directory paths resolve to the same canonical target."""
    if not path_a or not path_b:
        return False
    real_a = os.path.realpath(os.path.abspath(os.fspath(path_a)))
    real_b = os.path.realpath(os.path.abspath(os.fspath(path_b)))
    if os.path.exists(real_a) and os.path.exists(real_b):
        try:
            if os.path.samefile(real_a, real_b):
                return True
        except OSError:
            pass
    return _normalize_canonical_path(real_a) == _normalize_canonical_path(real_b)


def ensure_output_not_templates_dir(out_dir: str | Path, templates_dir: str | Path | None) -> None:
    """Reject conversions whose output directory resolves to the shared template directory."""
    if templates_dir and is_same_directory_path(out_dir, templates_dir):
        raise ValueError(
            f"输出目录 ({out_dir}) 不能与共享模板目录 ({templates_dir}) 相同，"
            "请指定其他输出目录以免覆盖共享基础模型。"
        )


def convert_v2(
    gpt_path: str,
    sovits_path: str,
    out_dir: str,
    templates_dir: str = "resources/models_v2/default",
    ref_audio: str | None = None,
    *,
    sv_emb_path: str | None = None,
    sv_model_path: str | None = None,
    allow_template_sv_emb: bool = False,
    allow_unsafe_pickle: bool = False,
) -> dict[str, Any]:
    ensure_output_not_templates_dir(out_dir, templates_dir)
    out = Path(out_dir)
    tmpl = Path(templates_dir)

    if not tmpl.exists():
        raise FileNotFoundError(f"V2 ONNX templates directory not found: {tmpl}")

    # 1. Load and strictly validate checkpoints before touching out_dir.
    gpt_raw = load_checkpoint(gpt_path, "GPT checkpoint", allow_unsafe_pickle=allow_unsafe_pickle)
    sovits_raw = load_checkpoint(sovits_path, "SoVITS checkpoint", allow_unsafe_pickle=allow_unsafe_pickle)

    gpt_sd = extract_state_dict(gpt_raw)
    sovits_sd = extract_state_dict(sovits_raw)
    validate_v2_checkpoints(gpt_sd, sovits_sd)

    gpt_sha256 = sha256_file(gpt_path)
    sovits_sha256 = sha256_file(sovits_path)

    # 2. Resolve and validate speaker embedding before writing anything.
    sv_emb_array, sv_emb_meta = prepare_sv_emb(
        tmpl,
        ref_audio=ref_audio,
        sv_emb_path=sv_emb_path,
        sv_model_path=sv_model_path,
        allow_template_sv_emb=allow_template_sv_emb,
    )

    # 3. Inject all 4 ONNX graphs in memory first so any shape mismatch or missing key
    #    fails cleanly without creating/populating out_dir.
    graph_specs = [
        ("sovits", "sovits.onnx", sovits_sd, ["vq_model", "model"]),
        ("vq_encoder", "vq_encoder.onnx", sovits_sd, ["vq_model", "vq_model.enc_p"]),
        ("gpt_encoder", "gpt_encoder.onnx", gpt_sd, ["t2s_model", "t2s_model.model", "model"]),
        ("gpt_step", "gpt_step.onnx", gpt_sd, ["t2s_model", "t2s_model.model", "model"]),
    ]
    injected_models: list[tuple[str, onnx.ModelProto, dict[str, int]]] = []
    injected_stats: dict[str, dict[str, int]] = {}
    for kind, filename, sd, prefixes in graph_specs:
        template_path = tmpl / filename
        if not template_path.is_file():
            raise FileNotFoundError(f"Required V2 template ONNX not found: {template_path}")
        logger.info(f"Injecting weights into {filename}...")
        model, stats = inject_weights_into_model(
            str(template_path),
            sd,
            key_prefixes=prefixes,
            graph_kind=kind,
        )
        match_pct = (stats["matched"] / stats["total"]) * 100 if stats["total"] > 0 else 100.0
        logger.info(
            f"  {filename}: matched {stats['matched']}/{stats['total']} initializers ({match_pct:.1f}%, "
            f"anonymous={stats['anonymous_matched']}, quantized={stats['quantized_matched']})."
        )
        injected_models.append((filename, model, stats))
        injected_stats[kind] = stats

    # 4. All validations and injections succeeded; now materialize out_dir atomically.
    out.mkdir(parents=True, exist_ok=True)

    sv_emb_out = out / "sv_emb.npy"
    np.save(str(sv_emb_out), sv_emb_array)
    sv_emb_meta["sha256"] = sha256_file(sv_emb_out)

    provenance: dict[str, Any] = {
        "schema": PROVENANCE_SCHEMA,
        "converter": "v2_converter.py",
        "model_version": "v2ProPlus",
        "checkpoints": {
            "gpt": {
                "filename": os.path.basename(gpt_path),
                "sha256": gpt_sha256,
            },
            "sovits": {
                "filename": os.path.basename(sovits_path),
                "sha256": sovits_sha256,
            },
        },
        "injected_tensors": injected_stats,
        "sv_emb": sv_emb_meta,
    }

    generate_config_json(
        sovits_raw,
        gpt_raw,
        str(tmpl / "config.json"),
        str(out / "config.json"),
        provenance=provenance,
    )

    for filename, model, _stats in injected_models:
        onnx.save(model, str(out / filename))

    # 5. Copy base shared models (bert.onnx, ssl.onnx only; never legacy sv.onnx).
    copy_or_link_base_models(tmpl, out)

    logger.info(f"\n✅ V2 conversion complete! Models saved to: {out.resolve()}")
    return provenance


def _resolve_templates(explicit: str | None) -> str | None:
    """解析共享基础模型目录。

    相对路径按“当前目录”和“仓库根目录”依次尝试（Web 调起时 CWD 是 tools/converter，
    直接用 ``resources/models_v2/default`` 会解析失败，而 v5 一旦拿不到模板会**静默**
    不拷 GPT/BERT/HuBERT，产出一个跑不起来的模型目录，所以必须显式报错。
    """
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    else:
        candidates.append(Path("resources/models_v2/default"))
        candidates.append(Path(__file__).resolve().parents[2] / "resources" / "models_v2" / "default")

    for cand in candidates:
        if cand.is_dir():
            return str(cand.resolve())
    return None


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="AstraTTS V2 引擎 ONNX 模型转换器 (v2ProPlus / v5turbo / v5dev)")
    parser.add_argument("--sovits", type=str, required=True, help="SoVITS .pth 路径（v5 传 s2Gv5turbo.pth）")
    parser.add_argument("--gpt", type=str, default=None, help="GPT .ckpt 路径（v5 可省略，会复用模板目录中的共享 GPT）")
    parser.add_argument("--vocoder", type=str, default=None, help="v5 48kHz 声码器 .pth（v5 必填）")
    parser.add_argument("--out", type=str, required=True, help="输出目录")
    parser.add_argument("--templates", type=str, default=None,
                        help="模板 / 共享基础模型目录（默认自动探测 resources/models_v2/default）")
    parser.add_argument("--ref_audio", type=str, default=None, help="用于计算 20480 维 float32 sv_emb.npy 的参考音频")
    parser.add_argument("--sv_emb", type=str, default=None, help="显式指定已有的 20480 维 float32 sv_emb.npy 文件路径")
    parser.add_argument("--sv_model", type=str, default=None, help="可选：用于 --ref_audio 计算的 sv.onnx 路径（默认在 --templates 中查找）")
    parser.add_argument("--allow_template_sv_emb", "--allow-template-sv-emb", dest="allow_template_sv_emb",
                        action="store_true",
                        help="显式允许在未提供 --ref_audio / --sv_emb 时回退复制模板目录中的 sv_emb.npy")
    parser.add_argument("--model_version", type=str, default=None, choices=["v5turbo", "v5dev"],
                        help="显式声明 v5 变体（v5 checkpoint 一般不声明 model.version）")
    parser.add_argument("--upstream", type=str, default=None,
                        help="GPT-SoVITS 上游 checkout 路径（默认自动探测 %%TEMP%%/GPT-SoVITS-upstream）")
    parser.add_argument("--strict-upstream", action="store_true",
                        help="严格上游模式：禁用 TEMP/TMP/TMPDIR 与当前目录的自动探测")
    parser.add_argument("--allow-unsafe-pickle", action="store_true",
                        help="（仅限受信任的 CLI 离线场景）在 weights_only=True 失败时允许回退 weights_only=False")
    parser.add_argument(
        "--no_verify",
        action="store_true",
        help="跳过 ONNX Runtime / PyTorch 数值对齐检查（除非同时指定 --skip-verify，否则仍会执行模型目录结构与张量校验）",
    )
    parser.add_argument("--precision", type=str, default=None, choices=["fp32", "fp16-weights"],
                        help="v5 导出精度（默认 fp16-weights：权重存 fp16、计算仍为 fp32，体积约减半）")
    parser.add_argument("--no_native", action="store_true",
                        help="只生成 ONNX，不自动调用 native_safetensors.py 生成 V2 引擎所需的 .safetensors")
    parser.add_argument("--skip-verify", action="store_true",
                        help="跳过 native_safetensors 生成后的模型目录校验")

    args = parser.parse_args(argv)

    is_v5 = args.model_version is not None
    preloaded = None
    if not is_v5 and args.vocoder:
        # 已显式给出声码器，说明调用方就是按 v5 来的：直接声明为 v5，
        # 避免探测阶段因环境缺依赖（x_transformers 等）而误判成 v2。
        is_v5 = True
    if not is_v5:
        # 未显式声明时，按 checkpoint 结构探测 v5（顺带避免后面重复加载一次大文件）
        from v5_export import detect_version, load_checkpoint as load_v5_checkpoint

        try:
            preloaded = (
                load_v5_checkpoint(args.sovits, allow_unsafe_pickle=True)
                if args.allow_unsafe_pickle
                else load_v5_checkpoint(args.sovits)
            )
            detect_version(preloaded, None)
            is_v5 = True
            logger.info("检测到 v5 SoVITS 结构，进入真实导出路径")
        except UnsupportedCheckpointVersionError as exc:
            logger.error("%s", exc)
            raise SystemExit(1) from exc
        except ValueError as exc:
            logger.debug("非 v5 checkpoint: %s", exc)
            is_v5 = False

    templates = _resolve_templates(args.templates)
    if templates is None:
        parser.error(
            "找不到共享基础模型目录（--templates）。v2/v5 都需要其中的 "
            "bert/ssl/gpt_encoder/gpt_step 等子图，否则产出的模型目录无法加载。"
        )
    if is_same_directory_path(args.out, templates):
        parser.error(
            f"输出目录 (--out) 不能与共享模板目录 (--templates) 相同: {templates}。"
            "请指定其他输出目录（如 resources/models_v2/<avatar_id>），以免覆盖共享基础模型。"
        )

    if is_v5:
        if not args.vocoder:
            parser.error("v5 模型转换必须提供 --vocoder（48 kHz 声码器权重）")
        from v5_export import export_v5

        if preloaded is None:
            from v5_export import load_checkpoint as load_v5_checkpoint

            preloaded = (
                load_v5_checkpoint(args.sovits, allow_unsafe_pickle=True)
                if args.allow_unsafe_pickle
                else load_v5_checkpoint(args.sovits)
            )

        export_v5(
            sovits_path=args.sovits,
            vocoder_path=args.vocoder,
            out_dir=args.out,
            model_version=args.model_version,
            templates_dir=templates,
            upstream_dir=args.upstream,
            verify=not args.no_verify,
            ckpt=preloaded,
            precision=args.precision or "fp16-weights",
            gpt_path=args.gpt,
            strict_upstream=args.strict_upstream,
            allow_unsafe_pickle=args.allow_unsafe_pickle,
        )
        if not args.no_native:
            from native_safetensors import convert_model as convert_native

            convert_native(
                model_dir=Path(args.out),
                templates=Path(templates),
                fmt="v5",
                vocoder=Path(args.vocoder),
                verify=not args.skip_verify,
                allow_unsafe_pickle=args.allow_unsafe_pickle,
                allow_unverified_export=args.no_verify,
                # V5 verification defaults to strict; --no_verify must opt out explicitly
                # so allow_unverified_export can accept an intentionally unverified export.
                strict=(False if args.no_verify else None),
            )
        return

    if not args.gpt:
        parser.error("v2 模型转换必须提供 --gpt（v5 请用 --vocoder 或 --model_version 声明）")
    convert_v2(
        args.gpt,
        args.sovits,
        args.out,
        templates,
        args.ref_audio,
        sv_emb_path=args.sv_emb,
        sv_model_path=args.sv_model,
        allow_template_sv_emb=args.allow_template_sv_emb,
        allow_unsafe_pickle=args.allow_unsafe_pickle,
    )
    if not args.no_native:
        from native_safetensors import convert_model as convert_native

        convert_native(
            model_dir=Path(args.out),
            templates=Path(templates),
            fmt="v2",
            verify=not args.skip_verify,
            allow_template_sv_emb=args.allow_template_sv_emb,
        )


if __name__ == "__main__":
    main()
