#!/usr/bin/env python3
"""Unit tests for V5 custom GPT strict injection, FP16 support, ORT parity, and CLI wiring."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

_CONVERTER_DIR = str(Path(__file__).resolve().parent)
if _CONVERTER_DIR not in sys.path:
    sys.path.insert(0, _CONVERTER_DIR)

try:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    HAS_ONNX = True
    _ONNX_IMPORT_ERR: ImportError | None = None
except ImportError as exc:  # pragma: no cover - stdlib-only environment
    HAS_ONNX = False
    _ONNX_IMPORT_ERR = exc

try:
    import onnxruntime as ort
    import torch
    from safetensors import safe_open

    HAS_TORCH_ORT = True
    _TORCH_ORT_ERR: ImportError | None = None
except ImportError as exc:  # pragma: no cover - stdlib-only environment
    HAS_TORCH_ORT = False
    _TORCH_ORT_ERR = exc

HAS_ML_DEPS = HAS_ONNX and HAS_TORCH_ORT

if os.environ.get("ASTRATTS_REQUIRE_ML_DEPS") == "1":
    if not HAS_ONNX:
        raise RuntimeError(f"ASTRATTS_REQUIRE_ML_DEPS=1 set but onnx/numpy missing: {_ONNX_IMPORT_ERR}")
    if not HAS_TORCH_ORT:
        raise RuntimeError(f"ASTRATTS_REQUIRE_ML_DEPS=1 set but torch/onnxruntime/safetensors missing: {_TORCH_ORT_ERR}")

try:
    import v5_export  # noqa: E402
except ModuleNotFoundError:
    _boot_np = types.ModuleType("numpy")
    _boot_np.float32 = "float32"
    _boot_np.float16 = "float16"
    _boot_np.finfo = lambda dtype: types.SimpleNamespace(
        max=65504.0 if dtype == "float16" else 3.4028235e38
    )
    with mock.patch.dict(sys.modules, {"numpy": _boot_np}):
        import v5_export  # noqa: E402


def _make_symbol_table(count: int = 732) -> dict[str, int]:
    return {f"sym_{i}": i for i in range(count)}


def _build_gpt_state_dict(seed: int = 17, *, as_torch: bool = True) -> dict[str, object]:
    rng = np.random.default_rng(seed)

    def t(shape: tuple[int, ...], scale: float = 0.05):
        arr = (rng.standard_normal(shape).astype(np.float32)) * scale
        return torch.from_numpy(arr) if (as_torch and HAS_TORCH_ORT) else arr

    sd: dict[str, object] = {
        "model.ar_text_position.alpha": t((1,), 0.5),
        "model.ar_audio_position.alpha": t((1,), 0.5),
        "model.ar_text_embedding.word_embeddings.weight": t((732, 512)),
        "model.ar_audio_embedding.word_embeddings.weight": t((1025, 512)),
        "model.bert_proj.weight": t((512, 1024)),
        "model.bert_proj.bias": t((512,)),
        "model.ar_predict_layer.weight": t((1025, 512)),
    }
    for n in range(24):
        base = f"model.h.layers.{n}"
        sd[f"{base}.self_attn.in_proj_weight"] = t((1536, 512))
        sd[f"{base}.self_attn.in_proj_bias"] = t((1536,))
        sd[f"{base}.self_attn.out_proj.weight"] = t((512, 512))
        sd[f"{base}.self_attn.out_proj.bias"] = t((512,))
        sd[f"{base}.linear1.weight"] = t((2048, 512))
        sd[f"{base}.linear1.bias"] = t((2048,))
        sd[f"{base}.linear2.weight"] = t((512, 2048))
        sd[f"{base}.linear2.bias"] = t((512,))
        sd[f"{base}.norm1.weight"] = (
            torch.ones(512, dtype=torch.float32) + t((512,), 0.02)
            if (as_torch and HAS_TORCH_ORT)
            else np.ones(512, dtype=np.float32) + t((512,), 0.02)
        )
        sd[f"{base}.norm1.bias"] = t((512,), 0.02)
        sd[f"{base}.norm2.weight"] = (
            torch.ones(512, dtype=torch.float32) + t((512,), 0.02)
            if (as_torch and HAS_TORCH_ORT)
            else np.ones(512, dtype=np.float32) + t((512,), 0.02)
        )
        sd[f"{base}.norm2.bias"] = t((512,), 0.02)
    return sd


def _sinusoidal_pe_np(max_pos: int = 4000, hidden: int = 512) -> "np.ndarray":
    position = np.arange(0, max_pos, dtype=np.float32)[:, None]
    div_term = np.exp(np.arange(0, hidden, 2, dtype=np.float32) * (-math.log(10000.0) / hidden))
    pe = np.zeros((max_pos, hidden), dtype=np.float32)
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)
    return pe


def _build_gpt_encoder_template(
    path: Path,
    *,
    dtype: str = "fp32",
    cast_wrapped_fp16: bool = False,
    extra_inits: list | None = None,
) -> None:
    from gpt_encoder_safetensors import get_matmul_mappings

    np_dtype = np.float16 if dtype == "fp16" else np.float32
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def add_init(name: str, shape: tuple[int, ...]) -> None:
        inits.append(numpy_helper.from_array(np.zeros(shape, dtype=np_dtype), name=name))

    pos_tensor = numpy_helper.from_array(_sinusoidal_pe_np(4000, 512)[None, :, :])
    nodes.append(
        helper.make_node("Constant", [], ["pos_out"], name="/ar_text_position/Constant_2", value=pos_tensor)
    )

    add_init("t2s_model.model.ar_text_position.alpha", (1,))
    add_init("t2s_model.model.ar_audio_position.alpha", (1,))
    add_init("t2s_model.model.ar_text_embedding.word_embeddings.weight", (732, 512))
    add_init("t2s_model.model.ar_audio_embedding.word_embeddings.weight", (1025, 512))
    add_init("t2s_model.model.bert_proj.bias", (512,))

    for idx, (node_name, _out_name, _pt_key, shape) in enumerate(get_matmul_mappings()):
        anon_name = f"onnx::MatMul_{1000 + idx}"
        if cast_wrapped_fp16:
            fp16_name = f"{anon_name}__fp16"
            inits.append(numpy_helper.from_array(np.zeros(shape, dtype=np.float16), name=fp16_name))
            nodes.append(
                helper.make_node("Cast", [fp16_name], [anon_name], name=f"/Cast_{idx}", to=TensorProto.FLOAT)
            )
        else:
            add_init(anon_name, shape)
        nodes.append(helper.make_node("MatMul", ["x", anon_name], [f"mm_out_{idx}"], name=node_name))

    for n in range(24):
        base = f"t2s_model.model.h.layers.{n}"
        add_init(f"{base}.self_attn.in_proj_bias", (1536,))
        add_init(f"{base}.self_attn.out_proj.bias", (512,))
        add_init(f"{base}.linear1.bias", (2048,))
        add_init(f"{base}.linear2.bias", (512,))
        add_init(f"{base}.norm1.weight", (512,))
        add_init(f"{base}.norm1.bias", (512,))
        add_init(f"{base}.norm2.weight", (512,))
        add_init(f"{base}.norm2.bias", (512,))

    if extra_inits:
        inits.extend(extra_inits)

    graph = helper.make_graph(
        nodes,
        "synthetic_gpt_encoder",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 512])],
        [helper.make_tensor_value_info("mm_out_0", TensorProto.FLOAT, [1, 512])],
        initializer=inits,
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(path))


def _build_gpt_step_template(
    path: Path,
    *,
    dtype: str = "fp32",
    quantized: bool = False,
    extra_inits: list | None = None,
) -> None:
    from gpt_step_safetensors import get_linear_mappings

    np_dtype = np.float16 if dtype == "fp16" else np.float32
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def add_init(name: str, shape: tuple[int, ...]) -> None:
        inits.append(numpy_helper.from_array(np.zeros(shape, dtype=np_dtype), name=name))

    pos_tensor = numpy_helper.from_array(_sinusoidal_pe_np(4000, 512)[None, :, :], name="pos_value")
    nodes.append(helper.make_node("Constant", [], ["/Constant_52_output_0"], name="/Constant_52", value=pos_tensor))
    nodes.append(helper.make_node("Identity", ["/Constant_52_output_0"], ["pos_used"], name="/PosUse"))

    add_init("t2s_model.model.ar_audio_position.alpha", (1,))
    add_init("t2s_model.model.ar_audio_embedding.word_embeddings.weight", (1025, 512))

    for idx, (node_name, _out_prefix, _pt_key, in_dim, out_dim) in enumerate(get_linear_mappings(quantized)):
        if quantized:
            base = f"onnx::MatMul_{2000 + idx}"
            q_name = f"{base}_quantized"
            s_name = f"{base}_scale"
            zp_name = f"{base}_zero_point"
            inits.append(numpy_helper.from_array(np.zeros((in_dim, out_dim), dtype=np.int8), name=q_name))
            inits.append(numpy_helper.from_array(np.ones((out_dim,), dtype=np.float32), name=s_name))
            inits.append(numpy_helper.from_array(np.zeros((out_dim,), dtype=np.int8), name=zp_name))
            nodes.append(
                helper.make_node("MatMulInteger", ["x_q", q_name, "x_zp", zp_name], [f"qmm_{idx}"], name=node_name)
            )
        else:
            w_name = f"onnx::MatMul_{2000 + idx}"
            add_init(w_name, (in_dim, out_dim))
            nodes.append(helper.make_node("MatMul", ["x", w_name], [f"mm_{idx}"], name=node_name))

    for n in range(24):
        base = f"t2s_model.model.h.layers.{n}"
        add_init(f"{base}.self_attn.in_proj_bias", (1536,))
        add_init(f"{base}.self_attn.out_proj.bias", (512,))
        add_init(f"{base}.linear1.bias", (2048,))
        add_init(f"{base}.linear2.bias", (512,))
        add_init(f"{base}.norm1.weight", (512,))
        add_init(f"{base}.norm1.bias", (512,))
        add_init(f"{base}.norm2.weight", (512,))
        add_init(f"{base}.norm2.bias", (512,))

    if extra_inits:
        inits.extend(extra_inits)

    graph = helper.make_graph(
        nodes,
        "synthetic_gpt_step",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 512])],
        [helper.make_tensor_value_info("pos_used", TensorProto.FLOAT, [1, 4000, 512])],
        initializer=inits,
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(path))


def _build_runnable_gpt_encoder_template(path: Path) -> None:
    """Build a real, ORT-executable 24-layer gpt_encoder.onnx with zeroed initializers and canonical node names."""
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def add_f32(name: str, shape: tuple[int, ...]) -> None:
        inits.append(numpy_helper.from_array(np.zeros(shape, dtype=np.float32), name=name))

    def add_const(name: str, arr: np.ndarray) -> str:
        t = numpy_helper.from_array(arr)
        nodes.append(helper.make_node("Constant", [], [name], name=f"/const/{name}", value=t))
        return name

    # Trainable initializers (zeroed in template; will be injected from checkpoint)
    add_f32("t2s_model.model.ar_text_position.alpha", (1,))
    add_f32("t2s_model.model.ar_audio_position.alpha", (1,))
    add_f32("t2s_model.model.ar_text_embedding.word_embeddings.weight", (732, 512))
    add_f32("t2s_model.model.ar_audio_embedding.word_embeddings.weight", (1025, 512))
    add_f32("t2s_model.model.bert_proj.bias", (512,))
    add_f32("onnx::MatMul_bert", (1024, 512))
    add_f32("onnx::MatMul_pred", (512, 1025))

    for n in range(24):
        base = f"t2s_model.model.h.layers.{n}"
        add_f32(f"onnx::MatMul_l{n}_in", (512, 1536))
        add_f32(f"onnx::MatMul_l{n}_out", (512, 512))
        add_f32(f"onnx::MatMul_l{n}_lin1", (512, 2048))
        add_f32(f"onnx::MatMul_l{n}_lin2", (2048, 512))
        add_f32(f"{base}.self_attn.in_proj_bias", (1536,))
        add_f32(f"{base}.self_attn.out_proj.bias", (512,))
        add_f32(f"{base}.linear1.bias", (2048,))
        add_f32(f"{base}.linear2.bias", (512,))
        add_f32(f"{base}.norm1.weight", (512,))
        add_f32(f"{base}.norm1.bias", (512,))
        add_f32(f"{base}.norm2.weight", (512,))
        add_f32(f"{base}.norm2.bias", (512,))

    # Non-trainable constants
    pe_const = add_const("pe_table", _sinusoidal_pe_np(64, 512)[None, :, :])
    c_zero = add_const("c_zero", np.array([0], dtype=np.int64))
    c_one = add_const("c_one", np.array([1], dtype=np.int64))
    c_zero_s = add_const("c_zero_s", np.array(0, dtype=np.int64))
    c_one_s = add_const("c_one_s", np.array(1, dtype=np.int64))
    c_axis1 = add_const("c_axis1", np.array([1], dtype=np.int64))
    c_scale = add_const("c_scale", np.array(1.0 / math.sqrt(32.0), dtype=np.float32))
    c_neg_inf = add_const("c_neg_inf", np.array(-1e9, dtype=np.float32))
    c_zero_f = add_const("c_zero_f", np.array(0.0, dtype=np.float32))
    c_qkv_split = add_const("c_qkv_split", np.array([512, 512, 512], dtype=np.int64))
    c_qkv_shape = add_const("c_qkv_shape", np.array([1, -1, 16, 32], dtype=np.int64))
    c_flat_shape = add_const("c_flat_shape", np.array([1, -1, 512], dtype=np.int64))
    c_last_idx = add_const("c_last_idx", np.array(-1, dtype=np.int64))
    c_topk = add_const("c_topk", np.array([50], dtype=np.int64))

    # T = shape(phoneme_ids)[1], P = shape(prompts)[1]
    nodes.append(helper.make_node("Shape", ["phoneme_ids"], ["ph_shape"]))
    nodes.append(helper.make_node("Gather", ["ph_shape", c_one], ["x_len"], axis=0))
    nodes.append(helper.make_node("Squeeze", ["x_len", c_zero], ["t_scalar"]))
    nodes.append(helper.make_node("Shape", ["prompts"], ["pr_shape"]))
    nodes.append(helper.make_node("Gather", ["pr_shape", c_one], ["y_len"], axis=0))
    nodes.append(helper.make_node("Squeeze", ["y_len", c_zero], ["p_scalar"]))
    nodes.append(helper.make_node("Add", ["t_scalar", "p_scalar"], ["l_scalar"]))

    # Text embeddings + bert_proj + text_alpha * pe[:T]
    nodes.append(helper.make_node("Gather", ["t2s_model.model.ar_text_embedding.word_embeddings.weight", "phoneme_ids"], ["text_emb"], axis=0))
    nodes.append(helper.make_node("Transpose", ["bert_feature"], ["bert_t"], perm=[0, 2, 1]))
    nodes.append(helper.make_node("MatMul", ["bert_t", "onnx::MatMul_bert"], ["bert_mm"], name="/bert_proj/MatMul"))
    nodes.append(helper.make_node("Add", ["bert_mm", "t2s_model.model.bert_proj.bias"], ["bert_proj"]))
    nodes.append(helper.make_node("Add", ["text_emb", "bert_proj"], ["text_with_bert"]))
    nodes.append(helper.make_node("Slice", [pe_const, c_zero, "x_len", c_axis1], ["pe_t"]))
    nodes.append(helper.make_node("Mul", ["pe_t", "t2s_model.model.ar_text_position.alpha"], ["pe_t_scaled"]))
    nodes.append(helper.make_node("Add", ["text_with_bert", "pe_t_scaled"], ["text_h"]))

    # Audio embeddings + audio_alpha * pe[:P]
    nodes.append(helper.make_node("Gather", ["t2s_model.model.ar_audio_embedding.word_embeddings.weight", "prompts"], ["audio_emb"], axis=0))
    nodes.append(helper.make_node("Slice", [pe_const, c_zero, "y_len", c_axis1], ["pe_p"]))
    nodes.append(helper.make_node("Mul", ["pe_p", "t2s_model.model.ar_audio_position.alpha"], ["pe_p_scaled"]))
    nodes.append(helper.make_node("Add", ["audio_emb", "pe_p_scaled"], ["audio_h"]))
    nodes.append(helper.make_node("Concat", ["text_h", "audio_h"], ["h_0"], axis=1))

    # Attention mask [L, L]: allow (q < T and k < T) or (q >= T and k <= q)
    nodes.append(helper.make_node("Range", [c_zero_s, "l_scalar", c_one_s], ["idx_range"]))
    nodes.append(helper.make_node("Unsqueeze", ["idx_range", c_one], ["q_col"]))   # [L, 1]
    nodes.append(helper.make_node("Unsqueeze", ["idx_range", c_zero], ["k_row"]))  # [1, L]
    nodes.append(helper.make_node("Less", ["q_col", "t_scalar"], ["q_is_text"]))
    nodes.append(helper.make_node("Less", ["k_row", "t_scalar"], ["k_is_text"]))
    nodes.append(helper.make_node("And", ["q_is_text", "k_is_text"], ["text_allow"]))
    nodes.append(helper.make_node("Not", ["q_is_text"], ["q_is_audio"]))
    nodes.append(helper.make_node("Less", ["q_col", "k_row"], ["k_gt_q"]))
    nodes.append(helper.make_node("Not", ["k_gt_q"], ["k_le_q"]))
    nodes.append(helper.make_node("And", ["q_is_audio", "k_le_q"], ["audio_allow"]))
    nodes.append(helper.make_node("Or", ["text_allow", "audio_allow"], ["allow_mask"]))
    nodes.append(helper.make_node("Where", ["allow_mask", c_zero_f, c_neg_inf], ["attn_mask"]))

    k_layer_outs = []
    v_layer_outs = []
    cur_h = "h_0"
    for n in range(24):
        base = f"t2s_model.model.h.layers.{n}"
        mm_base = 6 * n
        in_proj_node = "/MatMul" if n == 0 else f"/MatMul_{mm_base}"

        nodes.append(helper.make_node("MatMul", [cur_h, f"onnx::MatMul_l{n}_in"], [f"l{n}_qkv_mm"], name=in_proj_node))
        nodes.append(helper.make_node("Add", [f"l{n}_qkv_mm", f"{base}.self_attn.in_proj_bias"], [f"l{n}_qkv"]))
        nodes.append(helper.make_node("Split", [f"l{n}_qkv", c_qkv_split], [f"l{n}_q", f"l{n}_k", f"l{n}_v"], axis=-1))

        nodes.append(helper.make_node("Unsqueeze", [f"l{n}_k", c_zero], [f"l{n}_k_u"]))
        nodes.append(helper.make_node("Unsqueeze", [f"l{n}_v", c_zero], [f"l{n}_v_u"]))
        k_layer_outs.append(f"l{n}_k_u")
        v_layer_outs.append(f"l{n}_v_u")

        nodes.append(helper.make_node("Reshape", [f"l{n}_q", c_qkv_shape], [f"l{n}_q4"]))
        nodes.append(helper.make_node("Reshape", [f"l{n}_k", c_qkv_shape], [f"l{n}_k4"]))
        nodes.append(helper.make_node("Reshape", [f"l{n}_v", c_qkv_shape], [f"l{n}_v4"]))
        nodes.append(helper.make_node("Transpose", [f"l{n}_q4"], [f"l{n}_qh"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Transpose", [f"l{n}_k4"], [f"l{n}_kh"], perm=[0, 2, 3, 1]))
        nodes.append(helper.make_node("Transpose", [f"l{n}_v4"], [f"l{n}_vh"], perm=[0, 2, 1, 3]))

        nodes.append(helper.make_node("MatMul", [f"l{n}_qh", f"l{n}_kh"], [f"l{n}_scores_raw"]))
        nodes.append(helper.make_node("Mul", [f"l{n}_scores_raw", c_scale], [f"l{n}_scores_sc"]))
        nodes.append(helper.make_node("Add", [f"l{n}_scores_sc", "attn_mask"], [f"l{n}_scores"]))
        nodes.append(helper.make_node("Softmax", [f"l{n}_scores"], [f"l{n}_probs"], axis=-1))
        nodes.append(helper.make_node("MatMul", [f"l{n}_probs", f"l{n}_vh"], [f"l{n}_ctx"]))
        nodes.append(helper.make_node("Transpose", [f"l{n}_ctx"], [f"l{n}_ctx_t"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Reshape", [f"l{n}_ctx_t", c_flat_shape], [f"l{n}_attn"]))

        nodes.append(helper.make_node("MatMul", [f"l{n}_attn", f"onnx::MatMul_l{n}_out"], [f"l{n}_oproj_mm"], name=f"/MatMul_{mm_base + 3}"))
        nodes.append(helper.make_node("Add", [f"l{n}_oproj_mm", f"{base}.self_attn.out_proj.bias"], [f"l{n}_oproj"]))
        nodes.append(helper.make_node("Add", [cur_h, f"l{n}_oproj"], [f"l{n}_res1"]))
        nodes.append(helper.make_node("LayerNormalization", [f"l{n}_res1", f"{base}.norm1.weight", f"{base}.norm1.bias"], [f"l{n}_h1"], axis=-1, epsilon=1e-5))

        nodes.append(helper.make_node("MatMul", [f"l{n}_h1", f"onnx::MatMul_l{n}_lin1"], [f"l{n}_ff1_mm"], name=f"/MatMul_{mm_base + 4}"))
        nodes.append(helper.make_node("Add", [f"l{n}_ff1_mm", f"{base}.linear1.bias"], [f"l{n}_ff1"]))
        nodes.append(helper.make_node("Relu", [f"l{n}_ff1"], [f"l{n}_ff1_r"]))
        nodes.append(helper.make_node("MatMul", [f"l{n}_ff1_r", f"onnx::MatMul_l{n}_lin2"], [f"l{n}_ff2_mm"], name=f"/MatMul_{mm_base + 5}"))
        nodes.append(helper.make_node("Add", [f"l{n}_ff2_mm", f"{base}.linear2.bias"], [f"l{n}_ff2"]))
        nodes.append(helper.make_node("Add", [f"l{n}_h1", f"l{n}_ff2"], [f"l{n}_res2"]))
        next_h = f"h_{n + 1}"
        nodes.append(helper.make_node("LayerNormalization", [f"l{n}_res2", f"{base}.norm2.weight", f"{base}.norm2.bias"], [next_h], axis=-1, epsilon=1e-5))
        cur_h = next_h

    nodes.append(helper.make_node("Concat", k_layer_outs, ["k_cache"], axis=0))
    nodes.append(helper.make_node("Concat", v_layer_outs, ["v_cache"], axis=0))
    nodes.append(helper.make_node("Gather", [cur_h, c_last_idx], ["last_h"], axis=1))
    nodes.append(helper.make_node("MatMul", ["last_h", "onnx::MatMul_pred"], ["logits"], name="/ar_predict_layer/MatMul"))
    nodes.append(helper.make_node("TopK", ["logits", c_topk], ["topk_values", "topk_indices"], axis=-1))

    graph = helper.make_graph(
        nodes,
        "runnable_gpt_encoder",
        [
            helper.make_tensor_value_info("phoneme_ids", TensorProto.INT64, [1, "T"]),
            helper.make_tensor_value_info("prompts", TensorProto.INT64, [1, "P"]),
            helper.make_tensor_value_info("bert_feature", TensorProto.FLOAT, [1, 1024, "T"]),
        ],
        [
            helper.make_tensor_value_info("topk_values", TensorProto.FLOAT, [1, 50]),
            helper.make_tensor_value_info("topk_indices", TensorProto.INT64, [1, 50]),
            helper.make_tensor_value_info("k_cache", TensorProto.FLOAT, [24, 1, "L", 512]),
            helper.make_tensor_value_info("v_cache", TensorProto.FLOAT, [24, 1, "L", 512]),
            helper.make_tensor_value_info("x_len", TensorProto.INT64, [1]),
            helper.make_tensor_value_info("y_len", TensorProto.INT64, [1]),
        ],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, str(path))


def _build_runnable_gpt_step_template(path: Path, *, cache_len: int = 32) -> None:
    """Build a real, ORT-executable 24-layer gpt_step.onnx (slot form) with zeroed initializers."""
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def add_f32(name: str, shape: tuple[int, ...]) -> None:
        inits.append(numpy_helper.from_array(np.zeros(shape, dtype=np.float32), name=name))

    def add_const(name: str, arr: np.ndarray) -> str:
        t = numpy_helper.from_array(arr)
        nodes.append(helper.make_node("Constant", [], [name], name=f"/const/{name}", value=t))
        return name

    add_f32("t2s_model.model.ar_audio_position.alpha", (1,))
    add_f32("t2s_model.model.ar_audio_embedding.word_embeddings.weight", (1025, 512))
    add_f32("onnx::MatMul_pred", (512, 1025))

    for n in range(24):
        base = f"t2s_model.model.h.layers.{n}"
        add_f32(f"onnx::MatMul_l{n}_in", (512, 1536))
        add_f32(f"onnx::MatMul_l{n}_out", (512, 512))
        add_f32(f"onnx::MatMul_l{n}_lin1", (512, 2048))
        add_f32(f"onnx::MatMul_l{n}_lin2", (2048, 512))
        add_f32(f"{base}.self_attn.in_proj_bias", (1536,))
        add_f32(f"{base}.self_attn.out_proj.bias", (512,))
        add_f32(f"{base}.linear1.bias", (2048,))
        add_f32(f"{base}.linear2.bias", (512,))
        add_f32(f"{base}.norm1.weight", (512,))
        add_f32(f"{base}.norm1.bias", (512,))
        add_f32(f"{base}.norm2.weight", (512,))
        add_f32(f"{base}.norm2.bias", (512,))

    pe_const = add_const("pe_table", _sinusoidal_pe_np(64, 512))
    c_zero = add_const("c_zero", np.array([0], dtype=np.int64))
    c_one = add_const("c_one", np.array([1], dtype=np.int64))
    c_axis1 = add_const("c_axis1", np.array([1], dtype=np.int64))
    c_scale = add_const("c_scale", np.array(1.0 / math.sqrt(32.0), dtype=np.float32))
    c_qkv_split = add_const("c_qkv_split", np.array([512, 512, 512], dtype=np.int64))
    c_q_shape = add_const("c_q_shape", np.array([1, 1, 16, 32], dtype=np.int64))
    c_kv_shape = add_const("c_kv_shape", np.array([1, -1, 16, 32], dtype=np.int64))
    c_flat_shape = add_const("c_flat_shape", np.array([1, 1, 512], dtype=np.int64))
    c_zero_s = add_const("c_zero_s", np.array(0, dtype=np.int64))
    c_topk = add_const("c_topk", np.array([50], dtype=np.int64))

    # pos = y_len + idx, write_pos = x_len + y_len + idx
    nodes.append(helper.make_node("Add", ["y_len", "idx"], ["pos_vec"]))
    nodes.append(helper.make_node("Add", ["x_len", "pos_vec"], ["write_idx"]))
    nodes.append(helper.make_node("Gather", ["t2s_model.model.ar_audio_embedding.word_embeddings.weight", "samples"], ["aud_emb"], axis=0))
    nodes.append(helper.make_node("Gather", [pe_const, "pos_vec"], ["pe_pos_2d"], axis=0))
    nodes.append(helper.make_node("Unsqueeze", ["pe_pos_2d", c_zero], ["pe_pos"]))
    nodes.append(helper.make_node("Mul", ["pe_pos", "t2s_model.model.ar_audio_position.alpha"], ["pe_scaled"]))
    nodes.append(helper.make_node("Add", ["aud_emb", "pe_scaled"], ["h_0"]))

    k_new_outs = []
    v_new_outs = []
    cur_h = "h_0"
    for n in range(24):
        base = f"t2s_model.model.h.layers.{n}"
        mm_base = 6 * n
        in_proj_node = "/MatMul" if n == 0 else f"/MatMul_{mm_base}"
        c_layer = add_const(f"c_layer_{n}", np.array(n, dtype=np.int64))

        nodes.append(helper.make_node("MatMul", [cur_h, f"onnx::MatMul_l{n}_in"], [f"l{n}_qkv_mm"], name=in_proj_node))
        nodes.append(helper.make_node("Add", [f"l{n}_qkv_mm", f"{base}.self_attn.in_proj_bias"], [f"l{n}_qkv"]))
        nodes.append(helper.make_node("Split", [f"l{n}_qkv", c_qkv_split], [f"l{n}_q", f"l{n}_kn", f"l{n}_vn"], axis=-1))

        k_new_outs.append(f"l{n}_kn")
        v_new_outs.append(f"l{n}_vn")

        nodes.append(helper.make_node("Gather", ["k_cache", c_layer], [f"l{n}_kc_all"], axis=0))
        nodes.append(helper.make_node("Gather", ["v_cache", c_layer], [f"l{n}_vc_all"], axis=0))
        nodes.append(helper.make_node("Slice", [f"l{n}_kc_all", c_zero, "write_idx", c_axis1], [f"l{n}_kc_prev"]))
        nodes.append(helper.make_node("Slice", [f"l{n}_vc_all", c_zero, "write_idx", c_axis1], [f"l{n}_vc_prev"]))
        nodes.append(helper.make_node("Concat", [f"l{n}_kc_prev", f"l{n}_kn"], [f"l{n}_k_full"], axis=1))
        nodes.append(helper.make_node("Concat", [f"l{n}_vc_prev", f"l{n}_vn"], [f"l{n}_v_full"], axis=1))

        nodes.append(helper.make_node("Reshape", [f"l{n}_q", c_q_shape], [f"l{n}_q4"]))
        nodes.append(helper.make_node("Reshape", [f"l{n}_k_full", c_kv_shape], [f"l{n}_k4"]))
        nodes.append(helper.make_node("Reshape", [f"l{n}_v_full", c_kv_shape], [f"l{n}_v4"]))
        nodes.append(helper.make_node("Transpose", [f"l{n}_q4"], [f"l{n}_qh"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Transpose", [f"l{n}_k4"], [f"l{n}_kh"], perm=[0, 2, 3, 1]))
        nodes.append(helper.make_node("Transpose", [f"l{n}_v4"], [f"l{n}_vh"], perm=[0, 2, 1, 3]))

        nodes.append(helper.make_node("MatMul", [f"l{n}_qh", f"l{n}_kh"], [f"l{n}_scores_raw"]))
        nodes.append(helper.make_node("Mul", [f"l{n}_scores_raw", c_scale], [f"l{n}_scores"]))
        nodes.append(helper.make_node("Softmax", [f"l{n}_scores"], [f"l{n}_probs"], axis=-1))
        nodes.append(helper.make_node("MatMul", [f"l{n}_probs", f"l{n}_vh"], [f"l{n}_ctx"]))
        nodes.append(helper.make_node("Transpose", [f"l{n}_ctx"], [f"l{n}_ctx_t"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Reshape", [f"l{n}_ctx_t", c_flat_shape], [f"l{n}_attn"]))

        nodes.append(helper.make_node("MatMul", [f"l{n}_attn", f"onnx::MatMul_l{n}_out"], [f"l{n}_oproj_mm"], name=f"/MatMul_{mm_base + 3}"))
        nodes.append(helper.make_node("Add", [f"l{n}_oproj_mm", f"{base}.self_attn.out_proj.bias"], [f"l{n}_oproj"]))
        nodes.append(helper.make_node("Add", [cur_h, f"l{n}_oproj"], [f"l{n}_res1"]))
        nodes.append(helper.make_node("LayerNormalization", [f"l{n}_res1", f"{base}.norm1.weight", f"{base}.norm1.bias"], [f"l{n}_h1"], axis=-1, epsilon=1e-5))

        nodes.append(helper.make_node("MatMul", [f"l{n}_h1", f"onnx::MatMul_l{n}_lin1"], [f"l{n}_ff1_mm"], name=f"/MatMul_{mm_base + 4}"))
        nodes.append(helper.make_node("Add", [f"l{n}_ff1_mm", f"{base}.linear1.bias"], [f"l{n}_ff1"]))
        nodes.append(helper.make_node("Relu", [f"l{n}_ff1"], [f"l{n}_ff1_r"]))
        nodes.append(helper.make_node("MatMul", [f"l{n}_ff1_r", f"onnx::MatMul_l{n}_lin2"], [f"l{n}_ff2_mm"], name=f"/MatMul_{mm_base + 5}"))
        nodes.append(helper.make_node("Add", [f"l{n}_ff2_mm", f"{base}.linear2.bias"], [f"l{n}_ff2"]))
        nodes.append(helper.make_node("Add", [f"l{n}_h1", f"l{n}_ff2"], [f"l{n}_res2"]))
        next_h = f"h_{n + 1}"
        nodes.append(helper.make_node("LayerNormalization", [f"l{n}_res2", f"{base}.norm2.weight", f"{base}.norm2.bias"], [next_h], axis=-1, epsilon=1e-5))
        cur_h = next_h

    nodes.append(helper.make_node("Concat", k_new_outs, ["k_new"], axis=0))
    nodes.append(helper.make_node("Concat", v_new_outs, ["v_new"], axis=0))
    nodes.append(helper.make_node("Gather", [cur_h, c_zero_s], ["h_final"], axis=1))
    nodes.append(helper.make_node("MatMul", ["h_final", "onnx::MatMul_pred"], ["logits"], name="/ar_predict_layer/MatMul"))
    nodes.append(helper.make_node("TopK", ["logits", c_topk], ["topk_values", "topk_indices"], axis=-1))

    graph = helper.make_graph(
        nodes,
        "runnable_gpt_step",
        [
            helper.make_tensor_value_info("samples", TensorProto.INT64, [1, 1]),
            helper.make_tensor_value_info("k_cache", TensorProto.FLOAT, [24, 1, cache_len, 512]),
            helper.make_tensor_value_info("v_cache", TensorProto.FLOAT, [24, 1, cache_len, 512]),
            helper.make_tensor_value_info("x_len", TensorProto.INT64, [1]),
            helper.make_tensor_value_info("y_len", TensorProto.INT64, [1]),
            helper.make_tensor_value_info("idx", TensorProto.INT64, [1]),
        ],
        [
            helper.make_tensor_value_info("topk_values", TensorProto.FLOAT, [1, 50]),
            helper.make_tensor_value_info("topk_indices", TensorProto.INT64, [1, 50]),
            helper.make_tensor_value_info("k_new", TensorProto.FLOAT, [24, 1, 512]),
            helper.make_tensor_value_info("v_new", TensorProto.FLOAT, [24, 1, 512]),
            helper.make_tensor_value_info("write_idx", TensorProto.INT64, [1]),
        ],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, str(path))


def _build_runnable_int8_gpt_step_template(path: Path, *, cache_len: int = 32) -> None:
    """Build a real, ORT-executable 24-layer INT8 MatMulInteger + DynamicQuantizeLinear gpt_step.onnx."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    fp32_tmp = path.with_name(path.stem + "_fp32_src.onnx")
    _build_runnable_gpt_step_template(fp32_tmp, cache_len=cache_len)
    try:
        quantize_dynamic(
            model_input=str(fp32_tmp),
            model_output=str(path),
            op_types_to_quantize=["MatMul"],
            per_channel=True,
            reduce_range=False,
            weight_type=QuantType.QInt8,
        )
    finally:
        if fp32_tmp.exists():
            fp32_tmp.unlink()


def _build_template_dir(
    tmpl_dir: Path,
    *,
    dtype: str = "fp32",
    quantized_step: bool = False,
    cast_wrapped_fp16: bool = False,
    extra_enc_inits: list | None = None,
    extra_step_inits: list | None = None,
    runnable: bool = False,
) -> tuple[Path, Path]:
    tmpl_dir.mkdir(parents=True, exist_ok=True)
    (tmpl_dir / "config.json").write_text(
        json.dumps({"symbol_to_id": _make_symbol_table(732)}),
        encoding="utf-8",
    )
    for name in ("bert.onnx", "ssl.onnx", "sv_emb.npy"):
        (tmpl_dir / name).write_bytes(f"template-{name}".encode("utf-8"))

    enc_path = tmpl_dir / "gpt_encoder.onnx"
    step_path = tmpl_dir / "gpt_step.onnx"
    if runnable:
        _build_runnable_gpt_encoder_template(enc_path)
        if quantized_step:
            _build_runnable_int8_gpt_step_template(step_path)
        else:
            _build_runnable_gpt_step_template(step_path)
    else:
        _build_gpt_encoder_template(
            enc_path,
            dtype=dtype,
            cast_wrapped_fp16=cast_wrapped_fp16,
            extra_inits=extra_enc_inits,
        )
        _build_gpt_step_template(
            step_path,
            dtype=dtype,
            quantized=quantized_step,
            extra_inits=extra_step_inits,
        )
    return enc_path, step_path


@unittest.skipUnless(HAS_ONNX and HAS_TORCH_ORT, "requires numpy, onnx, torch, and onnxruntime")
class V5CustomGptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._class_tmp = tempfile.TemporaryDirectory()
        cls.class_root = Path(cls._class_tmp.name)
        cls.base_sd = _build_gpt_state_dict(seed=21)
        cls.base_symbols = _make_symbol_table(732)
        cls.base_gpt_file = cls.class_root / "base_gpt.ckpt"
        torch.save({"weight": cls.base_sd, "symbol_to_id": cls.base_symbols}, str(cls.base_gpt_file))
        cls.base_fp32_tmpl_dir = cls.class_root / "base_templates_fp32"
        cls.base_enc_tmpl, cls.base_step_tmpl = _build_template_dir(cls.base_fp32_tmpl_dir, dtype="fp32")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._class_tmp.cleanup()

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _save_gpt_ckpt(self, path: Path, weights: dict, symbol_to_id: dict[str, int] | None = None) -> Path:
        payload: dict[str, object] = {"weight": weights}
        if symbol_to_id is not None:
            payload["symbol_to_id"] = symbol_to_id
        torch.save(payload, str(path))
        return path

    def test_min_gpt_match_ratio_removed(self) -> None:
        self.assertFalse(hasattr(v5_export, "MIN_GPT_MATCH_RATIO"))
        self.assertFalse(hasattr(v5_export, "_inject_gpt_onnx"))
        self.assertFalse(hasattr(v5_export, "_build_gpt_matmul_weight_map"))

    def test_prepare_custom_gpt_injects_100_percent_fp32_weights(self) -> None:
        prepared = v5_export.prepare_custom_gpt(
            gpt_path=str(self.base_gpt_file),
            templates_dir=str(self.base_fp32_tmpl_dir),
            sovits_ckpt={"symbol_to_id": self.base_symbols},
        )

        self.assertEqual(prepared["encoder_stats"]["matched"], 295)
        self.assertEqual(prepared["encoder_stats"]["total"], 295)
        self.assertEqual(prepared["encoder_stats"]["anonymous_matched"], 98)
        self.assertEqual(prepared["encoder_stats"]["unmatched"], 0)

        self.assertEqual(prepared["step_stats"]["matched"], 291)
        self.assertEqual(prepared["step_stats"]["total"], 291)
        self.assertEqual(prepared["step_stats"]["anonymous_matched"], 97)
        self.assertEqual(prepared["step_stats"]["unmatched"], 0)

        # Verify transposed MatMul weight and preserved FP32 dtype
        enc_inits = {i.name: i for i in prepared["encoder_model"].graph.initializer}
        bert_init = enc_inits["onnx::MatMul_1000"]
        self.assertEqual(bert_init.data_type, TensorProto.FLOAT)
        np.testing.assert_allclose(
            numpy_helper.to_array(bert_init),
            self.base_sd["model.bert_proj.weight"].numpy().T,
            rtol=0,
            atol=0,
        )
        alpha_init = enc_inits["t2s_model.model.ar_text_position.alpha"]
        self.assertEqual(alpha_init.data_type, TensorProto.FLOAT)
        np.testing.assert_allclose(
            numpy_helper.to_array(alpha_init),
            self.base_sd["model.ar_text_position.alpha"].numpy(),
            rtol=0,
            atol=0,
        )

        # Original template files on disk were not modified
        orig_enc = onnx.load(str(self.base_enc_tmpl), load_external_data=False)
        orig_bert = {i.name: numpy_helper.to_array(i) for i in orig_enc.graph.initializer}["onnx::MatMul_1000"]
        self.assertEqual(float(np.abs(orig_bert).max()), 0.0)
        self.assertTrue(self.base_step_tmpl.is_file())

    def test_prepare_custom_gpt_injects_100_percent_fp16_weights_and_preserves_dtype(self) -> None:
        for cast_wrapped in (False, True):
            with self.subTest(cast_wrapped_fp16=cast_wrapped):
                tmpl_dir = self.root / f"templates_fp16_{cast_wrapped}"
                _build_template_dir(tmpl_dir, dtype="fp16", cast_wrapped_fp16=cast_wrapped)

                prepared = v5_export.prepare_custom_gpt(
                    gpt_path=str(self.base_gpt_file),
                    templates_dir=str(tmpl_dir),
                )

                self.assertEqual(prepared["encoder_stats"]["matched"], 295)
                self.assertEqual(prepared["encoder_stats"]["total"], 295)
                self.assertEqual(prepared["encoder_stats"]["anonymous_matched"], 98)
                self.assertEqual(prepared["step_stats"]["matched"], 291)
                self.assertEqual(prepared["step_stats"]["total"], 291)
                self.assertEqual(prepared["step_stats"]["anonymous_matched"], 97)

                for init in prepared["encoder_model"].graph.initializer:
                    self.assertEqual(init.data_type, TensorProto.FLOAT16, f"encoder {init.name} dtype changed")
                for init in prepared["step_model"].graph.initializer:
                    self.assertEqual(init.data_type, TensorProto.FLOAT16, f"step {init.name} dtype changed")

                enc_inits = {i.name: i for i in prepared["encoder_model"].graph.initializer}
                bert_key = "onnx::MatMul_1000__fp16" if cast_wrapped else "onnx::MatMul_1000"
                np.testing.assert_allclose(
                    numpy_helper.to_array(enc_inits[bert_key]),
                    self.base_sd["model.bert_proj.weight"].numpy().T.astype(np.float16),
                    rtol=0,
                    atol=0,
                )

    def test_prepare_custom_gpt_rejects_single_unmatched_trainable_initializer(self) -> None:
        # FLOAT, FLOAT16, DOUBLE, BFLOAT16, and onnx:: initializers must all trigger zero-tolerance rejection.
        bf16_init = onnx.TensorProto()
        bf16_init.name = "t2s_model.model.extra_bf16"
        bf16_init.data_type = TensorProto.BFLOAT16
        bf16_init.dims.extend([2])
        bf16_init.raw_data = bytes(4)

        cases = [
            ("float32", numpy_helper.from_array(np.zeros((4,), dtype=np.float32), name="t2s_model.model.extra_f32")),
            ("float16", numpy_helper.from_array(np.zeros((4,), dtype=np.float16), name="t2s_model.model.extra_f16")),
            ("double", numpy_helper.from_array(np.zeros((4,), dtype=np.float64), name="t2s_model.model.extra_f64")),
            ("bfloat16", bf16_init),
            ("onnx_anon", numpy_helper.from_array(np.zeros((4,), dtype=np.int64), name="onnx::Unmatched_999")),
        ]
        for label, extra in cases:
            with self.subTest(kind=label):
                tmpl_dir = self.root / f"templates_unmatched_{label}"
                _build_template_dir(tmpl_dir, extra_enc_inits=[extra])
                with self.assertRaisesRegex(ValueError, "unmatched trainable"):
                    v5_export.prepare_custom_gpt(str(self.base_gpt_file), str(tmpl_dir))

    def test_prepare_custom_gpt_rejects_unsupported_quantized_ops_and_quantized_encoder(self) -> None:
        # 1. QLinearMatMul in gpt_step.onnx must be rejected
        tmpl_qlinear = self.root / "templates_qlinear"
        _build_template_dir(tmpl_qlinear)
        qlinear_graph = helper.make_graph(
            [helper.make_node("QLinearMatMul", ["x", "xs", "xz", "onnx::MatMul_pred_quantized"], ["y"], name="/ar_predict_layer/QLinearMatMul")],
            "qlinear_step",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 512])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1025])],
            initializer=[
                numpy_helper.from_array(np.zeros((1,), dtype=np.float32), name="t2s_model.model.ar_audio_position.alpha"),
                numpy_helper.from_array(np.zeros((512, 1025), dtype=np.int8), name="onnx::MatMul_pred_quantized"),
            ],
        )
        onnx.save(helper.make_model(qlinear_graph, opset_imports=[helper.make_opsetid("", 17)]), str(tmpl_qlinear / "gpt_step.onnx"))
        with self.assertRaisesRegex(ValueError, "QLinearMatMul"):
            v5_export.prepare_custom_gpt(str(self.base_gpt_file), str(tmpl_qlinear))

        # 2. DynamicQuantizeLinear without MatMulInteger in gpt_step.onnx must be rejected
        tmpl_dql = self.root / "templates_dql_only"
        _build_template_dir(tmpl_dql)
        dql_graph = helper.make_graph(
            [helper.make_node("DynamicQuantizeLinear", ["x"], ["xq", "xs", "xz"], name="/DynamicQuantizeLinear_0")],
            "dql_step",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 512])],
            [helper.make_tensor_value_info("xq", TensorProto.UINT8, [1, 512])],
            initializer=[
                numpy_helper.from_array(np.zeros((1,), dtype=np.float32), name="t2s_model.model.ar_audio_position.alpha"),
            ],
        )
        onnx.save(helper.make_model(dql_graph, opset_imports=[helper.make_opsetid("", 17)]), str(tmpl_dql / "gpt_step.onnx"))
        with self.assertRaisesRegex(ValueError, "MatMulInteger"):
            v5_export.prepare_custom_gpt(str(self.base_gpt_file), str(tmpl_dql))

        # 3. Quantized gpt_encoder.onnx must still be rejected
        tmpl_qenc = self.root / "templates_qenc"
        _build_template_dir(tmpl_qenc)
        qenc_graph = helper.make_graph(
            [helper.make_node("MatMulInteger", ["x", "onnx::MatMul_pred_quantized"], ["y"], name="/ar_predict_layer/MatMul_quant")],
            "qenc",
            [helper.make_tensor_value_info("x", TensorProto.INT8, [1, 512])],
            [helper.make_tensor_value_info("y", TensorProto.INT32, [1, 1025])],
            initializer=[
                numpy_helper.from_array(np.zeros((1,), dtype=np.float32), name="t2s_model.model.ar_text_position.alpha"),
                numpy_helper.from_array(np.zeros((512, 1025), dtype=np.int8), name="onnx::MatMul_pred_quantized"),
            ],
        )
        onnx.save(helper.make_model(qenc_graph, opset_imports=[helper.make_opsetid("", 17)]), str(tmpl_qenc / "gpt_encoder.onnx"))
        with self.assertRaisesRegex(ValueError, "INT8"):
            v5_export.prepare_custom_gpt(str(self.base_gpt_file), str(tmpl_qenc))

    def test_prepare_custom_gpt_rejects_mismatched_symbol_to_id(self) -> None:
        # 1. Wrong length (512 != 732)
        gpt_bad_len = self._save_gpt_ckpt(self.root / "bad_len.ckpt", self.base_sd, _make_symbol_table(512))
        with self.assertRaisesRegex(ValueError, "732"):
            v5_export.prepare_custom_gpt(str(gpt_bad_len), str(self.base_fp32_tmpl_dir))

        # 2. Same length (732) but different mapping from template config.json
        altered = _make_symbol_table(732)
        altered["sym_0"] = 999
        gpt_bad_map = self._save_gpt_ckpt(self.root / "bad_map.ckpt", self.base_sd, altered)
        with self.assertRaisesRegex(ValueError, "symbol_to_id"):
            v5_export.prepare_custom_gpt(str(gpt_bad_map), str(self.base_fp32_tmpl_dir))

    def test_prepare_custom_gpt_rejects_shape_mismatch_nan_and_fp16_overflow(self) -> None:
        # 1. Shape mismatch on text embedding
        bad_shape = dict(self.base_sd)
        bad_shape["model.ar_text_embedding.word_embeddings.weight"] = torch.zeros((10, 512), dtype=torch.float32)
        gpt_shape = self._save_gpt_ckpt(self.root / "bad_shape.ckpt", bad_shape)
        with self.assertRaisesRegex(ValueError, "Shape mismatch"):
            v5_export.prepare_custom_gpt(str(gpt_shape), str(self.base_fp32_tmpl_dir))

        # 2. Missing required state_dict key (even one missing key fails)
        missing_one = dict(self.base_sd)
        del missing_one["model.h.layers.23.norm2.bias"]
        gpt_missing = self._save_gpt_ckpt(self.root / "missing_one.ckpt", missing_one)
        with self.assertRaisesRegex(ValueError, "unmatched trainable"):
            v5_export.prepare_custom_gpt(str(gpt_missing), str(self.base_fp32_tmpl_dir))

        # 3. NaN weight
        nan_sd = dict(self.base_sd)
        nan_sd["model.ar_text_position.alpha"] = torch.tensor([float("nan")], dtype=torch.float32)
        gpt_nan = self._save_gpt_ckpt(self.root / "nan.ckpt", nan_sd)
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            v5_export.prepare_custom_gpt(str(gpt_nan), str(self.base_fp32_tmpl_dir))

        # 4. FP16 overflow when injecting >65504 into FP16 template
        tmpl_fp16 = self.root / "templates_err_fp16"
        _build_template_dir(tmpl_fp16, dtype="fp16")
        overflow_sd = dict(self.base_sd)
        overflow_sd["model.ar_text_position.alpha"] = torch.tensor([70000.0], dtype=torch.float32)
        gpt_overflow = self._save_gpt_ckpt(self.root / "overflow.ckpt", overflow_sd)
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            v5_export.prepare_custom_gpt(str(gpt_overflow), str(tmpl_fp16))

    def test_verify_custom_gpt_ort_parity_passes_and_catches_divergence(self) -> None:
        tmpl_dir = self.root / "templates_runnable"
        _build_template_dir(tmpl_dir, runnable=True)

        prepared = v5_export.prepare_custom_gpt(str(self.base_gpt_file), str(tmpl_dir))
        out_dir = self.root / "out_runnable"
        out_dir.mkdir(parents=True, exist_ok=True)
        enc_out = out_dir / "gpt_encoder.onnx"
        step_out = out_dir / "gpt_step.onnx"
        onnx.save(prepared["encoder_model"], str(enc_out))
        onnx.save(prepared["step_model"], str(step_out))

        reports: dict[str, float] = {}
        v5_export._verify_custom_gpt_ort_parity(
            enc_out,
            step_out,
            prepared["gpt_sd"],
            reports,
            precision="fp32",
        )

        expected_keys = (
            "gpt_encoder_topk_values",
            "gpt_encoder_k_cache",
            "gpt_encoder_v_cache",
            "gpt_step_topk_values",
            "gpt_step_k_new",
            "gpt_step_v_new",
        )
        for key in expected_keys:
            self.assertIn(key, reports)
            self.assertLess(reports[key], 1e-4, f"{key} rel error too large: {reports[key]}")

        # Divergent checkpoint must fail ORT parity gate
        other_sd = _build_gpt_state_dict(seed=99)
        with self.assertRaises(AssertionError):
            v5_export._verify_custom_gpt_ort_parity(
                enc_out,
                step_out,
                other_sd,
                {},
                precision="fp32",
            )

        # FP32 gpt_step.onnx must NOT relax tolerance even if step_stats falsely claims quantized_matched > 0
        other_gpt = self._save_gpt_ckpt(self.root / "other_fp32.ckpt", other_sd)
        other_prepared = v5_export.prepare_custom_gpt(str(other_gpt), str(tmpl_dir))
        bad_step_out = out_dir / "gpt_step_other_fp32.onnx"
        onnx.save(other_prepared["step_model"], str(bad_step_out))
        with self.assertRaisesRegex(AssertionError, r"gpt_step\.onnx.*5e-03"):
            v5_export._verify_custom_gpt_ort_parity(
                enc_out,
                bad_step_out,
                prepared["gpt_sd"],
                {},
                precision="fp32",
                step_stats={"quantized_matched": 97},
            )

    def test_verify_custom_gpt_ort_parity_int8_step_passes_and_catches_divergence(self) -> None:
        tmpl_dir = self.root / "templates_runnable_int8"
        _build_template_dir(tmpl_dir, runnable=True, quantized_step=True)

        prepared = v5_export.prepare_custom_gpt(str(self.base_gpt_file), str(tmpl_dir))
        self.assertEqual(prepared["step_stats"]["quantized_matched"], 97)
        self.assertEqual(prepared["encoder_stats"]["quantized_matched"], 0)

        out_dir = self.root / "out_runnable_int8"
        out_dir.mkdir(parents=True, exist_ok=True)
        enc_out = out_dir / "gpt_encoder.onnx"
        step_out = out_dir / "gpt_step.onnx"
        onnx.save(prepared["encoder_model"], str(enc_out))
        onnx.save(prepared["step_model"], str(step_out))

        reports: dict[str, float] = {}
        sim_reports: dict[str, float] = {}
        returned_sim = v5_export._verify_custom_gpt_ort_parity(
            enc_out,
            step_out,
            prepared["gpt_sd"],
            reports,
            precision="fp32",
            step_stats=prepared["step_stats"],
            similarity_reports=sim_reports,
        )
        self.assertEqual(returned_sim, sim_reports)

        # Encoder stays strictly within FP32 5e-3 tolerance.
        for key in ("gpt_encoder_topk_values", "gpt_encoder_k_cache", "gpt_encoder_v_cache"):
            self.assertIn(key, reports)
            self.assertLess(reports[key], v5_export.GPT_PARITY_TOL)

        # Quantized step stays within INT8 relative-error ceiling and exceeds FP32 5e-3 on real INT8 drift.
        for key in ("gpt_step_topk_values", "gpt_step_k_new", "gpt_step_v_new"):
            self.assertIn(key, reports)
            self.assertLessEqual(reports[key], v5_export.GPT_INT8_PARITY_TOL)

        # All INT8 similarity metrics are recorded and satisfy thresholds.
        for cos_key in (
            "gpt_step_topk_values_cosine",
            "gpt_step_k_new_cosine",
            "gpt_step_v_new_cosine",
        ):
            self.assertIn(cos_key, sim_reports)
            self.assertGreaterEqual(sim_reports[cos_key], v5_export.GPT_INT8_MIN_COSINE_SIM)
        self.assertIn("gpt_step_topk_indices_overlap", sim_reports)
        self.assertGreaterEqual(
            sim_reports["gpt_step_topk_indices_overlap"],
            v5_export.GPT_INT8_MIN_TOPK_OVERLAP,
        )

        # write_config records quantized_matched and gpt_step_int8_similarity in config.json.
        sovits = self.root / "s2Gv5turbo_int8.pth"
        vocoder = self.root / "vocoder_int8.pth"
        sovits.write_bytes(b"sovits-bytes")
        vocoder.write_bytes(b"vocoder-bytes")
        cfg = v5_export.write_config(
            out_dir,
            {},
            {},
            "v5turbo",
            str(sovits),
            str(vocoder),
            reports,
            precision="fp16-weights",
            gpt_path=str(self.base_gpt_file),
            gpt_injection_stats={
                "gpt_encoder": prepared["encoder_stats"],
                "gpt_step": prepared["step_stats"],
            },
            gpt_step_int8_similarity=sim_reports,
        )
        step_meta = cfg["export_options"]["weights"]["gpt_injected_tensors"]["gpt_step"]
        self.assertEqual(step_meta["quantized_matched"], 97)
        self.assertEqual(cfg["export_options"]["gpt_step_int8_similarity"], sim_reports)

        # Divergent checkpoint injected into gpt_step.onnx (with matching gpt_encoder.onnx)
        # must be rejected by the INT8 gpt_step parity gate.
        other_sd = _build_gpt_state_dict(seed=99)
        other_gpt = self._save_gpt_ckpt(self.root / "other_int8.ckpt", other_sd)
        other_prepared = v5_export.prepare_custom_gpt(str(other_gpt), str(tmpl_dir))
        bad_step_out = out_dir / "gpt_step_divergent_int8.onnx"
        onnx.save(other_prepared["step_model"], str(bad_step_out))
        with self.assertRaises(AssertionError):
            v5_export._verify_custom_gpt_ort_parity(
                enc_out,
                bad_step_out,
                prepared["gpt_sd"],
                {},
                precision="fp32",
                step_stats=other_prepared["step_stats"],
            )

        # Each of the 3 INT8 gates independently raises AssertionError when violated.
        with self.assertRaisesRegex(AssertionError, r"gpt_step\.onnx.*偏差过大"):
            v5_export._check(
                "gpt_step_k",
                np.ones((2, 4), dtype=np.float32),
                np.full((2, 4), 1.0 + v5_export.GPT_INT8_PARITY_TOL + 0.05, dtype=np.float32),
                tol=v5_export.GPT_INT8_PARITY_TOL,
                subgraph="gpt_step.onnx",
            )
        with self.assertRaisesRegex(AssertionError, r"gpt_step\.onnx.*余弦相似度不足"):
            v5_export._check_cosine_similarity(
                "gpt_step_k",
                np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
                min_sim=v5_export.GPT_INT8_MIN_COSINE_SIM,
                subgraph="gpt_step.onnx",
            )
        with self.assertRaisesRegex(AssertionError, r"gpt_step\.onnx.*top-k 索引重合度不足"):
            v5_export._check_topk_index_overlap(
                "gpt_step_idx",
                np.arange(50, dtype=np.int64).reshape(1, 50),
                np.arange(50, 100, dtype=np.int64).reshape(1, 50),
                min_overlap=v5_export.GPT_INT8_MIN_TOPK_OVERLAP,
                subgraph="gpt_step.onnx",
            )

    def test_export_v5_fails_fast_on_corrupt_gpt_without_copying_templates(self) -> None:
        out_dir = self.root / "out_failfast"
        corrupt_gpt = self.root / "corrupt.ckpt"
        corrupt_gpt.write_bytes(b"PK-corrupt-not-a-valid-checkpoint")
        sovits = self.root / "s2Gv5turbo.pth"
        vocoder = self.root / "vocoder.pth"
        sovits.write_bytes(b"sovits")
        vocoder.write_bytes(b"vocoder")

        with mock.patch.object(v5_export, "bootstrap_upstream") as boot_mock:
            with self.assertRaises(Exception):
                v5_export.export_v5(
                    sovits_path=str(sovits),
                    vocoder_path=str(vocoder),
                    out_dir=str(out_dir),
                    model_version="v5turbo",
                    templates_dir=str(self.base_fp32_tmpl_dir),
                    gpt_path=str(corrupt_gpt),
                )
            boot_mock.assert_not_called()

        self.assertFalse((out_dir / "gpt_encoder.onnx").exists())
        self.assertFalse((out_dir / "gpt_step.onnx").exists())

    def test_write_config_records_custom_stats_and_shared_gpt_source(self) -> None:
        out_dir = self.root / "cfg_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        sovits = self.root / "s2Gv5turbo.pth"
        vocoder = self.root / "vocoder.pth"
        gpt = self.root / "my_char.ckpt"
        sovits.write_bytes(b"sovits-bytes")
        vocoder.write_bytes(b"vocoder-bytes")
        gpt.write_bytes(b"custom-gpt-bytes")

        inj_stats = {
            "gpt_encoder": {"matched": 295, "total": 295, "anonymous_matched": 98},
            "gpt_step": {"matched": 291, "total": 291, "anonymous_matched": 97},
        }
        cfg_custom = v5_export.write_config(
            out_dir,
            {},
            {},
            "v5turbo",
            str(sovits),
            str(vocoder),
            {"gpt_encoder_topk_values": 1e-6, "gpt_step_topk_values": 2e-6},
            precision="fp16-weights",
            gpt_path=str(gpt),
            gpt_injection_stats=inj_stats,
        )
        w_custom = cfg_custom["export_options"]["weights"]
        self.assertEqual(w_custom["gpt_source"], "custom")
        self.assertEqual(w_custom["gpt"], "my_char.ckpt")
        self.assertEqual(w_custom["gpt_sha256"], hashlib.sha256(b"custom-gpt-bytes").hexdigest())
        self.assertEqual(w_custom["gpt_injected_tensors"], inj_stats)

        cfg_shared = v5_export.write_config(
            out_dir, {}, {}, "v5turbo", str(sovits), str(vocoder), {}, precision="fp16-weights", gpt_path=None
        )
        w_shared = cfg_shared["export_options"]["weights"]
        self.assertEqual(w_shared["gpt_source"], "shared_template")
        self.assertNotIn("gpt", w_shared)
        self.assertNotIn("gpt_sha256", w_shared)
        self.assertNotIn("gpt_injected_tensors", w_shared)

    def test_copy_shared_models_respects_include_gpt(self) -> None:
        tmpl_dir = self.root / "templates_copy"
        _build_template_dir(tmpl_dir)

        out_shared = self.root / "out_shared"
        out_shared.mkdir()
        v5_export.copy_shared_models(tmpl_dir, out_shared, include_gpt=True)
        for name in ("bert.onnx", "ssl.onnx", "gpt_encoder.onnx", "gpt_step.onnx", "sv_emb.npy"):
            self.assertTrue((out_shared / name).is_file(), f"missing {name}")

        out_custom = self.root / "out_custom"
        out_custom.mkdir()
        v5_export.copy_shared_models(tmpl_dir, out_custom, include_gpt=False)
        for name in ("bert.onnx", "ssl.onnx", "sv_emb.npy"):
            self.assertTrue((out_custom / name).is_file(), f"missing {name}")
        self.assertFalse((out_custom / "gpt_encoder.onnx").exists())
        self.assertFalse((out_custom / "gpt_step.onnx").exists())

    def test_copy_shared_models_overwrites_existing_gpt_when_include_gpt_true(self) -> None:
        tmpl_dir = self.root / "templates_overwrite"
        enc_tmpl, step_tmpl = _build_template_dir(tmpl_dir)
        out_dir = self.root / "out_existing_gpt"
        out_dir.mkdir()

        # Pre-populate with stale custom GPT files and existing non-GPT shared models
        (out_dir / "gpt_encoder.onnx").write_bytes(b"stale-custom-gpt-encoder")
        (out_dir / "gpt_step.onnx").write_bytes(b"stale-custom-gpt-step")
        (out_dir / "bert.onnx").write_bytes(b"existing-bert")
        (out_dir / "ssl.onnx").write_bytes(b"existing-ssl")
        (out_dir / "sv_emb.npy").write_bytes(b"existing-sv")

        # include_gpt=False must leave pre-existing custom GPT files untouched
        v5_export.copy_shared_models(tmpl_dir, out_dir, include_gpt=False)
        self.assertEqual((out_dir / "gpt_encoder.onnx").read_bytes(), b"stale-custom-gpt-encoder")
        self.assertEqual((out_dir / "gpt_step.onnx").read_bytes(), b"stale-custom-gpt-step")
        self.assertEqual((out_dir / "bert.onnx").read_bytes(), b"existing-bert")
        self.assertEqual((out_dir / "ssl.onnx").read_bytes(), b"existing-ssl")
        self.assertEqual((out_dir / "sv_emb.npy").read_bytes(), b"existing-sv")

        # include_gpt=True must overwrite pre-existing GPT files with template copies
        # while keeping existing non-GPT shared files untouched
        v5_export.copy_shared_models(tmpl_dir, out_dir, include_gpt=True)
        self.assertEqual((out_dir / "gpt_encoder.onnx").read_bytes(), enc_tmpl.read_bytes())
        self.assertEqual((out_dir / "gpt_step.onnx").read_bytes(), step_tmpl.read_bytes())
        self.assertEqual((out_dir / "bert.onnx").read_bytes(), b"existing-bert")
        self.assertEqual((out_dir / "ssl.onnx").read_bytes(), b"existing-ssl")
        self.assertEqual((out_dir / "sv_emb.npy").read_bytes(), b"existing-sv")

    def test_v2_converter_cli_passes_gpt_to_export_v5_before_native(self) -> None:
        tmpl_dir = self.root / "templates_cli"
        _build_template_dir(tmpl_dir)
        out_dir = self.root / "out_cli"
        sovits = self.root / "s2Gv5turbo.pth"
        vocoder = self.root / "vocoder.pth"
        gpt = self.root / "custom.ckpt"
        for f in (sovits, vocoder, gpt):
            f.write_bytes(b"stub")

        call_order: list[tuple[str, dict]] = []

        def fake_export_v5(**kwargs):
            call_order.append(("export_v5", kwargs))
            return {"version": "v5turbo", "out_dir": kwargs["out_dir"], "reports": {}}

        def fake_convert_native(**kwargs):
            call_order.append(("convert_native", kwargs))
            return []

        import v2_converter  # noqa: E402
        import native_safetensors  # noqa: E402

        argv = [
            "v2_converter.py",
            "--model_version", "v5turbo",
            "--sovits", str(sovits),
            "--vocoder", str(vocoder),
            "--gpt", str(gpt),
            "--templates", str(tmpl_dir),
            "--out", str(out_dir),
        ]
        with (
            mock.patch.object(v5_export, "export_v5", side_effect=fake_export_v5),
            mock.patch.object(v5_export, "load_checkpoint", return_value={"stub": True}),
            mock.patch.object(native_safetensors, "convert_model", side_effect=fake_convert_native),
            mock.patch.object(sys, "argv", argv),
        ):
            v2_converter.main()

        self.assertEqual([c[0] for c in call_order], ["export_v5", "convert_native"])
        self.assertEqual(call_order[0][1]["gpt_path"], str(gpt))
        self.assertTrue(call_order[0][1]["verify"])
        self.assertEqual(call_order[1][1]["fmt"], "v5")
        self.assertTrue(call_order[1][1]["verify"])
        self.assertFalse(call_order[1][1]["allow_unverified_export"])

    def test_v2_converter_cli_no_verify_forwards_allow_unverified_export(self) -> None:
        tmpl_dir = self.root / "templates_cli_no_verify"
        _build_template_dir(tmpl_dir)
        out_dir = self.root / "out_cli_no_verify"
        sovits = self.root / "s2Gv5turbo.pth"
        vocoder = self.root / "vocoder.pth"
        for f in (sovits, vocoder):
            f.write_bytes(b"stub")

        call_order: list[tuple[str, dict]] = []

        def fake_export_v5(**kwargs):
            call_order.append(("export_v5", kwargs))
            return {"version": "v5turbo", "out_dir": kwargs["out_dir"], "reports": {}}

        def fake_convert_native(**kwargs):
            call_order.append(("convert_native", kwargs))
            return []

        import v2_converter  # noqa: E402
        import native_safetensors  # noqa: E402

        argv = [
            "v2_converter.py",
            "--model_version", "v5turbo",
            "--sovits", str(sovits),
            "--vocoder", str(vocoder),
            "--templates", str(tmpl_dir),
            "--out", str(out_dir),
            "--no_verify",
        ]
        with (
            mock.patch.object(v5_export, "export_v5", side_effect=fake_export_v5),
            mock.patch.object(v5_export, "load_checkpoint", return_value={"stub": True}),
            mock.patch.object(native_safetensors, "convert_model", side_effect=fake_convert_native),
            mock.patch.object(sys, "argv", argv),
        ):
            v2_converter.main()

        self.assertEqual([c[0] for c in call_order], ["export_v5", "convert_native"])
        self.assertFalse(call_order[0][1]["verify"])
        self.assertEqual(call_order[1][1]["fmt"], "v5")
        self.assertTrue(call_order[1][1]["verify"])
        self.assertTrue(call_order[1][1]["allow_unverified_export"])

    @unittest.skipUnless(HAS_TORCH_ORT, "requires torch")
    def test_inject_gpt_onnx_casts_bfloat16_tensors_before_numpy(self) -> None:
        bf16_sd = {
            f"_orig_mod.module.{k}": (
                v.to(dtype=torch.bfloat16) if isinstance(v, torch.Tensor) else torch.from_numpy(v).to(dtype=torch.bfloat16)
            )
            for k, v in self.base_sd.items()
        }
        bf16_gpt_file = self._save_gpt_ckpt(self.root / "bf16_gpt.ckpt", bf16_sd, _make_symbol_table(732))

        prepared = v5_export.prepare_custom_gpt(
            gpt_path=str(bf16_gpt_file),
            templates_dir=str(self.base_fp32_tmpl_dir),
            sovits_ckpt={"symbol_to_id": _make_symbol_table(732)},
        )

        self.assertEqual(prepared["encoder_stats"]["matched"], prepared["encoder_stats"]["total"])
        self.assertEqual(prepared["step_stats"]["matched"], prepared["step_stats"]["total"])
        enc_inits = {i.name: numpy_helper.to_array(i) for i in prepared["encoder_model"].graph.initializer}
        self.assertEqual(enc_inits["t2s_model.model.ar_text_position.alpha"].dtype, np.float32)
        expected_alpha = bf16_sd["_orig_mod.module.model.ar_text_position.alpha"].float().numpy()
        np.testing.assert_allclose(enc_inits["t2s_model.model.ar_text_position.alpha"], expected_alpha, atol=1e-6)


def _build_full_gpt_state_dict(seed: int = 19) -> dict[str, "torch.Tensor"]:
    rng = np.random.default_rng(seed)

    def t(shape: tuple[int, ...]) -> "torch.Tensor":
        return torch.from_numpy((rng.standard_normal(shape).astype(np.float32) * 0.25))

    sd: dict[str, torch.Tensor] = {
        "model.ar_text_position.alpha": t((1,)),
        "model.ar_audio_position.alpha": t((1,)),
        "model.ar_text_embedding.word_embeddings.weight": t((732, 512)),
        "model.ar_audio_embedding.word_embeddings.weight": t((1025, 512)),
        "model.bert_proj.weight": t((512, 1024)),
        "model.bert_proj.bias": t((512,)),
        "model.ar_predict_layer.weight": t((1025, 512)),
    }
    # Force one all-zero output channel to verify scale=1.0 & quantized=0 edge case.
    sd["model.ar_predict_layer.weight"][0, :] = 0.0
    # Force a known exact-range channel [1, :] with max abs 1.27 -> scale == 0.01.
    sd["model.ar_predict_layer.weight"][1, :] = 0.0
    sd["model.ar_predict_layer.weight"][1, 0] = 1.27
    sd["model.ar_predict_layer.weight"][1, 1] = -0.635

    for n in range(24):
        base = f"model.h.layers.{n}"
        sd[f"{base}.self_attn.in_proj_weight"] = t((1536, 512))
        sd[f"{base}.self_attn.in_proj_bias"] = t((1536,))
        sd[f"{base}.self_attn.out_proj.weight"] = t((512, 512))
        sd[f"{base}.self_attn.out_proj.bias"] = t((512,))
        sd[f"{base}.linear1.weight"] = t((2048, 512))
        sd[f"{base}.linear1.bias"] = t((2048,))
        sd[f"{base}.linear2.weight"] = t((512, 2048))
        sd[f"{base}.linear2.bias"] = t((512,))
        sd[f"{base}.norm1.weight"] = t((512,))
        sd[f"{base}.norm1.bias"] = t((512,))
        sd[f"{base}.norm2.weight"] = t((512,))
        sd[f"{base}.norm2.bias"] = t((512,))
    return sd


def _build_full_gpt_encoder_onnx(path: Path) -> None:
    from gpt_encoder_safetensors import get_matmul_mappings

    inits = []
    nodes = []

    def add_f32(name: str, shape: tuple[int, ...]) -> None:
        inits.append(numpy_helper.from_array(np.zeros(shape, dtype=np.float32), name=name))

    pos_tensor = numpy_helper.from_array(np.zeros((1, 4000, 512), dtype=np.float32))
    nodes.append(helper.make_node("Constant", [], ["pos_out"], name="/ar_text_position/Constant_2", value=pos_tensor))

    add_f32("t2s_model.model.ar_text_position.alpha", (1,))
    add_f32("t2s_model.model.ar_audio_position.alpha", (1,))
    add_f32("t2s_model.model.ar_text_embedding.word_embeddings.weight", (732, 512))
    add_f32("t2s_model.model.ar_audio_embedding.word_embeddings.weight", (1025, 512))
    add_f32("t2s_model.model.bert_proj.bias", (512,))

    for idx, (node_name, _out_name, _pt_key, shape) in enumerate(get_matmul_mappings()):
        anon_name = f"onnx::MatMul_{1000 + idx}"
        add_f32(anon_name, shape)
        nodes.append(helper.make_node("MatMul", ["x", anon_name], [f"mm_out_{idx}"], name=node_name))

    for n in range(24):
        base = f"t2s_model.model.h.layers.{n}"
        add_f32(f"{base}.self_attn.in_proj_bias", (1536,))
        add_f32(f"{base}.self_attn.out_proj.bias", (512,))
        add_f32(f"{base}.linear1.bias", (2048,))
        add_f32(f"{base}.linear2.bias", (512,))
        add_f32(f"{base}.norm1.weight", (512,))
        add_f32(f"{base}.norm1.bias", (512,))
        add_f32(f"{base}.norm2.weight", (512,))
        add_f32(f"{base}.norm2.bias", (512,))

    graph = helper.make_graph(
        nodes,
        "synthetic_v5_gpt_encoder",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 512])],
        [helper.make_tensor_value_info("mm_out_0", TensorProto.FLOAT, [1, 512])],
        initializer=inits,
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(path))


def _build_full_gpt_step_onnx(path: Path, *, quantized: bool = True) -> None:
    from gpt_step_safetensors import get_linear_mappings

    inits = []
    nodes = []

    def add_f32(name: str, shape: tuple[int, ...]) -> None:
        inits.append(numpy_helper.from_array(np.zeros(shape, dtype=np.float32), name=name))

    pos_values = np.sin(np.linspace(0.0, 2000.0 * np.pi, 4000 * 512, dtype=np.float32)).reshape(1, 4000, 512)
    pos_tensor = numpy_helper.from_array(pos_values.astype(np.float32), name="pos_value")
    nodes.append(helper.make_node("Constant", [], ["/Constant_52_output_0"], name="/Constant_52", value=pos_tensor))
    nodes.append(helper.make_node("Identity", ["/Constant_52_output_0"], ["pos_used"], name="/PosUse"))

    add_f32("t2s_model.model.ar_audio_position.alpha", (1,))
    add_f32("t2s_model.model.ar_audio_embedding.word_embeddings.weight", (1025, 512))

    for idx, (node_name, out_prefix, _pt_key, in_dim, out_dim) in enumerate(get_linear_mappings(quantized)):
        if quantized:
            base = f"onnx::MatMul_{2000 + idx}"
            q_name = f"{base}_quantized"
            s_name = f"{base}_scale"
            zp_name = f"{base}_zero_point"
            inits.append(numpy_helper.from_array(np.zeros((in_dim, out_dim), dtype=np.int8), name=q_name))
            inits.append(numpy_helper.from_array(np.ones((out_dim,), dtype=np.float32), name=s_name))
            inits.append(numpy_helper.from_array(np.zeros((out_dim,), dtype=np.int8), name=zp_name))
            xq_name = f"x_q_{idx}"
            xs_name = f"x_s_{idx}"
            xzp_name = f"x_zp_{idx}"
            nodes.append(
                helper.make_node(
                    "DynamicQuantizeLinear",
                    ["x"],
                    [xq_name, xs_name, xzp_name],
                    name=f"/DynamicQuantizeLinear_{idx}",
                )
            )
            out_name = f"qmm_out_{idx}"
            nodes.append(
                helper.make_node("MatMulInteger", [xq_name, q_name, xzp_name, zp_name], [out_name], name=node_name)
            )
        else:
            w_name = f"onnx::MatMul_{2000 + idx}"
            add_f32(w_name, (in_dim, out_dim))
            out_name = f"mm_out_{idx}"
            nodes.append(helper.make_node("MatMul", ["x", w_name], [out_name], name=node_name))

        parts = out_prefix.split(".")
        bias_name = None
        if len(parts) == 3 and parts[0] == "layers":
            layer = parts[1]
            suffix = {
                "in_proj": "self_attn.in_proj_bias",
                "out_proj": "self_attn.out_proj.bias",
                "linear1": "linear1.bias",
                "linear2": "linear2.bias",
            }.get(parts[2])
            if suffix is not None:
                bias_name = f"t2s_model.model.h.layers.{layer}.{suffix}"
        if bias_name is not None:
            nodes.append(helper.make_node("Add", [out_name, bias_name], [f"add_out_{idx}"], name=f"/Add_{idx}"))
        else:
            nodes.append(helper.make_node("Identity", [out_name], [f"identity_out_{idx}"], name=f"/Identity_{idx}"))

    for n in range(24):
        base = f"t2s_model.model.h.layers.{n}"
        add_f32(f"{base}.self_attn.in_proj_bias", (1536,))
        add_f32(f"{base}.self_attn.out_proj.bias", (512,))
        add_f32(f"{base}.linear1.bias", (2048,))
        add_f32(f"{base}.linear2.bias", (512,))
        add_f32(f"{base}.norm1.weight", (512,))
        add_f32(f"{base}.norm1.bias", (512,))
        add_f32(f"{base}.norm2.weight", (512,))
        add_f32(f"{base}.norm2.bias", (512,))

    out_name = "qmm_out_0" if quantized else "mm_out_0"
    graph = helper.make_graph(
        nodes,
        "synthetic_v5_gpt_step",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 512])],
        [helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [1, 512])],
        initializer=inits,
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(path))


@unittest.skipUnless(HAS_ML_DEPS, "requires numpy, onnx, torch, and safetensors")
class V5CustomGptInt8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._class_tmp = tempfile.TemporaryDirectory()
        cls.class_root = Path(cls._class_tmp.name)
        cls.gpt_sd = _build_full_gpt_state_dict(seed=19)
        cls.gpt_ckpt = cls.class_root / "custom_v5_gpt.ckpt"
        torch.save({"weight": cls.gpt_sd, "symbol_to_id": _make_symbol_table(732)}, str(cls.gpt_ckpt))

        cls.tmpl_int8 = cls.class_root / "tmpl_int8"
        cls.tmpl_int8.mkdir(parents=True, exist_ok=True)
        (cls.tmpl_int8 / "config.json").write_text(
            json.dumps({"symbol_to_id": _make_symbol_table(732)}),
            encoding="utf-8",
        )
        _build_full_gpt_encoder_onnx(cls.tmpl_int8 / "gpt_encoder.onnx")
        _build_full_gpt_step_onnx(cls.tmpl_int8 / "gpt_step.onnx", quantized=True)

        cls.tmpl_fp32 = cls.class_root / "tmpl_fp32"
        cls.tmpl_fp32.mkdir(parents=True, exist_ok=True)
        (cls.tmpl_fp32 / "config.json").write_text(
            json.dumps({"symbol_to_id": _make_symbol_table(732)}),
            encoding="utf-8",
        )
        (cls.tmpl_fp32 / "gpt_encoder.onnx").write_bytes((cls.tmpl_int8 / "gpt_encoder.onnx").read_bytes())
        _build_full_gpt_step_onnx(cls.tmpl_fp32 / "gpt_step.onnx", quantized=False)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._class_tmp.cleanup()

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _clone_int8_templates(self, name: str) -> Path:
        tmpl_dir = self.root / name
        tmpl_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("config.json", "gpt_encoder.onnx", "gpt_step.onnx"):
            (tmpl_dir / fname).write_bytes((self.tmpl_int8 / fname).read_bytes())
        return tmpl_dir

    def test_prepare_custom_gpt_requantizes_int8_gpt_step_and_extracts_native_safetensors(self) -> None:
        import native_safetensors
        from gpt_step_safetensors import get_linear_mappings, symmetric_per_channel_quantize_int8

        tmpl_dir = self.tmpl_int8
        orig_step_sha = hashlib.sha256((tmpl_dir / "gpt_step.onnx").read_bytes()).hexdigest()

        prepared = v5_export.prepare_custom_gpt(
            gpt_path=str(self.gpt_ckpt),
            templates_dir=str(tmpl_dir),
            sovits_ckpt={"symbol_to_id": _make_symbol_table(732)},
        )

        # Shared template file must never be mutated in place
        self.assertEqual(hashlib.sha256((tmpl_dir / "gpt_step.onnx").read_bytes()).hexdigest(), orig_step_sha)

        step_stats = prepared["step_stats"]
        self.assertEqual(step_stats["quantized_matched"], 97)
        self.assertEqual(step_stats["total"], 194 + 97 * 3)
        self.assertEqual(step_stats["matched"], step_stats["total"])
        self.assertEqual(step_stats["ratio"], 1.0)

        step_model = prepared["step_model"]
        inits = {i.name: numpy_helper.to_array(i) for i in step_model.graph.initializer}
        nodes = {(n.op_type, n.name): n for n in step_model.graph.node}

        # Verify all 97 MatMulInteger triplets (int8 weights, fp32 scales, zero zero-points)
        for node_name, _out_prefix, pt_key, expected_in, expected_out in get_linear_mappings(quantized=True):
            q_name = nodes[("MatMulInteger", node_name)].input[1]
            base = q_name[: -len("_quantized")]
            q = inits[q_name]
            scale = inits[base + "_scale"]
            zp = inits[base + "_zero_point"]

            self.assertEqual(q.dtype, np.int8)
            self.assertEqual(q.shape, (expected_in, expected_out))
            self.assertEqual(scale.dtype, np.float32)
            self.assertEqual(scale.shape, (expected_out,))
            self.assertEqual(zp.size, expected_out)
            self.assertTrue(np.all(zp == 0))

            expected_w = self.gpt_sd[f"model.{pt_key}"].numpy().T
            ref_q, ref_scale = symmetric_per_channel_quantize_int8(expected_w)
            np.testing.assert_array_equal(q, ref_q)
            np.testing.assert_allclose(scale, ref_scale, rtol=0.0, atol=0.0)

            reconstructed = q.astype(np.float32) * scale[None, :]
            max_err = float(np.max(np.abs(reconstructed - expected_w)))
            self.assertLessEqual(max_err, float(np.max(scale)) * 0.5001 + 1e-6)

        # Verify edge-case channels on ar_predict_layer.weight
        pred_q_name = nodes[("MatMulInteger", "/ar_predict_layer/MatMul_quant")].input[1]
        pred_base = pred_q_name[: -len("_quantized")]
        self.assertAlmostEqual(float(inits[pred_base + "_scale"][0]), 1.0, places=6)
        self.assertTrue(np.all(inits[pred_q_name][:, 0] == 0))
        self.assertAlmostEqual(float(inits[pred_base + "_scale"][1]), 0.01, places=6)
        self.assertEqual(int(inits[pred_q_name][0, 1]), 127)
        self.assertEqual(int(inits[pred_q_name][1, 1]), -64)

        # Verify remaining FP32 initializers were injected
        np.testing.assert_allclose(
            inits["t2s_model.model.ar_audio_position.alpha"],
            self.gpt_sd["model.ar_audio_position.alpha"].numpy(),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            inits["t2s_model.model.ar_audio_embedding.word_embeddings.weight"],
            self.gpt_sd["model.ar_audio_embedding.word_embeddings.weight"].numpy(),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            inits["t2s_model.model.h.layers.23.norm2.weight"],
            self.gpt_sd["model.h.layers.23.norm2.weight"].numpy(),
            atol=1e-6,
        )

        # Save to a V5 output dir and extract via native_safetensors.convert_part("gpt_step", ...)
        out_dir = self.root / "v5_out_int8"
        out_dir.mkdir(parents=True, exist_ok=True)
        step_onnx = out_dir / "gpt_step.onnx"
        step_st = out_dir / "gpt_step.safetensors"
        onnx.save(step_model, str(step_onnx))

        native_safetensors.convert_part("gpt_step", step_onnx, step_st)
        self.assertTrue(step_st.is_file())
        with safe_open(str(step_st), framework="numpy") as fh:
            meta = dict(fh.metadata() or {})
            self.assertEqual(meta.get("schema"), "astratts-gpt-step-inference-v1")
            self.assertEqual(meta.get("component"), "gpt_step")
            pred_w = fh.get_tensor("predict.weight")
            pred_s = fh.get_tensor("predict.scale")
            self.assertEqual(pred_w.dtype, np.int8)
            self.assertEqual(pred_w.shape, (1025, 512))
            self.assertEqual(pred_s.dtype, np.float32)
            self.assertEqual(pred_s.shape, (1025,))
            np.testing.assert_array_equal(pred_w, inits[pred_q_name].T)
            np.testing.assert_allclose(pred_s, inits[pred_base + "_scale"], rtol=0.0, atol=0.0)

    def test_prepare_custom_gpt_fp32_gpt_step_template_still_works(self) -> None:
        import native_safetensors

        tmpl_dir = self.tmpl_fp32
        prepared = v5_export.prepare_custom_gpt(
            gpt_path=str(self.gpt_ckpt),
            templates_dir=str(tmpl_dir),
            sovits_ckpt={"symbol_to_id": _make_symbol_table(732)},
        )

        step_stats = prepared["step_stats"]
        self.assertEqual(step_stats["quantized_matched"], 0)
        self.assertEqual(step_stats["total"], 194 + 97)
        self.assertEqual(step_stats["matched"], step_stats["total"])

        out_dir = self.root / "v5_out_fp32"
        out_dir.mkdir(parents=True, exist_ok=True)
        step_onnx = out_dir / "gpt_step.onnx"
        step_st = out_dir / "gpt_step.safetensors"
        onnx.save(prepared["step_model"], str(step_onnx))

        native_safetensors.convert_part("gpt_step", step_onnx, step_st)
        with safe_open(str(step_st), framework="numpy") as fh:
            meta = dict(fh.metadata() or {})
            self.assertEqual(meta.get("schema"), "astratts-gpt-step-f32-inference-v1")

    def test_prepare_custom_gpt_int8_rejects_missing_scale_or_zero_point(self) -> None:
        for suffix in ("_scale", "_zero_point"):
            tmpl_dir = self._clone_int8_templates(f"tmpl_missing{suffix}")
            step_path = tmpl_dir / "gpt_step.onnx"
            model = onnx.load(str(step_path))
            target = f"onnx::MatMul_2000{suffix}"
            kept = [i for i in model.graph.initializer if i.name != target]
            del model.graph.initializer[:]
            model.graph.initializer.extend(kept)
            onnx.save(model, str(step_path))

            with self.assertRaisesRegex(ValueError, target):
                v5_export.prepare_custom_gpt(str(self.gpt_ckpt), str(tmpl_dir))

    def test_prepare_custom_gpt_int8_rejects_nonsymmetric_zero_point(self) -> None:
        tmpl_dir = self._clone_int8_templates("tmpl_nonsym_zp")
        step_path = tmpl_dir / "gpt_step.onnx"
        model = onnx.load(str(step_path))
        for init in model.graph.initializer:
            if init.name == "onnx::MatMul_2000_zero_point":
                bad_zp = np.zeros(tuple(init.dims), dtype=np.int8)
                bad_zp[0] = 3
                init.CopyFrom(numpy_helper.from_array(bad_zp, name=init.name))
                break
        onnx.save(model, str(step_path))

        with self.assertRaisesRegex(ValueError, "zero_point"):
            v5_export.prepare_custom_gpt(str(self.gpt_ckpt), str(tmpl_dir))

    def test_prepare_custom_gpt_int8_rejects_bad_shape_and_nan(self) -> None:
        tmpl_dir = self.tmpl_int8

        bad_shape_sd = dict(self.gpt_sd)
        bad_shape_sd["model.h.layers.0.linear1.weight"] = torch.zeros((1024, 512), dtype=torch.float32)
        bad_shape_ckpt = self.root / "bad_shape.ckpt"
        torch.save({"weight": bad_shape_sd}, str(bad_shape_ckpt))
        with self.assertRaisesRegex(ValueError, "Shape mismatch|形状不匹配"):
            v5_export.prepare_custom_gpt(str(bad_shape_ckpt), str(tmpl_dir))

        nan_sd = dict(self.gpt_sd)
        nan_w = nan_sd["model.ar_predict_layer.weight"].clone()
        nan_w[0, 0] = float("nan")
        nan_sd["model.ar_predict_layer.weight"] = nan_w
        nan_ckpt = self.root / "nan_weight.ckpt"
        torch.save({"weight": nan_sd}, str(nan_ckpt))
        with self.assertRaisesRegex(ValueError, "Non-finite|NaN/Inf"):
            v5_export.prepare_custom_gpt(str(nan_ckpt), str(tmpl_dir))

    def test_shared_quantize_helper_matches_v2_converter(self) -> None:
        import v2_converter
        from gpt_step_safetensors import symmetric_per_channel_quantize_int8

        rng = np.random.default_rng(7)
        w = rng.standard_normal((16, 8)).astype(np.float32)
        w[:, 3] = 0.0
        q_shared, s_shared = symmetric_per_channel_quantize_int8(w)
        q_v2, s_v2 = v2_converter._symmetric_per_channel_quantize_int8(w)
        np.testing.assert_array_equal(q_shared, q_v2)
        np.testing.assert_array_equal(s_shared, s_v2)


if __name__ == "__main__":
    unittest.main()
