"""Shared strict node-aware ONNX template weight injector for V2 and V5 converters.

Both ``v2_converter.py`` and ``v5_export.py`` call ``inject_weights_into_model`` so
GPT (``gpt_encoder.onnx``, ``gpt_step.onnx``) and V2 SoVITS/VQ templates share a
single zero-tolerance implementation without circular imports.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("onnx_weight_injector")

_UNSUPPORTED_QUANTIZED_ONNX_OPS = frozenset({
    "QLinearMatMul",
    "QLinearConv",
    "QLinearAdd",
    "QLinearGlobalAveragePool",
    "ConvInteger",
})
_QUANTIZED_ONNX_OPS = frozenset({"MatMulInteger", "DynamicQuantizeLinear"}) | _UNSUPPORTED_QUANTIZED_ONNX_OPS


def _trainable_dtypes(tensor_proto: Any) -> set[int]:
    return {
        tensor_proto.FLOAT,
        tensor_proto.FLOAT16,
        tensor_proto.BFLOAT16,
        tensor_proto.DOUBLE,
    }


def _is_quantized_onnx_graph(model: Any) -> bool:
    for node in model.graph.node:
        if node.op_type in _QUANTIZED_ONNX_OPS:
            return True
    for init in model.graph.initializer:
        if init.name.endswith("_quantized"):
            return True
    return False


def _lookup_state_dict(
    state_dict: dict[str, Any],
    key: str,
    key_prefixes: list[str] | tuple[str, ...] | None = None,
) -> tuple[str | None, Any]:
    candidates = [key]
    if key.endswith("__fp16"):
        candidates.append(key[: -len("__fp16")])

    for cand in candidates:
        if cand in state_dict:
            return cand, state_dict[cand]
        for p in (key_prefixes or ()):
            prefixed = f"{p}.{cand}"
            if prefixed in state_dict:
                return prefixed, state_dict[prefixed]
            if cand.startswith(f"{p}."):
                stripped = cand[len(p) + 1 :]
                if stripped in state_dict:
                    return stripped, state_dict[stripped]
    return None, None


def _to_numpy(tensor: Any) -> Any:
    import numpy as np

    if isinstance(tensor, np.ndarray):
        return tensor
    if hasattr(tensor, "detach"):
        t = tensor.detach().cpu()
        if str(getattr(t, "dtype", "")) in ("torch.bfloat16", "bfloat16") and hasattr(t, "float"):
            t = t.float()
        return t.numpy()
    if hasattr(tensor, "numpy"):
        if str(getattr(tensor, "dtype", "")) in ("torch.bfloat16", "bfloat16") and hasattr(tensor, "float"):
            tensor = tensor.float()
        return tensor.numpy()
    return np.asarray(tensor)


def _symmetric_per_channel_quantize_int8(weight_in_out: Any) -> tuple[Any, Any]:
    """Symmetric per-output-channel int8 quantization for ONNX MatMulInteger ``[in, out]`` weights."""
    from gpt_step_safetensors import symmetric_per_channel_quantize_int8

    return symmetric_per_channel_quantize_int8(weight_in_out)


def _adapt_and_validate_array(
    arr: Any,
    init_shape: tuple[int, ...],
    *,
    init_name: str,
    pt_key: str,
    transpose: bool = False,
    shape_adapter: str | None = None,
    expected_shape: tuple[int, ...] | None = None,
) -> Any:
    import numpy as np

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


def _resolve_weight_initializer(
    input_name: str,
    initializers: dict[str, Any],
    producers_by_output: dict[str, Any],
) -> str | None:
    """Resolve a direct or single-Cast-wrapped weight initializer name."""
    if input_name in initializers:
        return input_name
    producer = producers_by_output.get(input_name)
    if (
        producer is not None
        and producer.op_type == "Cast"
        and len(producer.input) >= 1
        and producer.input[0] in initializers
    ):
        return producer.input[0]
    return None


def _build_graph_node_specs(
    graph: Any,
    initializers: dict[str, Any],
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
    producers_by_output = {
        out_name: node
        for node in graph.node
        for out_name in getattr(node, "output", ())
    }

    if graph_kind == "gpt_encoder":
        from gpt_encoder_safetensors import get_matmul_mappings

        for node_name, _out_name, pt_key, expected_shape in get_matmul_mappings():
            node = nodes_by_op_name.get(("MatMul", node_name))
            if node is None:
                raise ValueError(f"gpt_encoder.onnx missing expected MatMul node: {node_name}")
            init_name = (
                _resolve_weight_initializer(node.input[1], initializers, producers_by_output)
                if len(node.input) >= 2
                else None
            )
            if init_name is None:
                raise ValueError(f"gpt_encoder.onnx node {node_name}: weight input is not an initializer")
            anonymous_specs[init_name] = (pt_key, expected_shape, True, None)

    elif graph_kind == "gpt_step":
        from gpt_step_safetensors import get_linear_mappings

        quantized = any(n.op_type == "MatMulInteger" for n in graph.node)
        mappings = get_linear_mappings(quantized)
        if quantized:
            expected_node_names = {node_name for node_name, *_ in mappings}
            extra_mmi = sorted(
                n.name for n in graph.node if n.op_type == "MatMulInteger" and n.name not in expected_node_names
            )
            if extra_mmi:
                raise ValueError(f"gpt_step.onnx contains unmapped MatMulInteger node(s): {extra_mmi[:5]}")
        for node_name, _out_prefix, pt_key, expected_in, expected_out in mappings:
            if quantized:
                node = nodes_by_op_name.get(("MatMulInteger", node_name))
                if node is None:
                    raise ValueError(f"gpt_step.onnx missing expected MatMulInteger node: {node_name}")
                if len(node.input) < 2:
                    raise ValueError(f"gpt_step.onnx node {node_name}: missing weight input")
                q_name = node.input[1]
                if not q_name.endswith("_quantized"):
                    raise ValueError(f"gpt_step.onnx node {node_name}: unexpected quantized weight name {q_name}")
                base = q_name[: -len("_quantized")]
                scale_name = base + "_scale"
                zp_name = base + "_zero_point"
                missing_q = [n for n in (q_name, scale_name, zp_name) if n not in initializers]
                if missing_q:
                    raise ValueError(
                        f"gpt_step.onnx node {node_name}: missing quantized initializers: {missing_q}"
                    )
                quant_specs[q_name] = (pt_key, (expected_in, expected_out), scale_name, zp_name)
            else:
                node = nodes_by_op_name.get(("MatMul", node_name))
                if node is None:
                    raise ValueError(f"gpt_step.onnx missing expected MatMul node: {node_name}")
                init_name = (
                    _resolve_weight_initializer(node.input[1], initializers, producers_by_output)
                    if len(node.input) >= 2
                    else None
                )
                if init_name is None:
                    raise ValueError(f"gpt_step.onnx node {node_name}: weight input is not an initializer")
                anonymous_specs[init_name] = (pt_key, (expected_in, expected_out), True, None)
        if quantized:
            extra_q_inits = sorted(
                name for name in initializers if name.endswith("_quantized") and name not in quant_specs
            )
            if extra_q_inits:
                raise ValueError(f"gpt_step.onnx contains unmapped quantized initializer(s): {extra_q_inits[:5]}")

    elif graph_kind == "sovits":
        from sovits_safetensors import MATMUL_MAP, PRELU_NODE_NAME, PRELU_WEIGHT_KEY

        for node_name, pt_key in MATMUL_MAP.items():
            node = nodes_by_op_name.get(("MatMul", node_name))
            if node is None:
                raise ValueError(f"sovits.onnx missing expected MatMul node: {node_name}")
            init_name = (
                _resolve_weight_initializer(node.input[1], initializers, producers_by_output)
                if len(node.input) >= 2
                else None
            )
            if init_name is None:
                raise ValueError(f"sovits.onnx node {node_name}: weight input is not an initializer")
            anonymous_specs[init_name] = (pt_key, None, True, None)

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


def _cast_and_check_finite(adapted: Any, target_dtype: Any, *, init_name: str, pt_key: str) -> Any:
    import numpy as np

    with np.errstate(over="ignore", invalid="ignore"):
        casted = np.ascontiguousarray(adapted, dtype=target_dtype)
    if not np.isfinite(casted).all():
        raise ValueError(
            f"Non-finite values after casting {pt_key!r} to {target_dtype} for {init_name!r}"
        )
    return casted


def inject_weights_into_model(
    template_onnx_path: str | Path,
    state_dict: dict[str, Any],
    *,
    key_prefixes: list[str] | tuple[str, ...] | None = None,
    graph_kind: str | None = None,
    reject_quantized: bool = False,
) -> tuple[Any, dict[str, int]]:
    """Inject PyTorch weights into an ONNX template in memory with strict node-aware checks."""
    import numpy as np
    import onnx
    from onnx import TensorProto, numpy_helper

    template_path = Path(template_onnx_path)
    if not template_path.is_file():
        raise FileNotFoundError(f"ONNX template file not found: {template_path}")

    resolved_kind = graph_kind or _infer_graph_kind(template_path)
    model = onnx.load(str(template_path), load_external_data=False)
    unsupported_ops = sorted({
        node.op_type for node in model.graph.node if node.op_type in _UNSUPPORTED_QUANTIZED_ONNX_OPS
    })
    if unsupported_ops:
        raise ValueError(
            f"模板 {template_path.name} 包含不支持的量化算子 {unsupported_ops}；"
            "仅支持未量化 FP32/FP16 模板或对称每通道 INT8 MatMulInteger gpt_step.onnx 模板。"
        )
    if reject_quantized and _is_quantized_onnx_graph(model):
        raise ValueError(
            f"模板 {template_path.name} 已是 INT8 量化图，无法注入自定义 GPT 权重；"
            "请提供未量化的 FP32/FP16 模板（量化可通过 tools/v5_optimize_gpt.py 后处理完成）。"
        )
    if resolved_kind == "gpt_step" and not reject_quantized:
        has_matmul_integer = any(node.op_type == "MatMulInteger" for node in model.graph.node)
        if not has_matmul_integer and _is_quantized_onnx_graph(model):
            raise ValueError(
                f"模板 {template_path.name} 包含量化节点或权重但缺少 MatMulInteger 节点，"
                "无法重打包 INT8 权重；请提供标准 MatMulInteger INT8 或 FP32/FP16 模板。"
            )

    graph = model.graph
    initializers = {init.name: init for init in graph.initializer}
    trainable_dtypes = _trainable_dtypes(TensorProto)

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
                f"{template_path.name}: missing required state_dict key {pt_key!r} "
                f"for quantized initializer {q_name!r}"
            )
        q_init = initializers[q_name]
        scale_init = initializers[scale_name]
        zp_init = initializers[zp_name]

        if q_init.data_type != TensorProto.INT8:
            raise ValueError(
                f"{template_path.name}: unsupported quantized weight dtype for {q_name!r}: "
                f"expected INT8, got data_type={q_init.data_type}"
            )
        if scale_init.data_type != TensorProto.FLOAT or tuple(scale_init.dims) != (expected_shape[1],):
            raise ValueError(
                f"{template_path.name}: invalid quantized scale {scale_name!r}: "
                f"expected FP32 {(expected_shape[1],)}, got data_type={scale_init.data_type} shape={tuple(scale_init.dims)}"
            )
        existing_zp = numpy_helper.to_array(zp_init)
        if existing_zp.size != expected_shape[1] or bool(np.any(existing_zp != 0)):
            raise ValueError(
                f"{template_path.name}: asymmetric zero_point is unsupported ({zp_name!r}): "
                f"expected all-zero symmetric per-channel zero_point of size {expected_shape[1]}"
            )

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
                    f"{template_path.name}: missing required state_dict key {pt_key!r} "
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
            casted = _cast_and_check_finite(
                adapted, target_dtype, init_name=init_name, pt_key=found_key or pt_key
            )
            new_init = numpy_helper.from_array(casted, name=init_name)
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
            is_trainable = init.data_type in trainable_dtypes or init_name.startswith("onnx::")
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
        casted = _cast_and_check_finite(
            adapted, target_dtype, init_name=init_name, pt_key=found_key or init_name
        )
        new_init = numpy_helper.from_array(casted, name=init_name)
        init.CopyFrom(new_init)
        handled.add(init_name)
        matched += 1

    if unmatched_trainable:
        raise ValueError(
            f"{template_path.name}: {len(unmatched_trainable)} unmatched trainable initializer(s): "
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
        "ratio": (matched / total_inits) if total_inits > 0 else 1.0,
    }
    return model, stats


def inject_weights_to_onnx(
    template_onnx_path: str | Path,
    state_dict: dict[str, Any],
    output_onnx_path: str | Path,
    key_prefixes: list[str] | tuple[str, ...] | None = None,
    graph_kind: str | None = None,
    *,
    reject_quantized: bool = False,
) -> dict[str, int]:
    import onnx

    logger.info(f"Injecting weights into {Path(template_onnx_path).name} -> {Path(output_onnx_path).name}...")
    model, stats = inject_weights_into_model(
        template_onnx_path,
        state_dict,
        key_prefixes=key_prefixes,
        graph_kind=graph_kind,
        reject_quantized=reject_quantized,
    )
    out_parent = Path(output_onnx_path).resolve().parent
    out_parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_onnx_path))
    match_pct = (stats["matched"] / stats["total"]) * 100 if stats["total"] > 0 else 100.0
    logger.info(
        f"  Matched {stats['matched']}/{stats['total']} initializers ({match_pct:.1f}%, "
        f"anonymous={stats['anonymous_matched']}, quantized={stats['quantized_matched']})."
    )
    return stats
