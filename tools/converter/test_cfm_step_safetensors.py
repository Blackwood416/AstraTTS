#!/usr/bin/env python3
"""Unit tests for tools/converter/cfm_step_safetensors.py."""

from __future__ import annotations

import contextlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

_CONVERTER_DIR = str(Path(__file__).resolve().parent)
if _CONVERTER_DIR not in sys.path:
    sys.path.insert(0, _CONVERTER_DIR)

import cfm_step_safetensors as extractor  # noqa: E402


def read_safetensors(path: Path) -> tuple[dict[str, str], dict[str, tuple[str, list[int], np.ndarray]]]:
    """Read a safetensors file without requiring the optional safetensors package."""
    raw = path.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    metadata = dict(header.pop("__metadata__", {}))
    data = raw[8 + header_len :]
    tensors: dict[str, tuple[str, list[int], np.ndarray]] = {}
    for name, info in header.items():
        dtype = info["dtype"]
        shape = list(info["shape"])
        start, end = info["data_offsets"]
        np_dtype = {"F32": np.float32, "F16": np.float16}[dtype]
        arr = np.frombuffer(data[start:end], dtype=np_dtype).reshape(shape).copy()
        tensors[name] = (dtype, shape, arr)
    return metadata, tensors


def build_synthetic_cfm_step_onnx(
    path: Path,
    *,
    blocks: int = 1,
    dtype: np.dtype = np.float32,
    use_fp16_suffix: bool = False,
    add_cast_nodes: bool = False,
    omit_named: set[str] | None = None,
    override_initializers: dict[str, np.ndarray] | None = None,
    extra_initializers: dict[str, np.ndarray] | None = None,
) -> None:
    """Build a minimal synthetic cfm_step.onnx graph for testing."""
    omit_named = omit_named or set()
    override_initializers = override_initializers or {}
    extra_initializers = extra_initializers or {}

    initializers: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def add_weight(plain_name: str, shape: tuple[int, ...], fill_value: float = 0.0) -> str:
        init_name = plain_name + "__fp16" if use_fp16_suffix else plain_name
        if plain_name in override_initializers:
            arr = override_initializers[plain_name]
        else:
            arr = np.full(shape, fill_value, dtype=dtype)
        initializers.append(numpy_helper.from_array(arr, name=init_name))
        if add_cast_nodes:
            nodes.append(
                helper.make_node(
                    "Cast",
                    [init_name],
                    [plain_name],
                    to=TensorProto.FLOAT,
                    name="fp16w_cast_" + plain_name.replace("/", "_").replace(".", "_"),
                )
            )
            return plain_name
        return init_name

    def add_named(suffix: str, shape: tuple[int, ...], fill_value: float = 0.0) -> str | None:
        if suffix in omit_named:
            return None
        return add_weight("dit." + suffix, shape, fill_value=fill_value)

    def add_matmul(
        node_name: str,
        shape: tuple[int, ...],
        fill_value: float = 0.0,
        bias_input: str | None = None,
    ) -> None:
        raw_name = "onnx::MatMul_" + node_name.strip("/").replace("/", "_")
        weight_input = add_weight(raw_name, shape, fill_value=fill_value)
        mm_out = node_name + "_out"
        nodes.append(
            helper.make_node(
                "MatMul",
                ["dummy_in", weight_input],
                [mm_out],
                name=node_name,
            )
        )
        if bias_input is not None:
            nodes.append(
                helper.make_node(
                    "Add",
                    [mm_out, bias_input],
                    [node_name + "_bias_out"],
                    name=node_name + "_Add",
                )
            )

    # Required Constant nodes (strictly decreasing schedules in (0, 1] with Mul consumers).
    time_freq = np.exp(-np.arange(128, dtype=np.float32) * (np.log(10000.0) / 127.0)).reshape(1, 128)
    rope_freq = (1.0 / (10000.0 ** (np.arange(0, 64, 2, dtype=np.float32) / 64.0))).astype(np.float32)
    nodes.append(
        helper.make_node(
            "Constant",
            [],
            ["/time_embed/time_embed/Constant_2_output_0"],
            value=numpy_helper.from_array(time_freq),
        )
    )
    nodes.append(
        helper.make_node(
            "Mul",
            ["dummy_in", "/time_embed/time_embed/Constant_2_output_0"],
            ["/time_embed/time_embed/Mul_output_0"],
            name="/time_embed/time_embed/Mul",
        )
    )
    nodes.append(
        helper.make_node(
            "Constant",
            [],
            ["/Constant_8_output_0"],
            value=numpy_helper.from_array(rope_freq),
        )
    )
    nodes.append(
        helper.make_node(
            "Mul",
            ["dummy_in", "/Constant_8_output_0"],
            ["/Mul_rope_output_0"],
            name="/Mul_rope",
        )
    )

    # Time embedding MLP.
    add_named("time_embed.time_mlp.0.weight", (1024, 256), fill_value=0.25)
    add_named("time_embed.time_mlp.0.bias", (1024,), fill_value=0.125)
    add_named("time_embed.time_mlp.2.weight", (1024, 1024), fill_value=0.5)
    add_named("time_embed.time_mlp.2.bias", (1024,), fill_value=-0.25)

    # input_embed.proj (columns 0:100 are sliced and transposed to [100, 1024]).
    if "input_embed.proj.weight" not in omit_named:
        proj = np.zeros((1024, 712), dtype=dtype)
        proj[0, 0] = np.array(1.25, dtype=dtype)
        proj[3, 99] = np.array(-2.5, dtype=dtype)
        proj[0, 100] = np.array(9.0, dtype=dtype)
        override = override_initializers.get("dit.input_embed.proj.weight")
        if override is not None:
            proj = override
        init_name = "dit.input_embed.proj.weight__fp16" if use_fp16_suffix else "dit.input_embed.proj.weight"
        initializers.append(numpy_helper.from_array(proj, name=init_name))
        if add_cast_nodes:
            nodes.append(
                helper.make_node(
                    "Cast",
                    [init_name],
                    ["dit.input_embed.proj.weight"],
                    to=TensorProto.FLOAT,
                    name="fp16w_cast_dit_input_embed_proj_weight",
                )
            )

    # Grouped positional convolutions.
    for idx in (0, 2):
        add_named(f"input_embed.conv_pos_embed.conv1d.{idx}.weight", (1024, 64, 31), fill_value=0.0)
        add_named(f"input_embed.conv_pos_embed.conv1d.{idx}.bias", (1024,), fill_value=0.0)

    # Final AdaLN + projection.
    add_named("norm_out.linear.weight", (2048, 1024), fill_value=0.0)
    add_named("norm_out.linear.bias", (2048,), fill_value=0.0)
    proj_out_bias = add_named("proj_out.bias", (extractor.MEL,), fill_value=0.0)
    add_matmul("/proj_out/MatMul", (1024, extractor.MEL), fill_value=0.5, bias_input=proj_out_bias)

    # Transformer blocks.
    for n in range(blocks):
        base = f"transformer_blocks.{n}"
        add_named(f"{base}.attn_norm.linear.weight", (6144, 1024), fill_value=0.0)
        add_named(f"{base}.attn_norm.linear.bias", (6144,), fill_value=0.0)
        for proj_name in ("to_q", "to_k", "to_v"):
            bias_inp = add_named(f"{base}.attn.{proj_name}.bias", (1024,), fill_value=0.0)
            add_matmul(f"/{base}/attn/{proj_name}/MatMul", (1024, 1024), fill_value=0.0, bias_input=bias_inp)
        to_out_bias = add_named(f"{base}.attn.to_out.0.bias", (1024,), fill_value=0.0)
        add_matmul(f"/{base}/attn/to_out.0/MatMul", (1024, 1024), fill_value=0.0, bias_input=to_out_bias)
        ff1_bias = add_named(f"{base}.ff.ff.0.0.bias", (extractor.FFN,), fill_value=0.0)
        add_matmul(f"/{base}/ff/ff/ff.0/ff.0.0/MatMul", (1024, extractor.FFN), fill_value=0.0, bias_input=ff1_bias)
        ff2_bias = add_named(f"{base}.ff.ff.2.bias", (1024,), fill_value=0.0)
        add_matmul(f"/{base}/ff/ff/ff.2/MatMul", (extractor.FFN, 1024), fill_value=0.0, bias_input=ff2_bias)

    for extra_name, extra_arr in extra_initializers.items():
        initializers.append(numpy_helper.from_array(extra_arr, name=extra_name))

    graph = helper.make_graph(
        nodes,
        "synthetic_cfm_step",
        [helper.make_tensor_value_info("dummy_in", TensorProto.FLOAT, [1, 1024])],
        [],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, str(path))


class CfmStepSafetensorsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_cfm_step_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_extractor(self, source: Path, output: Path) -> int:
        with mock.patch.object(extractor, "BLOCKS", 1), contextlib.redirect_stdout(io.StringIO()):
            return extractor.main(["--source", str(source), "--output", str(output), "--force"])

    def test_default_block_count_matches_expected_tensor_count(self) -> None:
        self.assertEqual(extractor.BLOCKS, 22)
        self.assertEqual(15 + extractor.BLOCKS * 14, 323)

    def test_extract_fp16_suffixed_graph_with_cast_nodes(self) -> None:
        src = self.root / "cfm_step_fp16.onnx"
        dst = self.root / "cfm_step_fp16.safetensors"
        build_synthetic_cfm_step_onnx(
            src,
            blocks=1,
            dtype=np.float16,
            use_fp16_suffix=True,
            add_cast_nodes=True,
        )

        code = self._run_extractor(src, dst)
        self.assertEqual(code, 0)

        metadata, tensors = read_safetensors(dst)
        self.assertEqual(metadata["schema"], "astratts-cfm-step-inference-v1")
        self.assertEqual(metadata["component"], "cfm_step")
        self.assertEqual(metadata["architecture"], "GPT-SoVITS-V5-DiT")
        self.assertEqual(metadata["format"], "onnx-extracted")
        self.assertEqual(metadata["source_sha256"], extractor.sha256_file(src))
        self.assertEqual(len(tensors), 15 + 14)

        for name, (dtype, _, arr) in tensors.items():
            self.assertEqual(dtype, "F32", f"{name} should be F32")
            self.assertTrue(np.isfinite(arr).all(), f"{name} should be finite")

        _, proj_shape, proj_arr = tensors["input_embed.proj.weight"]
        self.assertEqual(proj_shape, [100, 1024])
        self.assertAlmostEqual(float(proj_arr[0, 0]), 1.25, places=5)
        self.assertAlmostEqual(float(proj_arr[99, 3]), -2.5, places=5)
        self.assertEqual(tensors["time_mlp.0.weight"][1], [1024, 256])
        self.assertAlmostEqual(float(tensors["time_mlp.0.weight"][2][0, 0]), 0.25, places=5)
        self.assertEqual(tensors["proj_out.weight"][1], [1024, 100])
        self.assertAlmostEqual(float(tensors["proj_out.weight"][2][0, 0]), 0.5, places=5)

    def test_extract_plain_fp32_graph(self) -> None:
        src = self.root / "cfm_step_fp32.onnx"
        dst = self.root / "cfm_step_fp32.safetensors"
        # Use a value that cannot be represented exactly in FP16 to verify FP32 preservation.
        precise_bias = np.full((1024,), np.float32(0.12345679), dtype=np.float32)
        build_synthetic_cfm_step_onnx(
            src,
            blocks=1,
            dtype=np.float32,
            use_fp16_suffix=False,
            add_cast_nodes=False,
            override_initializers={"dit.time_embed.time_mlp.0.bias": precise_bias},
        )

        code = self._run_extractor(src, dst)
        self.assertEqual(code, 0)

        metadata, tensors = read_safetensors(dst)
        self.assertEqual(metadata["schema"], "astratts-cfm-step-inference-v1")
        self.assertEqual(metadata["component"], "cfm_step")
        self.assertEqual(len(tensors), 15 + 14)
        for name, (dtype, _, _) in tensors.items():
            self.assertEqual(dtype, "F32", f"{name} should be F32")

        _, bias_shape, bias_arr = tensors["time_mlp.0.bias"]
        self.assertEqual(bias_shape, [1024])
        self.assertAlmostEqual(float(bias_arr[0]), 0.12345679, places=7)

        _, proj_shape, proj_arr = tensors["input_embed.proj.weight"]
        self.assertEqual(proj_shape, [100, 1024])
        self.assertAlmostEqual(float(proj_arr[0, 0]), 1.25, places=6)
        self.assertAlmostEqual(float(proj_arr[99, 3]), -2.5, places=6)

    def test_missing_named_initializer_raises(self) -> None:
        src = self.root / "cfm_step_missing.onnx"
        dst = self.root / "cfm_step_missing.safetensors"
        build_synthetic_cfm_step_onnx(
            src,
            blocks=1,
            dtype=np.float32,
            omit_named={"time_embed.time_mlp.0.bias"},
        )

        with self.assertRaisesRegex(ValueError, "missing named initializer"):
            self._run_extractor(src, dst)

    def test_unsupported_dtypes_raise(self) -> None:
        for bad_dtype in (np.int64, np.float64):
            with self.subTest(dtype=bad_dtype.__name__):
                src = self.root / f"cfm_step_{bad_dtype.__name__}.onnx"
                dst = self.root / f"cfm_step_{bad_dtype.__name__}.safetensors"
                bad_arr = np.zeros((1024,), dtype=bad_dtype)
                build_synthetic_cfm_step_onnx(
                    src,
                    blocks=1,
                    dtype=np.float32,
                    override_initializers={"dit.time_embed.time_mlp.0.bias": bad_arr},
                )
                with self.assertRaisesRegex(ValueError, "expected FP16/FP32"):
                    self._run_extractor(src, dst)

    def test_non_finite_values_raise(self) -> None:
        src = self.root / "cfm_step_nan.onnx"
        dst = self.root / "cfm_step_nan.safetensors"
        bad_arr = np.zeros((1024,), dtype=np.float32)
        bad_arr[0] = np.nan
        build_synthetic_cfm_step_onnx(
            src,
            blocks=1,
            dtype=np.float32,
            override_initializers={"dit.time_embed.time_mlp.0.bias": bad_arr},
        )
        with self.assertRaisesRegex(ValueError, "non-finite values"):
            self._run_extractor(src, dst)

    def test_duplicate_plain_and_fp16_initializer_rejected_as_unused(self) -> None:
        src = self.root / "cfm_step_dup.onnx"
        dst = self.root / "cfm_step_dup.safetensors"
        build_synthetic_cfm_step_onnx(
            src,
            blocks=1,
            dtype=np.float32,
            use_fp16_suffix=False,
            add_cast_nodes=False,
            extra_initializers={
                "dit.time_embed.time_mlp.0.bias__fp16": np.zeros((1024,), dtype=np.float16),
            },
        )
        with self.assertRaisesRegex(ValueError, "unused initializers"):
            self._run_extractor(src, dst)


if __name__ == "__main__":
    unittest.main(verbosity=2)
