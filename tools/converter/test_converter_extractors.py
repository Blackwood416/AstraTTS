#!/usr/bin/env python3
"""Unit tests for _safetensors_compat.py and all 10 ONNX-to-safetensors extractors."""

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
from safetensors import safe_open
from safetensors.numpy import load_file as st_load_file

_CONVERTER_DIR = str(Path(__file__).resolve().parent)
if _CONVERTER_DIR not in sys.path:
    sys.path.insert(0, _CONVERTER_DIR)

import _safetensors_compat as compat  # noqa: E402
import bert_safetensors  # noqa: E402
import cfm_cond_safetensors  # noqa: E402
import cfm_step_safetensors  # noqa: E402
import gpt_encoder_safetensors  # noqa: E402
import gpt_step_safetensors  # noqa: E402
import sovits_safetensors  # noqa: E402
import ssl_safetensors  # noqa: E402
import v5_encp_safetensors  # noqa: E402
import v5_frontend_safetensors  # noqa: E402
import vq_encoder_safetensors  # noqa: E402


def _save_onnx(path: Path, nodes: list, initializers: list) -> Path:
    graph = helper.make_graph(nodes, "synthetic", [], [], initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def _const_node(name: str, output: str, array: np.ndarray):
    return helper.make_node(
        "Constant",
        inputs=[],
        outputs=[output],
        name=name,
        value=numpy_helper.from_array(array),
    )


def _read_metadata(path: Path) -> dict[str, str]:
    with safe_open(str(path), framework="numpy") as f:
        return dict(f.metadata() or {})


def _run_cli(module, source: Path, output: Path, *, force: bool = True) -> int:
    argv = [module.__name__, "--source", str(source), "--output", str(output)]
    if force:
        argv.append("--force")
    with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
        return module.main()


class SafetensorsCompatTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_compat_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_roundtrip_dtypes_metadata_and_duck_typed_tensor(self) -> None:
        class FakeTorchTensor:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = arr

            def detach(self):
                return self

            def cpu(self):
                return self

            def contiguous(self):
                return self

            def numpy(self) -> np.ndarray:
                return self._arr

        big_endian = np.array([1.5, -2.25], dtype=">f4")
        tensors = {
            "f32": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            "f16": np.array([0.5, -0.5], dtype=np.float16),
            "i8": np.array([-128, 0, 127], dtype=np.int8),
            "i64": np.array([1, 2, 3], dtype=np.int64),
            "flag": np.array([True, False], dtype=np.bool_),
            "big_endian": big_endian,
            "duck": FakeTorchTensor(np.array([42.0], dtype=np.float32)),
        }
        out = self.root / "nested" / "compat.safetensors"
        compat.save_file(tensors, out, metadata={"schema": "test-v1", "component": "compat"})

        loaded = st_load_file(str(out))
        self.assertEqual(set(loaded.keys()), set(tensors.keys()))
        np.testing.assert_array_equal(loaded["f32"], tensors["f32"])
        np.testing.assert_array_equal(loaded["f16"], tensors["f16"])
        np.testing.assert_array_equal(loaded["i8"], tensors["i8"])
        np.testing.assert_array_equal(loaded["i64"], tensors["i64"])
        np.testing.assert_array_equal(loaded["flag"], tensors["flag"])
        np.testing.assert_allclose(loaded["big_endian"], np.array([1.5, -2.25], dtype=np.float32))
        np.testing.assert_array_equal(loaded["duck"], np.array([42.0], dtype=np.float32))

        meta = _read_metadata(out)
        self.assertEqual(meta, {"schema": "test-v1", "component": "compat"})

        # Header length must be 8-byte aligned.
        raw = out.read_bytes()
        header_len = struct.unpack("<Q", raw[:8])[0]
        self.assertEqual(header_len % 8, 0)
        parsed = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
        self.assertEqual(parsed["__metadata__"]["schema"], "test-v1")

    def test_unsupported_dtype_raises(self) -> None:
        out = self.root / "bad_dtype.safetensors"
        with self.assertRaises(TypeError):
            compat.save_file({"c": np.array([1 + 2j], dtype=np.complex64)}, out)


class V5FrontendExtractorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_v5_frontend_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_valid_graph(self, path: Path) -> Path:
        nodes = [
            _const_node("c_spec", "spec_win", np.ones((2048,), dtype=np.float32) * 0.5),
            _const_node("c_mel", "mel_win", np.ones((1280,), dtype=np.float32) * 0.25),
            _const_node("c_fb", "mel_fb", np.ones((100, 641), dtype=np.float32) * 0.1),
        ]
        return _save_onnx(path, nodes, [])

    def test_valid_extraction_and_overwrite_guard(self) -> None:
        src = self._build_valid_graph(self.root / "v5_frontend.onnx")
        out = self.root / "v5_frontend.safetensors"
        self.assertEqual(_run_cli(v5_frontend_safetensors, src, out, force=False), 0)

        loaded = st_load_file(str(out))
        self.assertEqual(set(loaded.keys()), {"spec_window", "mel_window", "mel_filter"})
        self.assertEqual(loaded["spec_window"].shape, (2048,))
        self.assertEqual(loaded["mel_window"].shape, (1280,))
        self.assertEqual(loaded["mel_filter"].shape, (100, 641))
        meta = _read_metadata(out)
        self.assertEqual(meta["schema"], "astratts-v5-frontend-inference-v1")
        self.assertEqual(meta["component"], "v5_frontend")
        self.assertEqual(meta["spec_fft"], "2048")
        self.assertEqual(meta["mel_fft"], "1280")
        self.assertEqual(meta["source_sha256"], v5_frontend_safetensors.sha256_file(src))

        with self.assertRaises(FileExistsError):
            _run_cli(v5_frontend_safetensors, src, out, force=False)

    def test_rejects_initializers_negative_and_missing_constants(self) -> None:
        # Non-empty initializer
        bad_init = _save_onnx(
            self.root / "bad_init.onnx",
            [_const_node("c1", "o1", np.ones((2048,), dtype=np.float32))],
            [numpy_helper.from_array(np.zeros((4,), dtype=np.float32), name="extra")],
        )
        with self.assertRaisesRegex(ValueError, "weightless"):
            _run_cli(v5_frontend_safetensors, bad_init, self.root / "o1.safetensors")

        # Negative value in mel_filter
        bad_neg = _save_onnx(
            self.root / "bad_neg.onnx",
            [
                _const_node("c1", "o1", np.ones((2048,), dtype=np.float32)),
                _const_node("c2", "o2", np.ones((1280,), dtype=np.float32)),
                _const_node("c3", "o3", -np.ones((100, 641), dtype=np.float32)),
            ],
            [],
        )
        with self.assertRaisesRegex(ValueError, "negative values"):
            _run_cli(v5_frontend_safetensors, bad_neg, self.root / "o2.safetensors")

        # Missing mel_filter constant
        bad_missing = _save_onnx(
            self.root / "bad_missing.onnx",
            [
                _const_node("c1", "o1", np.ones((2048,), dtype=np.float32)),
                _const_node("c2", "o2", np.ones((1280,), dtype=np.float32)),
            ],
            [],
        )
        with self.assertRaisesRegex(ValueError, "missing constants"):
            _run_cli(v5_frontend_safetensors, bad_missing, self.root / "o3.safetensors")


class VqEncoderExtractorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_vq_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_valid_fp16_and_fp32_variants(self) -> None:
        for variant, dtype, suffix in (("v5", np.float16, "__fp16"), ("v2", np.float32, "")):
            inits = [
                numpy_helper.from_array(np.zeros((768, 768, 2), dtype=dtype), name=f"ssl_proj.weight{suffix}"),
                numpy_helper.from_array(np.ones((768,), dtype=dtype), name=f"ssl_proj.bias{suffix}"),
                numpy_helper.from_array(np.zeros((768, 1024), dtype=dtype), name=f"onnx::MatMul_1{suffix}"),
            ]
            src = _save_onnx(self.root / f"vq_{variant}.onnx", [], inits)
            out = self.root / f"vq_{variant}.safetensors"
            self.assertEqual(_run_cli(vq_encoder_safetensors, src, out), 0)

            loaded = st_load_file(str(out))
            self.assertEqual(set(loaded.keys()), {"ssl_proj.weight", "ssl_proj.bias", "quantizer.codebook"})
            self.assertEqual(loaded["ssl_proj.weight"].shape, (768, 768, 2))
            self.assertEqual(loaded["ssl_proj.weight"].dtype, np.float32)
            self.assertEqual(loaded["quantizer.codebook"].shape, (768, 1024))
            meta = _read_metadata(out)
            self.assertEqual(meta["schema"], "astratts-vq-encoder-inference-v1")
            self.assertEqual(meta["component"], "vq_encoder")

    def test_rejects_bad_shape_or_count(self) -> None:
        bad_shape = _save_onnx(
            self.root / "vq_bad_shape.onnx",
            [],
            [
                numpy_helper.from_array(np.zeros((768, 768, 3), dtype=np.float16), name="ssl_proj.weight__fp16"),
                numpy_helper.from_array(np.zeros((768,), dtype=np.float16), name="ssl_proj.bias__fp16"),
                numpy_helper.from_array(np.zeros((768, 1024), dtype=np.float16), name="codebook"),
            ],
        )
        with self.assertRaisesRegex(ValueError, "expected shape"):
            _run_cli(vq_encoder_safetensors, bad_shape, self.root / "bad.safetensors")

        bad_count = _save_onnx(
            self.root / "vq_bad_count.onnx",
            [],
            [numpy_helper.from_array(np.zeros((768,), dtype=np.float32), name="ssl_proj.bias")],
        )
        with self.assertRaisesRegex(ValueError, "expected 3 initializers"):
            _run_cli(vq_encoder_safetensors, bad_count, self.root / "bad2.safetensors")


class CfmCondExtractorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_cfm_cond_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_graph(self, path: Path, *, include_pos: bool = True, bad_pw1_shape: bool = False) -> Path:
        inits = []
        nodes = []

        def add_cast_init(logical_name: str, shape: tuple[int, ...]) -> None:
            raw_name = logical_name + "__fp16"
            inits.append(numpy_helper.from_array(np.zeros(shape, dtype=np.float16), name=raw_name))
            nodes.append(helper.make_node("Cast", [raw_name], [logical_name], to=TensorProto.FLOAT))

        add_cast_init("dit.input_embed.proj.weight", (1024, 712))
        add_cast_init("dit.input_embed.proj.bias", (1024,))
        for b in range(cfm_cond_safetensors.BLOCKS):
            prefix = f"dit.text_embed.text_blocks.{b}"
            add_cast_init(f"{prefix}.dwconv.weight", (512, 1, 7))
            add_cast_init(f"{prefix}.dwconv.bias", (512,))
            add_cast_init(f"{prefix}.norm.weight", (512,))
            add_cast_init(f"{prefix}.norm.bias", (512,))
            add_cast_init(f"{prefix}.pwconv1.bias", (1024,))
            add_cast_init(f"{prefix}.grn.gamma", (1, 1, 1024))
            add_cast_init(f"{prefix}.grn.beta", (1, 1, 1024))
            add_cast_init(f"{prefix}.pwconv2.bias", (512,))

            pw1_shape = (512, 512) if (bad_pw1_shape and b == 0) else (512, 1024)
            add_cast_init(f"anon_pw1_{b}", pw1_shape)
            add_cast_init(f"anon_pw2_{b}", (1024, 512))
            nodes.append(
                helper.make_node(
                    "MatMul",
                    ["x", f"anon_pw1_{b}"],
                    [f"pw1_out_{b}"],
                    name=f"/text_embed/text_blocks/text_blocks.{b}/pwconv1/MatMul",
                )
            )
            nodes.append(
                helper.make_node(
                    "MatMul",
                    ["x", f"anon_pw2_{b}"],
                    [f"pw2_out_{b}"],
                    name=f"/text_embed/text_blocks/text_blocks.{b}/pwconv2/MatMul",
                )
            )

        if include_pos:
            nodes.append(_const_node("pos_c", "pos_out", np.zeros((4096, 512), dtype=np.float32)))
        return _save_onnx(path, nodes, inits)

    def test_valid_extraction(self) -> None:
        src = self._build_graph(self.root / "cfm_cond.onnx")
        out = self.root / "cfm_cond.safetensors"
        self.assertEqual(_run_cli(cfm_cond_safetensors, src, out), 0)

        loaded = st_load_file(str(out))
        self.assertEqual(len(loaded), 43)
        self.assertEqual(loaded["pos_embed"].shape, (4096, 512))
        self.assertEqual(loaded["input_embed.proj.weight"].shape, (1024, 712))
        self.assertEqual(loaded["text_blocks.0.pwconv1.weight"].shape, (512, 1024))
        meta = _read_metadata(out)
        self.assertEqual(meta["schema"], "astratts-cfm-cond-inference-v1")
        self.assertEqual(meta["component"], "cfm_cond")

    def test_rejects_missing_pos_or_bad_shape(self) -> None:
        src_no_pos = self._build_graph(self.root / "no_pos.onnx", include_pos=False)
        with self.assertRaisesRegex(ValueError, "position embedding"):
            _run_cli(cfm_cond_safetensors, src_no_pos, self.root / "o1.safetensors")

        src_bad_pw = self._build_graph(self.root / "bad_pw.onnx", bad_pw1_shape=True)
        with self.assertRaisesRegex(ValueError, "unexpected pwconv shapes"):
            _run_cli(cfm_cond_safetensors, src_bad_pw, self.root / "o2.safetensors")


class CfmStepExtractorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_cfm_step_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_graph(self, path: Path, *, blocks: int, ffn: int, bad_dtype: bool = False) -> Path:
        inits = []
        nodes = []

        def add_fp16(name: str, arr: np.ndarray) -> None:
            inits.append(numpy_helper.from_array(arr, name=name))

        def add_matmul(node_name: str, init_name: str, shape: tuple[int, ...], bias_name: str | None = None) -> None:
            add_fp16(init_name, np.zeros(shape, dtype=np.float16))
            cast_out = init_name + "_f32"
            nodes.append(helper.make_node("Cast", [init_name], [cast_out], to=TensorProto.FLOAT))
            out = node_name + "_out"
            nodes.append(helper.make_node("MatMul", ["x", cast_out], [out], name=node_name))
            if bias_name is not None:
                nodes.append(helper.make_node("Add", [out, bias_name], [node_name + "_add"], name=node_name + "_add"))
            else:
                nodes.append(helper.make_node("Identity", [out], [node_name + "_used"], name=node_name + "_used"))

        nodes.append(_const_node("c_tf", "/time_embed/time_embed/Constant_2_output_0",
                                 np.linspace(1.0, 0.01, 128, dtype=np.float32).reshape(1, 128)))
        nodes.append(_const_node("c_rf", "/Constant_8_output_0",
                                 np.linspace(1.0, 0.1, 32, dtype=np.float32)))
        nodes.append(helper.make_node("Mul", ["/time_embed/time_embed/Constant_2_output_0", "x"], ["tf_used"], name="/TfUse"))
        nodes.append(helper.make_node("Mul", ["/Constant_8_output_0", "x"], ["rf_used"], name="/RfUse"))

        w_dtype = np.int32 if bad_dtype else np.float16
        add_fp16("dit.time_embed.time_mlp.0.weight__fp16", np.zeros((1024, 256), dtype=w_dtype))
        add_fp16("dit.time_embed.time_mlp.0.bias__fp16", np.zeros((1024,), dtype=np.float16))
        add_fp16("dit.time_embed.time_mlp.2.weight__fp16", np.zeros((1024, 1024), dtype=np.float16))
        add_fp16("dit.time_embed.time_mlp.2.bias__fp16", np.zeros((1024,), dtype=np.float16))

        # Populate first 100 columns with known values to verify slicing and transpose.
        proj = np.zeros((1024, 712), dtype=np.float16)
        proj[3, 7] = np.float16(2.5)
        add_fp16("dit.input_embed.proj.weight__fp16", proj)

        for idx in (0, 2):
            add_fp16(f"dit.input_embed.conv_pos_embed.conv1d.{idx}.weight__fp16", np.zeros((1024, 64, 31), dtype=np.float16))
            add_fp16(f"dit.input_embed.conv_pos_embed.conv1d.{idx}.bias__fp16", np.zeros((1024,), dtype=np.float16))

        add_fp16("dit.norm_out.linear.weight__fp16", np.zeros((2048, 1024), dtype=np.float16))
        add_fp16("dit.norm_out.linear.bias__fp16", np.zeros((2048,), dtype=np.float16))
        add_fp16("dit.proj_out.bias__fp16", np.zeros((100,), dtype=np.float16))
        add_matmul("/proj_out/MatMul", "onnx::MatMul_proj_out", (1024, 100), "dit.proj_out.bias__fp16")

        for n in range(blocks):
            base = f"transformer_blocks.{n}"
            add_fp16(f"dit.{base}.attn_norm.linear.weight__fp16", np.zeros((6144, 1024), dtype=np.float16))
            add_fp16(f"dit.{base}.attn_norm.linear.bias__fp16", np.zeros((6144,), dtype=np.float16))
            for p in ("to_q", "to_k", "to_v"):
                add_matmul(f"/{base}/attn/{p}/MatMul", f"onnx::MatMul_{n}_{p}", (1024, 1024), f"dit.{base}.attn.{p}.bias__fp16")
                add_fp16(f"dit.{base}.attn.{p}.bias__fp16", np.zeros((1024,), dtype=np.float16))
            add_matmul(f"/{base}/attn/to_out.0/MatMul", f"onnx::MatMul_{n}_out", (1024, 1024), f"dit.{base}.attn.to_out.0.bias__fp16")
            add_fp16(f"dit.{base}.attn.to_out.0.bias__fp16", np.zeros((1024,), dtype=np.float16))
            add_matmul(f"/{base}/ff/ff/ff.0/ff.0.0/MatMul", f"onnx::MatMul_{n}_ff1", (1024, ffn), f"dit.{base}.ff.ff.0.0.bias__fp16")
            add_fp16(f"dit.{base}.ff.ff.0.0.bias__fp16", np.zeros((ffn,), dtype=np.float16))
            add_matmul(f"/{base}/ff/ff/ff.2/MatMul", f"onnx::MatMul_{n}_ff2", (ffn, 1024), f"dit.{base}.ff.ff.2.bias__fp16")
            add_fp16(f"dit.{base}.ff.ff.2.bias__fp16", np.zeros((1024,), dtype=np.float16))

        return _save_onnx(path, nodes, inits)

    def test_valid_extraction_and_contract_constants(self) -> None:
        self.assertEqual(cfm_step_safetensors.BLOCKS, 22)
        self.assertEqual(cfm_step_safetensors.FFN, 2048)
        self.assertEqual(cfm_step_safetensors.MEL, 100)

        with mock.patch.multiple(cfm_step_safetensors, BLOCKS=1, FFN=8):
            src = self._build_graph(self.root / "cfm_step.onnx", blocks=1, ffn=8)
            out = self.root / "cfm_step.safetensors"
            self.assertEqual(_run_cli(cfm_step_safetensors, src, out), 0)

            loaded = st_load_file(str(out))
            self.assertEqual(len(loaded), 15 + 14)
            self.assertEqual(loaded["input_embed.proj.weight"].shape, (100, 1024))
            self.assertAlmostEqual(float(loaded["input_embed.proj.weight"][7, 3]), 2.5, places=4)
            self.assertEqual(loaded["time_freq"].shape, (128,))
            self.assertEqual(loaded["rope_freq"].shape, (32,))
            meta = _read_metadata(out)
            self.assertEqual(meta["schema"], "astratts-cfm-step-inference-v1")
            self.assertEqual(meta["component"], "cfm_step")

    def test_rejects_non_float_initializer(self) -> None:
        with mock.patch.multiple(cfm_step_safetensors, BLOCKS=1, FFN=8):
            src = self._build_graph(self.root / "cfm_step_bad.onnx", blocks=1, ffn=8, bad_dtype=True)
            with self.assertRaisesRegex(ValueError, "expected FP16/FP32"):
                _run_cli(cfm_step_safetensors, src, self.root / "bad.safetensors")


class BertExtractorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_bert_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_graph(
        self,
        path: Path,
        *,
        prefix: str,
        node_prefix: str,
        dtype,
        hidden: int,
        ffn: int,
        vocab: int,
        max_pos: int,
        token_types: int,
        extra_unused: bool = False,
    ) -> Path:
        inits = []
        nodes = []

        def add_init(name: str, shape: tuple[int, ...]) -> None:
            inits.append(numpy_helper.from_array(np.zeros(shape, dtype=dtype), name=name))

        def add_mm(subpath: str, shape: tuple[int, ...]) -> None:
            w_name = f"onnx::MatMul_{subpath}"
            add_init(w_name, shape)
            nodes.append(helper.make_node("MatMul", ["x", w_name], [f"out_{subpath}"], name=f"{node_prefix}{subpath}/MatMul"))

        add_init(f"{prefix}embeddings.word_embeddings.weight", (vocab, hidden))
        add_init(f"{prefix}embeddings.position_embeddings.weight", (max_pos, hidden))
        add_init(f"{prefix}embeddings.token_type_embeddings.weight", (token_types, hidden))
        add_init(f"{prefix}embeddings.LayerNorm.weight", (hidden,))
        add_init(f"{prefix}embeddings.LayerNorm.bias", (hidden,))

        for n in range(bert_safetensors.LAYERS):
            for p in ("query", "key", "value"):
                add_mm(f"encoder/layer/{n}/attention/self/{p}", (hidden, hidden))
                add_init(f"{prefix}encoder.layer.{n}.attention.self.{p}.bias", (hidden,))
            add_mm(f"encoder/layer/{n}/attention/output/dense", (hidden, hidden))
            add_init(f"{prefix}encoder.layer.{n}.attention.output.dense.bias", (hidden,))
            add_init(f"{prefix}encoder.layer.{n}.attention.output.LayerNorm.weight", (hidden,))
            add_init(f"{prefix}encoder.layer.{n}.attention.output.LayerNorm.bias", (hidden,))
            add_mm(f"encoder/layer/{n}/intermediate/dense", (hidden, ffn))
            add_init(f"{prefix}encoder.layer.{n}.intermediate.dense.bias", (ffn,))
            add_mm(f"encoder/layer/{n}/output/dense", (ffn, hidden))
            add_init(f"{prefix}encoder.layer.{n}.output.dense.bias", (hidden,))
            add_init(f"{prefix}encoder.layer.{n}.output.LayerNorm.weight", (hidden,))
            add_init(f"{prefix}encoder.layer.{n}.output.LayerNorm.bias", (hidden,))

        if extra_unused:
            add_init("unused_weight", (hidden,))
        return _save_onnx(path, nodes, inits)

    def test_valid_roberta_and_bert_prefixes(self) -> None:
        self.assertEqual(bert_safetensors.LAYERS, 22)
        self.assertEqual(bert_safetensors.HIDDEN, 1024)
        self.assertEqual(bert_safetensors.FFN, 4096)
        self.assertEqual(bert_safetensors.VOCAB, 21128)

        with mock.patch.multiple(bert_safetensors, HIDDEN=4, FFN=8, VOCAB=16, MAX_POSITIONS=8, TOKEN_TYPES=2):
            for tag, prefix, node_prefix, dtype in (
                ("roberta", "bert_model.bert.", "/bert_model/bert/", np.float16),
                ("bert", "bert.bert.", "/bert/bert/", np.float32),
            ):
                src = self._build_graph(
                    self.root / f"{tag}.onnx",
                    prefix=prefix,
                    node_prefix=node_prefix,
                    dtype=dtype,
                    hidden=4,
                    ffn=8,
                    vocab=16,
                    max_pos=8,
                    token_types=2,
                )
                out = self.root / f"{tag}.safetensors"
                self.assertEqual(_run_cli(bert_safetensors, src, out), 0)
                loaded = st_load_file(str(out))
                self.assertEqual(len(loaded), 357)
                self.assertEqual(loaded["embeddings.word_embeddings.weight"].dtype, np.float32)
                meta = _read_metadata(out)
                self.assertEqual(meta["schema"], "astratts-bert-inference-v1")
                self.assertEqual(meta["component"], "bert")

    def test_rejects_unused_initializer_and_bad_node_name(self) -> None:
        with self.assertRaises(ValueError):
            bert_safetensors.canonical_matmul("/unexpected/MatMul")

        with mock.patch.multiple(bert_safetensors, HIDDEN=4, FFN=8, VOCAB=16, MAX_POSITIONS=8, TOKEN_TYPES=2):
            src = self._build_graph(
                self.root / "bert_unused.onnx",
                prefix="bert.bert.",
                node_prefix="/bert/bert/",
                dtype=np.float32,
                hidden=4,
                ffn=8,
                vocab=16,
                max_pos=8,
                token_types=2,
                extra_unused=True,
            )
            with self.assertRaisesRegex(ValueError, "unused initializers"):
                _run_cli(bert_safetensors, src, self.root / "bad.safetensors")


class GptEncoderExtractorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_gpt_enc_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_graph(
        self,
        path: Path,
        *,
        hidden: int,
        ffn: int,
        vocab: int,
        max_pos: int,
        include_pos: bool = True,
        dtype=np.float32,
        wrap_cast: bool = False,
        fp16_suffix_named: bool = False,
        bad_dtype_target: str | None = None,
        non_finite_target: str | None = None,
    ) -> Path:
        inits = []
        nodes = []

        def add_init(name: str, shape: tuple[int, ...], *, fill_value: float = 0.0) -> None:
            t_dtype = dtype
            if bad_dtype_target == "named_int64" and name == "t2s_model.model.bert_proj.bias":
                t_dtype = np.int64
            elif bad_dtype_target == "named_float64" and name == "t2s_model.model.bert_proj.bias":
                t_dtype = np.float64
            arr = np.full(shape, fill_value, dtype=t_dtype)
            if non_finite_target == "named" and name == "t2s_model.model.bert_proj.bias":
                arr = np.full(shape, np.inf, dtype=dtype)
            init_name = f"{name}__fp16" if (fp16_suffix_named and name == "t2s_model.model.bert_proj.bias") else name
            inits.append(numpy_helper.from_array(arr, name=init_name))
            if wrap_cast and init_name != name:
                nodes.append(helper.make_node("Cast", [init_name], [name], to=TensorProto.FLOAT))
            elif wrap_cast and name == "t2s_model.model.ar_text_position.alpha":
                nodes.append(helper.make_node("Cast", [init_name], [f"{init_name}_f32"], to=TensorProto.FLOAT))

        def add_mm(node_name: str, shape: tuple[int, ...]) -> None:
            w_name = f"onnx::MatMul_{node_name}"
            w_dtype = dtype
            if bad_dtype_target == "matmul_int64" and node_name == "/bert_proj/MatMul":
                w_dtype = np.int64
            elif bad_dtype_target == "matmul_float64" and node_name == "/bert_proj/MatMul":
                w_dtype = np.float64
            arr = np.full(shape, 1.5, dtype=w_dtype)
            if non_finite_target == "matmul" and node_name == "/bert_proj/MatMul":
                arr = np.full(shape, np.nan, dtype=dtype)
            inits.append(numpy_helper.from_array(arr, name=w_name))
            mm_in = w_name
            if wrap_cast:
                mm_in = f"{w_name}_f32"
                nodes.append(helper.make_node("Cast", [w_name], [mm_in], to=TensorProto.FLOAT))
            nodes.append(helper.make_node("MatMul", ["x", mm_in], [f"out_{node_name}"], name=node_name))

        if include_pos:
            nodes.append(_const_node("/ar_text_position/Constant_2", "pos_out", np.zeros((1, max_pos, hidden), dtype=np.float32)))

        add_init("t2s_model.model.ar_text_position.alpha", (1,), fill_value=0.5)
        add_init("t2s_model.model.ar_audio_position.alpha", (1,), fill_value=0.25)
        add_init("t2s_model.model.ar_text_embedding.word_embeddings.weight", (vocab, hidden))
        add_init("t2s_model.model.ar_audio_embedding.word_embeddings.weight", (vocab, hidden))
        add_mm("/bert_proj/MatMul", (1024, hidden))
        add_init("t2s_model.model.bert_proj.bias", (hidden,), fill_value=0.75)
        add_mm("/ar_predict_layer/MatMul", (hidden, vocab))

        for n in range(gpt_encoder_safetensors.LAYERS):
            base = f"t2s_model.model.h.layers.{n}"
            mm_base = 6 * n
            add_mm("/MatMul" if n == 0 else f"/MatMul_{mm_base}", (hidden, 3 * hidden))
            add_mm(f"/MatMul_{mm_base + 3}", (hidden, hidden))
            add_mm(f"/MatMul_{mm_base + 4}", (hidden, ffn))
            add_mm(f"/MatMul_{mm_base + 5}", (ffn, hidden))
            add_init(f"{base}.self_attn.in_proj_bias", (3 * hidden,))
            add_init(f"{base}.self_attn.out_proj.bias", (hidden,))
            add_init(f"{base}.linear1.bias", (ffn,))
            add_init(f"{base}.linear2.bias", (hidden,))
            add_init(f"{base}.norm1.weight", (hidden,))
            add_init(f"{base}.norm1.bias", (hidden,))
            add_init(f"{base}.norm2.weight", (hidden,))
            add_init(f"{base}.norm2.bias", (hidden,))

        return _save_onnx(path, nodes, inits)

    def test_valid_and_missing_pos_table(self) -> None:
        self.assertEqual(gpt_encoder_safetensors.LAYERS, 24)
        self.assertEqual(gpt_encoder_safetensors.HIDDEN, 512)
        self.assertEqual(gpt_encoder_safetensors.FFN, 2048)

        with mock.patch.multiple(
            gpt_encoder_safetensors, HIDDEN=4, FFN=8, TEXT_VOCAB=8, AUDIO_VOCAB=8, PREDICT_VOCAB=8, MAX_POS=8
        ):
            src = self._build_graph(self.root / "gpt_enc.onnx", hidden=4, ffn=8, vocab=8, max_pos=8)
            out = self.root / "gpt_enc.safetensors"
            self.assertEqual(_run_cli(gpt_encoder_safetensors, src, out), 0)
            loaded = st_load_file(str(out))
            self.assertEqual(len(loaded), 296)
            self.assertEqual(loaded["position_table"].shape, (8, 4))
            meta = _read_metadata(out)
            self.assertEqual(meta["schema"], "astratts-gpt-encoder-inference-v1")
            self.assertEqual(meta["component"], "gpt_encoder")

            bad_src = self._build_graph(self.root / "gpt_enc_nopos.onnx", hidden=4, ffn=8, vocab=8, max_pos=8, include_pos=False)
            with self.assertRaisesRegex(ValueError, "position table"):
                _run_cli(gpt_encoder_safetensors, bad_src, self.root / "bad.safetensors")

    def test_accepts_fp16_cast_and_rejects_bad_dtypes_and_non_finite(self) -> None:
        with mock.patch.multiple(
            gpt_encoder_safetensors, HIDDEN=4, FFN=8, TEXT_VOCAB=8, AUDIO_VOCAB=8, PREDICT_VOCAB=8, MAX_POS=8
        ):
            src_fp16 = self._build_graph(
                self.root / "gpt_enc_fp16_cast.onnx",
                hidden=4,
                ffn=8,
                vocab=8,
                max_pos=8,
                dtype=np.float16,
                wrap_cast=True,
                fp16_suffix_named=True,
            )
            out_fp16 = self.root / "gpt_enc_fp16_cast.safetensors"
            self.assertEqual(_run_cli(gpt_encoder_safetensors, src_fp16, out_fp16), 0)
            loaded = st_load_file(str(out_fp16))
            self.assertEqual(len(loaded), 296)
            self.assertTrue(all(arr.dtype == np.float32 for arr in loaded.values()))
            np.testing.assert_allclose(loaded["bert_proj.weight"], 1.5, rtol=1e-5)
            np.testing.assert_allclose(loaded["bert_proj.bias"], 0.75, rtol=1e-5)

            for target in ("named_int64", "named_float64", "matmul_int64", "matmul_float64"):
                with self.subTest(bad_dtype=target):
                    bad = self._build_graph(
                        self.root / f"gpt_enc_bad_{target}.onnx",
                        hidden=4,
                        ffn=8,
                        vocab=8,
                        max_pos=8,
                        dtype=np.float16,
                        wrap_cast=True,
                        bad_dtype_target=target,
                    )
                    with self.assertRaisesRegex(ValueError, "expected FP16/FP32"):
                        _run_cli(gpt_encoder_safetensors, bad, self.root / f"bad_{target}.safetensors")

            for target in ("named", "matmul"):
                with self.subTest(non_finite=target):
                    bad = self._build_graph(
                        self.root / f"gpt_enc_nonfinite_{target}.onnx",
                        hidden=4,
                        ffn=8,
                        vocab=8,
                        max_pos=8,
                        dtype=np.float16,
                        wrap_cast=True,
                        non_finite_target=target,
                    )
                    with self.assertRaisesRegex(ValueError, "non-finite"):
                        _run_cli(gpt_encoder_safetensors, bad, self.root / f"bad_nf_{target}.safetensors")


class GptStepExtractorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_gpt_step_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_graph(
        self,
        path: Path,
        *,
        quantized: bool,
        hidden: int,
        ffn: int,
        vocab: int,
        max_pos: int,
        nonzero_zp: bool = False,
        dtype=np.float32,
        wrap_cast: bool = False,
        fp16_suffix_named: bool = False,
        bad_dtype_target: str | None = None,
        non_finite_target: str | None = None,
    ) -> Path:
        inits = []
        nodes = []
        bias_inputs: dict[str, str] = {}

        def add_f32(name: str, shape: tuple[int, ...]) -> None:
            t_dtype = dtype
            if bad_dtype_target == "named_int64" and name == "t2s_model.model.ar_audio_position.alpha":
                t_dtype = np.int64
            elif bad_dtype_target == "named_float64" and name == "t2s_model.model.ar_audio_position.alpha":
                t_dtype = np.float64
            arr = np.zeros(shape, dtype=t_dtype)
            if non_finite_target == "named" and name == "t2s_model.model.ar_audio_position.alpha":
                arr = np.full(shape, np.inf, dtype=dtype)
            init_name = f"{name}__fp16" if (fp16_suffix_named and name.endswith("in_proj_bias")) else name
            inits.append(numpy_helper.from_array(arr, name=init_name))
            if wrap_cast:
                cast_out = f"{init_name}_f32"
                nodes.append(helper.make_node("Cast", [init_name], [cast_out], to=TensorProto.FLOAT))
                bias_inputs[name] = cast_out
            else:
                bias_inputs[name] = init_name

        def add_weight(node_name: str, in_dim: int, out_dim: int, bias_name: str | None = None) -> None:
            base = f"w_{node_name}"
            out = f"o_{node_name}"
            if quantized:
                q = np.arange(in_dim * out_dim, dtype=np.int8).reshape(in_dim, out_dim)
                zp = np.ones((out_dim,), dtype=np.int8) if nonzero_zp else np.zeros((out_dim,), dtype=np.int8)
                inits.append(numpy_helper.from_array(q, name=base + "_quantized"))
                inits.append(numpy_helper.from_array(np.ones((out_dim,), dtype=np.float32), name=base + "_scale"))
                inits.append(numpy_helper.from_array(zp, name=base + "_zero_point"))
                nodes.append(helper.make_node("MatMulInteger", ["x", base + "_quantized"], [out], name=node_name))
            else:
                w_dtype = dtype
                if bad_dtype_target == "matmul_int64" and node_name == "/MatMul":
                    w_dtype = np.int64
                elif bad_dtype_target == "matmul_float64" and node_name == "/MatMul":
                    w_dtype = np.float64
                w = np.arange(in_dim * out_dim, dtype=w_dtype).reshape(in_dim, out_dim)
                if non_finite_target == "matmul" and node_name == "/MatMul":
                    w = np.full((in_dim, out_dim), np.nan, dtype=dtype)
                inits.append(numpy_helper.from_array(w, name=base))
                w_in = base
                if wrap_cast:
                    w_in = f"{base}_f32"
                    nodes.append(helper.make_node("Cast", [base], [w_in], to=TensorProto.FLOAT))
                nodes.append(helper.make_node("MatMul", ["x", w_in], [out], name=node_name))
            if bias_name is not None:
                nodes.append(helper.make_node("Add", [out, bias_inputs[bias_name]], [out + "_add"], name=node_name + "_add"))
            else:
                nodes.append(helper.make_node("Identity", [out], [out + "_used"], name=node_name + "_used"))

        pos_values = np.sin(np.linspace(0.0, 100.0 * np.pi, max_pos * hidden, dtype=np.float32)).reshape(1, max_pos, hidden)
        nodes.append(_const_node("c_pos", "/Constant_52_output_0", pos_values.astype(np.float32)))
        nodes.append(helper.make_node("Identity", ["/Constant_52_output_0"], ["pos_used"], name="/PosUse"))
        add_f32("t2s_model.model.ar_audio_position.alpha", (1,))
        add_f32("t2s_model.model.ar_audio_embedding.word_embeddings.weight", (vocab, hidden))

        for n in range(gpt_step_safetensors.LAYERS):
            base = f"t2s_model.model.h.layers.{n}"
            mm_base = 6 * n
            suffix = "_quant" if quantized else ""
            in_node = f"/MatMul{suffix}" if n == 0 else f"/MatMul_{mm_base}{suffix}"
            add_f32(f"{base}.self_attn.in_proj_bias", (3 * hidden,))
            add_f32(f"{base}.self_attn.out_proj.bias", (hidden,))
            add_f32(f"{base}.linear1.bias", (ffn,))
            add_f32(f"{base}.linear2.bias", (hidden,))
            add_f32(f"{base}.norm1.weight", (hidden,))
            add_f32(f"{base}.norm1.bias", (hidden,))
            add_f32(f"{base}.norm2.weight", (hidden,))
            add_f32(f"{base}.norm2.bias", (hidden,))
            add_weight(in_node, hidden, 3 * hidden, f"{base}.self_attn.in_proj_bias")
            add_weight(f"/MatMul_{mm_base + 3}{suffix}", hidden, hidden, f"{base}.self_attn.out_proj.bias")
            add_weight(f"/MatMul_{mm_base + 4}{suffix}", hidden, ffn, f"{base}.linear1.bias")
            add_weight(f"/MatMul_{mm_base + 5}{suffix}", ffn, hidden, f"{base}.linear2.bias")

        add_weight("/ar_predict_layer/MatMul_quant" if quantized else "/ar_predict_layer/MatMul", hidden, vocab, None)
        return _save_onnx(path, nodes, inits)

    def test_valid_quantized_and_dense_variants(self) -> None:
        self.assertEqual(gpt_step_safetensors.LAYERS, 24)
        self.assertEqual(gpt_step_safetensors.HIDDEN, 512)
        self.assertEqual(gpt_step_safetensors.FFN, 2048)

        with mock.patch.multiple(
            gpt_step_safetensors, HIDDEN=4, FFN=8, AUDIO_VOCAB=8, PREDICT_VOCAB=8, MAX_POS=8
        ):
            q_src = self._build_graph(self.root / "gpt_step_q.onnx", quantized=True, hidden=4, ffn=8, vocab=8, max_pos=8)
            q_out = self.root / "gpt_step_q.safetensors"
            self.assertEqual(_run_cli(gpt_step_safetensors, q_src, q_out), 0)
            q_loaded = st_load_file(str(q_out))
            self.assertEqual(len(q_loaded), 389)
            self.assertEqual(q_loaded["predict.weight"].dtype, np.int8)
            self.assertEqual(q_loaded["predict.weight"].shape, (8, 4))
            self.assertEqual(_read_metadata(q_out)["schema"], "astratts-gpt-step-inference-v1")

            f_src = self._build_graph(self.root / "gpt_step_f32.onnx", quantized=False, hidden=4, ffn=8, vocab=8, max_pos=8)
            f_out = self.root / "gpt_step_f32.safetensors"
            self.assertEqual(_run_cli(gpt_step_safetensors, f_src, f_out), 0)
            f_loaded = st_load_file(str(f_out))
            self.assertEqual(len(f_loaded), 292)
            self.assertEqual(f_loaded["predict.weight"].dtype, np.float32)
            self.assertEqual(f_loaded["predict.weight"].shape, (8, 4))
            self.assertEqual(_read_metadata(f_out)["schema"], "astratts-gpt-step-f32-inference-v1")

            bad_zp = self._build_graph(
                self.root / "gpt_step_badzp.onnx", quantized=True, hidden=4, ffn=8, vocab=8, max_pos=8, nonzero_zp=True
            )
            with self.assertRaisesRegex(ValueError, "symmetric"):
                _run_cli(gpt_step_safetensors, bad_zp, self.root / "bad.safetensors")

    def test_accepts_fp16_cast_and_rejects_bad_dtypes_and_non_finite(self) -> None:
        with mock.patch.multiple(
            gpt_step_safetensors, HIDDEN=4, FFN=8, AUDIO_VOCAB=8, PREDICT_VOCAB=8, MAX_POS=8
        ):
            dense_fp16 = self._build_graph(
                self.root / "gpt_step_dense_fp16_cast.onnx",
                quantized=False,
                hidden=4,
                ffn=8,
                vocab=8,
                max_pos=8,
                dtype=np.float16,
                wrap_cast=True,
                fp16_suffix_named=True,
            )
            dense_out = self.root / "gpt_step_dense_fp16_cast.safetensors"
            self.assertEqual(_run_cli(gpt_step_safetensors, dense_fp16, dense_out), 0)
            loaded = st_load_file(str(dense_out))
            self.assertEqual(len(loaded), 292)
            self.assertTrue(all(arr.dtype == np.float32 for arr in loaded.values()))
            self.assertEqual(loaded["predict.weight"].shape, (8, 4))
            expected_pred = np.arange(4 * 8, dtype=np.float16).reshape(4, 8).astype(np.float32).T
            np.testing.assert_array_equal(loaded["predict.weight"], expected_pred)

            quant_cast_bias = self._build_graph(
                self.root / "gpt_step_quant_fp16_bias.onnx",
                quantized=True,
                hidden=4,
                ffn=8,
                vocab=8,
                max_pos=8,
                dtype=np.float16,
                wrap_cast=True,
                fp16_suffix_named=True,
            )
            quant_out = self.root / "gpt_step_quant_fp16_bias.safetensors"
            self.assertEqual(_run_cli(gpt_step_safetensors, quant_cast_bias, quant_out), 0)
            q_loaded = st_load_file(str(quant_out))
            self.assertEqual(len(q_loaded), 389)
            self.assertEqual(q_loaded["predict.weight"].dtype, np.int8)
            self.assertEqual(q_loaded["layers.0.in_proj.bias"].dtype, np.float32)

            for target in ("named_int64", "named_float64", "matmul_int64", "matmul_float64"):
                with self.subTest(bad_dtype=target):
                    bad = self._build_graph(
                        self.root / f"gpt_step_bad_{target}.onnx",
                        quantized=False,
                        hidden=4,
                        ffn=8,
                        vocab=8,
                        max_pos=8,
                        dtype=np.float16,
                        wrap_cast=True,
                        bad_dtype_target=target,
                    )
                    with self.assertRaisesRegex(ValueError, "expected FP16/FP32"):
                        _run_cli(gpt_step_safetensors, bad, self.root / f"bad_{target}.safetensors")

            for target in ("named", "matmul"):
                with self.subTest(non_finite=target):
                    bad = self._build_graph(
                        self.root / f"gpt_step_nf_{target}.onnx",
                        quantized=False,
                        hidden=4,
                        ffn=8,
                        vocab=8,
                        max_pos=8,
                        dtype=np.float16,
                        wrap_cast=True,
                        non_finite_target=target,
                    )
                    with self.assertRaisesRegex(ValueError, "non-finite"):
                        _run_cli(gpt_step_safetensors, bad, self.root / f"bad_nf_{target}.safetensors")


class SslExtractorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_ssl_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_graph(self, path: Path, *, hidden: int, ffn: int, feat: int, include_norm_mul: bool = True) -> Path:
        inits = []
        nodes = []

        def add_init(name: str, shape: tuple[int, ...]) -> None:
            inits.append(numpy_helper.from_array(np.zeros(shape, dtype=np.float32), name=name))

        def add_mm(node_name: str, shape: tuple[int, ...]) -> None:
            w = f"onnx::MatMul_{node_name}"
            add_init(w, shape)
            nodes.append(helper.make_node("MatMul", ["x", w], [f"o_{node_name}"], name=node_name))

        for i, k in enumerate(ssl_safetensors.CONV_KERNELS):
            in_c = 1 if i == 0 else feat
            add_init(f"model.feature_extractor.conv_layers.{i}.conv.weight", (feat, in_c, k))

        if include_norm_mul:
            add_init("norm_mul_w", (feat, 1))
            nodes.append(helper.make_node("Mul", ["x", "norm_mul_w"], ["m_out"], name="/model/feature_extractor/conv_layers.0/layer_norm/Mul"))
        add_init("norm_add_b", (feat, 1))
        nodes.append(helper.make_node("Add", ["x", "norm_add_b"], ["a_out"], name="/model/feature_extractor/conv_layers.0/layer_norm/Add"))

        add_init("model.feature_projection.layer_norm.weight", (feat,))
        add_init("model.feature_projection.layer_norm.bias", (feat,))
        add_mm("/model/feature_projection/projection/MatMul", (feat, hidden))
        add_init("model.feature_projection.projection.bias", (hidden,))

        add_init("model.encoder.pos_conv_embed.conv.bias", (hidden,))
        add_init("model.encoder.pos_conv_embed.conv.parametrizations.weight.original0", (1, 1, 128))
        add_init("model.encoder.pos_conv_embed.conv.parametrizations.weight.original1", (hidden, hidden // ssl_safetensors.POS_GROUPS, 128))
        add_init("model.encoder.layer_norm.weight", (hidden,))
        add_init("model.encoder.layer_norm.bias", (hidden,))

        for n in range(ssl_safetensors.LAYERS):
            base = f"model.encoder.layers.{n}"
            for p in ("q_proj", "k_proj", "v_proj", "out_proj"):
                add_mm(f"/model/encoder/layers.{n}/attention/{p}/MatMul", (hidden, hidden))
                add_init(f"{base}.attention.{p}.bias", (hidden,))
            add_init(f"{base}.layer_norm.weight", (hidden,))
            add_init(f"{base}.layer_norm.bias", (hidden,))
            add_mm(f"/model/encoder/layers.{n}/feed_forward/intermediate_dense/MatMul", (hidden, ffn))
            add_init(f"{base}.feed_forward.intermediate_dense.bias", (ffn,))
            add_mm(f"/model/encoder/layers.{n}/feed_forward/output_dense/MatMul", (ffn, hidden))
            add_init(f"{base}.feed_forward.output_dense.bias", (hidden,))
            add_init(f"{base}.final_layer_norm.weight", (hidden,))
            add_init(f"{base}.final_layer_norm.bias", (hidden,))

        return _save_onnx(path, nodes, inits)

    def test_valid_and_missing_norm_affine(self) -> None:
        self.assertEqual(ssl_safetensors.LAYERS, 12)
        self.assertEqual(ssl_safetensors.HIDDEN, 768)
        self.assertEqual(ssl_safetensors.FFN, 3072)
        self.assertEqual(ssl_safetensors.FEAT, 512)

        with mock.patch.multiple(ssl_safetensors, HIDDEN=16, FFN=32, FEAT=8):
            src = self._build_graph(self.root / "ssl.onnx", hidden=16, ffn=32, feat=8)
            out = self.root / "ssl.safetensors"
            self.assertEqual(_run_cli(ssl_safetensors, src, out), 0)
            loaded = st_load_file(str(out))
            self.assertEqual(len(loaded), 210)
            self.assertEqual(loaded["feature_extractor.conv0.norm.weight"].shape, (8,))
            meta = _read_metadata(out)
            self.assertEqual(meta["schema"], "astratts-ssl-inference-v1")
            self.assertEqual(meta["component"], "ssl")

            bad = self._build_graph(self.root / "ssl_bad.onnx", hidden=16, ffn=32, feat=8, include_norm_mul=False)
            with self.assertRaisesRegex(ValueError, "layer_norm affine"):
                _run_cli(ssl_safetensors, bad, self.root / "bad.safetensors")


class SovitsExtractorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_sovits_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_graph(
        self,
        path: Path,
        *,
        zero_wn: bool = False,
        dtype=np.float32,
        wrap_cast: bool = False,
        fp16_suffix_named: bool = False,
        bad_dtype_target: str | None = None,
        non_finite_target: str | None = None,
    ) -> Path:
        H = sovits_safetensors.HIDDEN
        HD = sovits_safetensors.HEAD_DIM
        FFN = sovits_safetensors.FFN
        TV = sovits_safetensors.TEXT_VOCAB
        RSD = sovits_safetensors.REF_STYLE_DIM
        SV = sovits_safetensors.SV_DIM
        GIN = sovits_safetensors.GIN_CHANNELS
        FH = sovits_safetensors.FLOW_HIDDEN
        FK = sovits_safetensors.FLOW_KERNEL
        FL = sovits_safetensors.FLOW_LAYERS
        DEC = sovits_safetensors.DEC_CHANNELS

        inits = []
        nodes = []

        def add_named(short_name: str, shape: tuple[int, ...]) -> None:
            t_dtype = np.int64 if (bad_dtype_target == "named" and short_name == "enc_p.ssl_proj.bias") else dtype
            arr = np.zeros(shape, dtype=t_dtype)
            if non_finite_target == "named" and short_name == "enc_p.ssl_proj.bias":
                arr = np.full(shape, np.inf, dtype=dtype)
            suffix = "__fp16" if (fp16_suffix_named and short_name == "enc_p.ssl_proj.bias") else ""
            inits.append(numpy_helper.from_array(arr, name=f"vq_model.{short_name}{suffix}"))

        def add_wn(short_base: str, shape: tuple[int, int, int]) -> None:
            g_dtype = np.int64 if bad_dtype_target == "weight_g" else dtype
            v_dtype = np.float64 if bad_dtype_target == "weight_v" else dtype
            g = np.full((shape[0], 1, 1), 2, dtype=g_dtype)
            v = np.zeros(shape, dtype=v_dtype) if zero_wn else np.ones(shape, dtype=v_dtype)
            suffix = "__fp16" if fp16_suffix_named else ""
            inits.append(numpy_helper.from_array(g, name=f"vq_model.{short_base}.weight_g{suffix}"))
            inits.append(numpy_helper.from_array(v, name=f"vq_model.{short_base}.weight_v{suffix}"))

        matmul_shapes = {
            "/ref_enc/spectral/spectral.0/fc/MatMul": (704, 128),
            "/ref_enc/spectral/spectral.3/fc/MatMul": (128, 128),
            "/ref_enc/slf_attn/w_qs/MatMul": (128, 128),
            "/ref_enc/slf_attn/w_ks/MatMul": (128, 128),
            "/ref_enc/slf_attn/w_vs/MatMul": (128, 128),
            "/ref_enc/slf_attn/fc/MatMul": (128, 128),
            "/ref_enc/fc/fc/MatMul": (128, RSD),
            "/ge_to512/MatMul": (GIN, 512),
        }
        for idx, (node_name, shape) in enumerate(matmul_shapes.items()):
            w_name = f"onnx::MatMul_{idx}"
            w_dtype = np.int64 if (bad_dtype_target == "matmul" and idx == 0) else dtype
            arr = np.full(shape, 0.5, dtype=w_dtype)
            if non_finite_target == "matmul" and idx == 0:
                arr = np.full(shape, np.nan, dtype=dtype)
            inits.append(numpy_helper.from_array(arr, name=w_name))
            w_in = w_name
            if wrap_cast:
                w_in = f"{w_name}_f32"
                nodes.append(helper.make_node("Cast", [w_name], [w_in], to=TensorProto.FLOAT))
            nodes.append(helper.make_node("MatMul", ["x", w_in], [f"mm_out_{idx}"], name=node_name))

        prelu_dtype = np.float64 if bad_dtype_target == "prelu" else dtype
        prelu_arr = np.full((GIN, 1), 0.25, dtype=prelu_dtype)
        if non_finite_target == "prelu":
            prelu_arr = np.full((GIN, 1), np.inf, dtype=dtype)
        inits.append(numpy_helper.from_array(prelu_arr, name="onnx::PRelu_0"))
        prelu_in = "onnx::PRelu_0"
        if wrap_cast:
            prelu_in = "onnx::PRelu_0_f32"
            nodes.append(helper.make_node("Cast", ["onnx::PRelu_0"], [prelu_in], to=TensorProto.FLOAT))
        nodes.append(helper.make_node("PRelu", ["x", prelu_in], ["prelu_out"], name="/prelu/PRelu"))

        named_shapes = {
            "quantizer.vq.layers.0._codebook.embed": (1024, 768),
            "enc_p.ssl_proj.weight": (H, 768, 1),
            "enc_p.ssl_proj.bias": (H,),
            "enc_p.text_embedding.weight": (TV, H),
            "enc_p.proj.weight": (H * 2, H, 1),
            "enc_p.proj.bias": (H * 2,),
            "enc_p.mrte.c_pre.weight": (512, H, 1),
            "enc_p.mrte.c_pre.bias": (512,),
            "enc_p.mrte.text_pre.weight": (512, H, 1),
            "enc_p.mrte.text_pre.bias": (512,),
            "enc_p.mrte.c_post.weight": (H, 512, 1),
            "enc_p.mrte.c_post.bias": (H,),
            "enc_p.mrte.cross_attention.conv_q.weight": (512, 512, 1),
            "enc_p.mrte.cross_attention.conv_q.bias": (512,),
            "enc_p.mrte.cross_attention.conv_k.weight": (512, 512, 1),
            "enc_p.mrte.cross_attention.conv_k.bias": (512,),
            "enc_p.mrte.cross_attention.conv_v.weight": (512, 512, 1),
            "enc_p.mrte.cross_attention.conv_v.bias": (512,),
            "enc_p.mrte.cross_attention.conv_o.weight": (512, 512, 1),
            "enc_p.mrte.cross_attention.conv_o.bias": (512,),
            "ref_enc.spectral.0.fc.bias": (128,),
            "ref_enc.spectral.3.fc.bias": (128,),
            "ref_enc.temporal.0.conv1.conv.weight": (256, 128, 5),
            "ref_enc.temporal.0.conv1.conv.bias": (256,),
            "ref_enc.temporal.1.conv1.conv.weight": (256, 128, 5),
            "ref_enc.temporal.1.conv1.conv.bias": (256,),
            "ref_enc.slf_attn.w_qs.bias": (128,),
            "ref_enc.slf_attn.w_ks.bias": (128,),
            "ref_enc.slf_attn.w_vs.bias": (128,),
            "ref_enc.slf_attn.fc.bias": (128,),
            "ref_enc.fc.fc.bias": (RSD,),
            "sv_emb.weight": (GIN, SV),
            "sv_emb.bias": (GIN,),
            "ge_to512.bias": (512,),
            "dec.conv_pre.bias": (DEC,),
            "dec.cond.weight": (DEC, GIN, 1),
            "dec.cond.bias": (DEC,),
            "dec.conv_post.weight": (1, 24, 7),
        }
        for name, shape in named_shapes.items():
            add_named(name, shape)
        # Exercise weight_norm folding on dec.conv_pre.
        add_wn("dec.conv_pre", (DEC, H, 7))

        for i, _ in enumerate(sovits_safetensors.UPSAMPLE_RATES):
            in_c = DEC >> i
            out_c = DEC >> (i + 1)
            k = sovits_safetensors.UPSAMPLE_KERNELS[i]
            add_named(f"dec.ups.{i}.weight", (in_c, out_c, k))
            add_named(f"dec.ups.{i}.bias", (out_c,))
            for j in range(3):
                rk = sovits_safetensors.RESBLOCK_KERNELS[j]
                for grp in ("convs1", "convs2"):
                    for layer in range(3):
                        add_named(f"dec.resblocks.{i * 3 + j}.{grp}.{layer}.weight", (out_c, out_c, rk))
                        add_named(f"dec.resblocks.{i * 3 + j}.{grp}.{layer}.bias", (out_c,))

        for fi in range(sovits_safetensors.FLOW_COUNT):
            p = f"flow.flows.{fi * 2}"
            add_named(f"{p}.pre.weight", (FH, H // 2, 1))
            add_named(f"{p}.pre.bias", (FH,))
            add_named(f"{p}.post.weight", (H // 2, FH, 1))
            add_named(f"{p}.post.bias", (H // 2,))
            add_named(f"{p}.enc.cond_layer.weight", (FL * 2 * FH, GIN, 1))
            add_named(f"{p}.enc.cond_layer.bias", (FL * 2 * FH,))
            for layer in range(FL):
                add_named(f"{p}.enc.in_layers.{layer}.weight", (FH * 2, FH, FK))
                add_named(f"{p}.enc.in_layers.{layer}.bias", (FH * 2,))
                out_c = FH * 2 if layer < FL - 1 else FH
                add_named(f"{p}.enc.res_skip_layers.{layer}.weight", (out_c, FH, 1))
                add_named(f"{p}.enc.res_skip_layers.{layer}.bias", (out_c,))

        for i in range(sovits_safetensors.LAYERS):
            for prefix, layers in (("encoder_ssl", 3), ("encoder_text", 6), ("encoder2", 3)):
                if i >= layers:
                    continue
                p = f"enc_p.{prefix}"
                a = f"{p}.attn_layers.{i}"
                for q in ("conv_q", "conv_k", "conv_v", "conv_o"):
                    add_named(f"{a}.{q}.weight", (H, H, 1))
                    add_named(f"{a}.{q}.bias", (H,))
                add_named(f"{a}.emb_rel_k", (1, 9, HD))
                add_named(f"{a}.emb_rel_v", (1, 9, HD))
                add_named(f"{p}.ffn_layers.{i}.conv_1.weight", (FFN, H, 3))
                add_named(f"{p}.ffn_layers.{i}.conv_1.bias", (FFN,))
                add_named(f"{p}.ffn_layers.{i}.conv_2.weight", (H, FFN, 3))
                add_named(f"{p}.ffn_layers.{i}.conv_2.bias", (H,))
                for norm in ("norm_layers_1", "norm_layers_2"):
                    add_named(f"{p}.{norm}.{i}.gamma", (H,))
                    add_named(f"{p}.{norm}.{i}.beta", (H,))

        return _save_onnx(path, nodes, inits)

    def test_valid_weight_norm_folding_and_zero_norm_rejection(self) -> None:
        self.assertEqual(sovits_safetensors.LAYERS, 6)
        self.assertEqual(sovits_safetensors.HIDDEN, 192)
        self.assertEqual(sovits_safetensors.DEC_CHANNELS, 768)
        self.assertEqual(sovits_safetensors.SV_DIM, 20480)

        with mock.patch.multiple(
            sovits_safetensors,
            HIDDEN=4,
            HEAD_DIM=2,
            FFN=8,
            TEXT_VOCAB=8,
            REF_STYLE_DIM=8,
            SV_DIM=8,
            GIN_CHANNELS=4,
            FLOW_HIDDEN=4,
            DEC_CHANNELS=32,
        ):
            src = self._build_graph(self.root / "sovits.onnx")
            out = self.root / "sovits.safetensors"
            self.assertEqual(_run_cli(sovits_safetensors, src, out), 0)

            loaded = st_load_file(str(out))
            self.assertEqual(len(loaded), 543)
            # dec.conv_post.bias synthesized as zeros
            np.testing.assert_array_equal(loaded["dec.conv_post.bias"], np.zeros((1,), dtype=np.float32))
            # dec.conv_pre.weight folded from g=2, v=ones(32, 4, 7) -> 2 / sqrt(28)
            expected_val = 2.0 / np.sqrt(4 * 7)
            np.testing.assert_allclose(loaded["dec.conv_pre.weight"], expected_val, rtol=1e-5)
            meta = _read_metadata(out)
            self.assertEqual(meta["schema"], "astratts-sovits-v2-inference-v1")
            self.assertEqual(meta["component"], "sovits")
            self.assertEqual(meta["sampling_rate"], "32000")

            bad_wn = self._build_graph(self.root / "sovits_zero_wn.onnx", zero_wn=True)
            with self.assertRaisesRegex(ValueError, "zero weight_norm"):
                _run_cli(sovits_safetensors, bad_wn, self.root / "bad.safetensors")

    def test_accepts_fp16_and_rejects_non_float_initializers(self) -> None:
        with mock.patch.multiple(
            sovits_safetensors,
            HIDDEN=4,
            HEAD_DIM=2,
            FFN=8,
            TEXT_VOCAB=8,
            REF_STYLE_DIM=8,
            SV_DIM=8,
            GIN_CHANNELS=4,
            FLOW_HIDDEN=4,
            DEC_CHANNELS=32,
        ):
            src_fp16 = self._build_graph(self.root / "sovits_fp16.onnx", dtype=np.float16)
            out_fp16 = self.root / "sovits_fp16.safetensors"
            self.assertEqual(_run_cli(sovits_safetensors, src_fp16, out_fp16), 0)
            loaded = st_load_file(str(out_fp16))
            self.assertEqual(len(loaded), 543)
            self.assertTrue(all(arr.dtype == np.float32 for arr in loaded.values()))
            expected_val = 2.0 / np.sqrt(4 * 7)
            np.testing.assert_allclose(loaded["dec.conv_pre.weight"], expected_val, rtol=1e-3)

            for target in ("named", "matmul", "prelu", "weight_g", "weight_v"):
                with self.subTest(target=target):
                    bad = self._build_graph(self.root / f"sovits_bad_{target}.onnx", bad_dtype_target=target)
                    with self.assertRaisesRegex(ValueError, "expected FP16/FP32"):
                        _run_cli(sovits_safetensors, bad, self.root / f"bad_{target}.safetensors")

    def test_accepts_cast_wrapped_fp16_matmul_and_prelu(self) -> None:
        with mock.patch.multiple(
            sovits_safetensors,
            HIDDEN=4,
            HEAD_DIM=2,
            FFN=8,
            TEXT_VOCAB=8,
            REF_STYLE_DIM=8,
            SV_DIM=8,
            GIN_CHANNELS=4,
            FLOW_HIDDEN=4,
            DEC_CHANNELS=32,
        ):
            src = self._build_graph(
                self.root / "sovits_fp16_cast.onnx",
                dtype=np.float16,
                wrap_cast=True,
                fp16_suffix_named=True,
            )
            out = self.root / "sovits_fp16_cast.safetensors"
            self.assertEqual(_run_cli(sovits_safetensors, src, out), 0)
            loaded = st_load_file(str(out))
            self.assertEqual(len(loaded), 543)
            self.assertTrue(all(arr.dtype == np.float32 for arr in loaded.values()))
            np.testing.assert_allclose(loaded["ref_enc.spectral.0.fc.weight"], 0.5, rtol=1e-5)
            np.testing.assert_allclose(loaded["prelu.weight"], 0.25, rtol=1e-5)
            expected_val = 2.0 / np.sqrt(4 * 7)
            np.testing.assert_allclose(loaded["dec.conv_pre.weight"], expected_val, rtol=1e-3)

            for target in ("matmul", "prelu"):
                with self.subTest(bad_cast_dtype=target):
                    bad = self._build_graph(
                        self.root / f"sovits_cast_bad_{target}.onnx",
                        dtype=np.float16,
                        wrap_cast=True,
                        bad_dtype_target=target,
                    )
                    with self.assertRaisesRegex(ValueError, "expected FP16/FP32"):
                        _run_cli(sovits_safetensors, bad, self.root / f"bad_cast_{target}.safetensors")

            for target in ("named", "matmul", "prelu"):
                with self.subTest(non_finite=target):
                    bad = self._build_graph(
                        self.root / f"sovits_nf_{target}.onnx",
                        dtype=np.float16,
                        wrap_cast=True,
                        non_finite_target=target,
                    )
                    with self.assertRaisesRegex(ValueError, "non-finite"):
                        _run_cli(sovits_safetensors, bad, self.root / f"bad_nf_{target}.safetensors")


class V5EncpExtractorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_v5_encp_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_graph(
        self,
        path: Path,
        *,
        drop_key: str | None = None,
        bad_dtype_path: str | None = None,
        dup_conv_mode: str = "same_init",
    ) -> Path:
        inits = []
        nodes = []

        def add_array(name: str, arr: np.ndarray) -> None:
            inits.append(numpy_helper.from_array(arr, name=name))

        def add_fp16(name: str, shape: tuple[int, ...], *, dtype=np.float16, fill_value: float = 0.0) -> None:
            add_array(name, np.full(shape, fill_value, dtype=dtype))

        def add_cast_anon(anon_name: str, shape: tuple[int, ...], *, dtype=np.float16, fill_value: float = 0.0) -> str:
            add_fp16(anon_name, shape, dtype=dtype, fill_value=fill_value)
            cast_out = anon_name + "_f32"
            nodes.append(helper.make_node("Cast", [anon_name], [cast_out], to=TensorProto.FLOAT))
            return cast_out

        # Anonymous ref_enc MatMul weights.
        for idx, (node_name, dst) in enumerate(v5_encp_safetensors._REF_MATMUL_MAP.items()):
            if dst == drop_key:
                continue
            mm_dtype = np.float64 if (bad_dtype_path == "matmul" and idx == 0) else np.float16
            cast_out = add_cast_anon(f"onnx::MatMul_{idx}", v5_encp_safetensors._EXPECTED[dst], dtype=mm_dtype)
            nodes.append(helper.make_node("MatMul", ["x", cast_out], [f"rm_{idx}"], name=node_name))

        # Anonymous wns1.enc Conv weights (+ duplicate _1 alias to test deduplication).
        cond_out = add_cast_anon("onnx::Conv_cond", (8192, 512, 1))
        nodes.append(helper.make_node("Conv", ["x", cond_out], ["c_cond"], name="/enc/cond_layer/Conv"))
        for i in range(8):
            in_dtype = np.int32 if (bad_dtype_path == "conv" and i == 0) else np.float16
            in_fill = 0.5 if (i == 0 and dup_conv_mode != "same_init") else 0.0
            in_out = add_cast_anon(f"onnx::Conv_in_{i}", (1024, 512, 5), dtype=in_dtype, fill_value=in_fill)
            nodes.append(helper.make_node("Conv", ["x", in_out], [f"c_in_{i}"], name=f"/enc/in_layers.{i}/Conv"))
            if i == 0:
                if dup_conv_mode == "same_init":
                    dup_in = in_out
                elif dup_conv_mode == "distinct_matching":
                    dup_in = add_cast_anon("onnx::Conv_in_0_dup", (1024, 512, 5), fill_value=0.5)
                elif dup_conv_mode == "divergent_value":
                    dup_arr = np.full((1024, 512, 5), 0.5, dtype=np.float16)
                    dup_arr[0, 0, 0] = np.float16(1.0)
                    add_array("onnx::Conv_in_0_dup", dup_arr)
                    dup_in = "onnx::Conv_in_0_dup_f32"
                    nodes.append(helper.make_node("Cast", ["onnx::Conv_in_0_dup"], [dup_in], to=TensorProto.FLOAT))
                elif dup_conv_mode == "divergent_shape":
                    dup_in = add_cast_anon("onnx::Conv_in_0_dup", (1024, 512, 3), fill_value=0.5)
                elif dup_conv_mode == "non_finite":
                    dup_arr = np.full((1024, 512, 5), 0.5, dtype=np.float16)
                    dup_arr[0, 0, 0] = np.float16(np.nan)
                    add_array("onnx::Conv_in_0_dup", dup_arr)
                    dup_in = "onnx::Conv_in_0_dup_f32"
                    nodes.append(helper.make_node("Cast", ["onnx::Conv_in_0_dup"], [dup_in], to=TensorProto.FLOAT))
                else:
                    raise ValueError(f"unknown dup_conv_mode: {dup_conv_mode}")
                nodes.append(helper.make_node("Conv", ["x", dup_in], ["c_in_0_dup"], name="/enc/in_layers.0_1/Conv"))
            out_ch = 1024 if i < 7 else 512
            rs_out = add_cast_anon(f"onnx::Conv_rs_{i}", (out_ch, 512, 1))
            nodes.append(helper.make_node("Conv", ["x", rs_out], [f"c_rs_{i}"], name=f"/enc/res_skip_layers.{i}/Conv"))

        # Remaining named _EXPECTED tensors (excluding ref_enc MatMuls and wns1.enc.cond_layer.weight).
        skip_named = set(v5_encp_safetensors._REF_MATMUL_MAP.values()) | {"wns1.enc.cond_layer.weight"}
        for name, shape in v5_encp_safetensors._EXPECTED.items():
            if name in skip_named or name == drop_key:
                continue
            named_dtype = np.int64 if (bad_dtype_path == "named" and name == "bridge.0.weight") else np.float16
            add_fp16(f"{name}__fp16", shape, dtype=named_dtype)

        # wns1.enc biases.
        for i in range(8):
            add_fp16(f"wns1.enc.in_layers.{i}.bias__fp16", (1024,))
            out_ch = 1024 if i < 7 else 512
            add_fp16(f"wns1.enc.res_skip_layers.{i}.bias__fp16", (out_ch,))

        # Conformer layers: encoder_ssl (3), encoder_text (6), encoder2 (3).
        for prefix, layers in (("enc_p.encoder_ssl", 3), ("enc_p.encoder_text", 6), ("enc_p.encoder2", 3)):
            for i in range(layers):
                base = f"{prefix}.attn_layers.{i}"
                for suffix, shape in (
                    ("emb_rel_k", (1, 9, 96)),
                    ("emb_rel_v", (1, 9, 96)),
                    ("conv_q.weight", (192, 192, 1)),
                    ("conv_q.bias", (192,)),
                    ("conv_k.weight", (192, 192, 1)),
                    ("conv_k.bias", (192,)),
                    ("conv_v.weight", (192, 192, 1)),
                    ("conv_v.bias", (192,)),
                    ("conv_o.weight", (192, 192, 1)),
                    ("conv_o.bias", (192,)),
                ):
                    add_fp16(f"{base}.{suffix}__fp16", shape)
                for norm in ("norm_layers_1", "norm_layers_2"):
                    for suffix in ("gamma", "beta"):
                        add_fp16(f"{prefix}.{norm}.{i}.{suffix}__fp16", (192,))
                add_fp16(f"{prefix}.ffn_layers.{i}.conv_1.weight__fp16", (768, 192, 3))
                add_fp16(f"{prefix}.ffn_layers.{i}.conv_1.bias__fp16", (768,))
                add_fp16(f"{prefix}.ffn_layers.{i}.conv_2.weight__fp16", (192, 768, 3))
                add_fp16(f"{prefix}.ffn_layers.{i}.conv_2.bias__fp16", (192,))

        return _save_onnx(path, nodes, inits)

    def test_valid_extraction_and_missing_tensor_rejection(self) -> None:
        src = self._build_graph(self.root / "v5_encp.onnx")
        out = self.root / "v5_encp.safetensors"
        with contextlib.redirect_stdout(io.StringIO()):
            code = v5_encp_safetensors.main(["--source", str(src), "--output", str(out), "--force"])
        self.assertEqual(code, 0)

        meta = _read_metadata(out)
        self.assertEqual(meta["schema"], "astratts-v5-encp-inference-v1")
        self.assertEqual(meta["component"], "v5_encp")
        with safe_open(str(out), framework="numpy") as f:
            self.assertEqual(len(f.keys()), 292)

        bad_src = self._build_graph(self.root / "v5_encp_missing.onnx", drop_key="bridge.0.weight")
        with self.assertRaises(SystemExit):
            v5_encp_safetensors.convert(bad_src, self.root / "bad.safetensors", force=True)

    def test_rejects_non_float_initializers_across_all_paths(self) -> None:
        for bad_path in ("named", "matmul", "conv"):
            with self.subTest(path=bad_path):
                src = self._build_graph(self.root / f"v5_encp_bad_{bad_path}.onnx", bad_dtype_path=bad_path)
                with self.assertRaisesRegex(ValueError, "expected FP16/FP32"):
                    v5_encp_safetensors.convert(src, self.root / f"bad_{bad_path}.safetensors", force=True)

    def test_duplicate_conv_alias_validation(self) -> None:
        matching_src = self._build_graph(self.root / "v5_encp_dup_match.onnx", dup_conv_mode="distinct_matching")
        matching_out = self.root / "v5_encp_dup_match.safetensors"
        info = v5_encp_safetensors.convert(matching_src, matching_out, force=True)
        self.assertEqual(info["tensors"], 292)
        with safe_open(str(matching_out), framework="numpy") as f:
            np.testing.assert_array_equal(
                f.get_tensor("wns1.enc.in_layers.0.weight"),
                np.full((1024, 512, 5), 0.5, dtype=np.float32),
            )

        for mode, pattern in (
            ("divergent_value", "duplicate Conv alias"),
            ("divergent_shape", "duplicate Conv alias"),
            ("non_finite", "non-finite values"),
        ):
            with self.subTest(mode=mode):
                bad_src = self._build_graph(self.root / f"v5_encp_dup_{mode}.onnx", dup_conv_mode=mode)
                with self.assertRaisesRegex(ValueError, pattern):
                    v5_encp_safetensors.convert(bad_src, self.root / f"bad_{mode}.safetensors", force=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
