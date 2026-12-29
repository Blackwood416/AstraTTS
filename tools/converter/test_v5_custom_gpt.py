#!/usr/bin/env python3
"""Unit tests for V5 custom GPT checkpoint validation, injection, and CLI wiring."""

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
    import torch
    from onnx import TensorProto, helper, numpy_helper
    from safetensors import safe_open

    HAS_ML_DEPS = True
    _ML_DEPS_IMPORT_ERROR: ImportError | None = None
except ImportError as _exc:  # pragma: no cover - stdlib-only environment
    HAS_ML_DEPS = False
    _ML_DEPS_IMPORT_ERROR = _exc

if os.environ.get("ASTRATTS_REQUIRE_ML_DEPS") == "1" and not HAS_ML_DEPS:
    raise RuntimeError(
        f"ASTRATTS_REQUIRE_ML_DEPS=1 is set, but required ML dependencies are missing: {_ML_DEPS_IMPORT_ERROR}"
    ) from _ML_DEPS_IMPORT_ERROR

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


class _FakeArray:
    """Minimal 1D/2D float array stub so tests run without numpy/torch/onnx."""

    def __init__(self, data, dtype="float32"):
        if isinstance(data, _FakeArray):
            self._data = data._clone_data()
            self.dtype = dtype or data.dtype
        elif isinstance(data, list) and data and isinstance(data[0], list):
            self._data = [[float(x) for x in row] for row in data]
            self.dtype = dtype
        else:
            self._data = [float(x) for x in data]
            self.dtype = dtype

    def _clone_data(self):
        if self.ndim == 2:
            return [list(row) for row in self._data]
        return list(self._data)

    @property
    def ndim(self) -> int:
        return 2 if (self._data and isinstance(self._data[0], list)) else 1

    @property
    def shape(self) -> tuple[int, ...]:
        if self.ndim == 2:
            return (len(self._data), len(self._data[0]))
        return (len(self._data),)

    @property
    def T(self) -> "_FakeArray":
        if self.ndim != 2:
            return _FakeArray(self._clone_data(), self.dtype)
        rows, cols = self.shape
        return _FakeArray([[self._data[r][c] for r in range(rows)] for c in range(cols)], self.dtype)

    def astype(self, dtype, copy=False):
        return _FakeArray(self._clone_data(), dtype=str(dtype))

    def all(self) -> bool:
        if self.ndim == 2:
            return all(all(bool(x) for x in row) for row in self._data)
        return all(bool(x) for x in self._data)

    def to_list(self):
        return self._clone_data()


class _FakeTensor:
    def __init__(self, data, dtype: str = "float32"):
        self._arr = _FakeArray(data, dtype=dtype)
        self.dtype = dtype

    def detach(self):
        return self

    def cpu(self):
        return self

    def float(self):
        return _FakeTensor(self._arr.to_list(), dtype="float32")

    def numpy(self):
        if self.dtype in ("torch.bfloat16", "bfloat16"):
            raise TypeError("Got unsupported ScalarType BFloat16")
        return self._arr


class _FakeInit:
    def __init__(self, name: str, arr: _FakeArray, data_type: int = 1):
        self.name = name
        self.arr = _FakeArray(arr)
        self.dims = list(self.arr.shape)
        self.data_type = data_type

    def CopyFrom(self, other: "_FakeInit"):
        self.name = other.name
        self.arr = _FakeArray(other.arr)
        self.dims = list(other.dims)
        self.data_type = other.data_type


class _FakeNode:
    def __init__(self, op_type: str, name: str, inputs: list[str]):
        self.op_type = op_type
        self.name = name
        self.input = list(inputs)


class _FakeGraph:
    def __init__(self, initializers: list[_FakeInit], nodes: list[_FakeNode]):
        self.initializer = initializers
        self.node = nodes


class _FakeModel:
    def __init__(self, initializers: list[_FakeInit], nodes: list[_FakeNode]):
        self.graph = _FakeGraph(initializers, nodes)

    def to_json_bytes(self) -> bytes:
        payload = {
            "initializers": [
                {"name": i.name, "dims": i.dims, "data_type": i.data_type, "values": i.arr.to_list()}
                for i in self.graph.initializer
            ],
            "nodes": [
                {"op_type": n.op_type, "name": n.name, "input": n.input}
                for n in self.graph.node
            ],
        }
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    @classmethod
    def from_json_bytes(cls, raw: bytes) -> "_FakeModel":
        payload = json.loads(raw.decode("utf-8"))
        inits = [
            _FakeInit(i["name"], _FakeArray(i["values"]), data_type=i["data_type"])
            for i in payload["initializers"]
        ]
        nodes = [_FakeNode(n["op_type"], n["name"], n["input"]) for n in payload["nodes"]]
        return cls(inits, nodes)


def _make_fake_modules(ckpt_store: dict[str, object]):
    fake_np = types.ModuleType("numpy")
    fake_np.float32 = "float32"
    fake_np.asarray = lambda x: x if isinstance(x, _FakeArray) else _FakeArray(x)
    fake_np.ascontiguousarray = lambda x, dtype=None: _FakeArray(x, dtype=str(dtype or "float32"))

    def _isfinite(arr: _FakeArray):
        if arr.ndim == 2:
            return _FakeArray([[1.0 if math.isfinite(v) else 0.0 for v in row] for row in arr._data])
        return _FakeArray([1.0 if math.isfinite(v) else 0.0 for v in arr._data])

    fake_np.isfinite = _isfinite

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor

    def _torch_load(path_or_buf, map_location="cpu", weights_only=True):
        if isinstance(path_or_buf, (str, Path)):
            key = str(Path(path_or_buf).resolve())
            if key in ckpt_store:
                val = ckpt_store[key]
                if isinstance(val, Exception):
                    raise val
                return val
        raise RuntimeError(f"corrupt or unknown checkpoint: {path_or_buf}")

    fake_torch.load = _torch_load

    fake_onnx = types.ModuleType("onnx")
    fake_tp = types.SimpleNamespace(FLOAT=1, INT8=3, INT64=7, FLOAT16=10, DOUBLE=11, BFLOAT16=16)
    fake_nh = types.SimpleNamespace(
        from_array=lambda arr, name="": _FakeInit(name, arr, data_type=1),
        to_array=lambda init: init.arr,
    )
    fake_onnx.TensorProto = fake_tp
    fake_onnx.numpy_helper = fake_nh
    fake_onnx.load = lambda path, load_external_data=False: _FakeModel.from_json_bytes(Path(path).read_bytes())
    fake_onnx.save = lambda model, path: Path(path).write_bytes(model.to_json_bytes())

    return {
        "numpy": fake_np,
        "torch": fake_torch,
        "onnx": fake_onnx,
    }


def _make_symbol_table(count: int = 732) -> dict[str, int]:
    return {f"sym_{i}": i for i in range(count)}


def _build_synthetic_templates(tmpl_dir: Path, quantized_step: bool = False) -> tuple[Path, Path]:
    tmpl_dir.mkdir(parents=True, exist_ok=True)
    (tmpl_dir / "config.json").write_text(
        json.dumps({"symbol_to_id": _make_symbol_table(732)}),
        encoding="utf-8",
    )
    for name in ("bert.onnx", "ssl.onnx", "sv_emb.npy"):
        (tmpl_dir / name).write_bytes(f"template-{name}".encode("utf-8"))

    enc_model = _FakeModel(
        initializers=[
            _FakeInit("t2s_model.model.ar_text_position.alpha", _FakeArray([1.0])),
            _FakeInit("t2s_model.model.ar_audio_position.alpha", _FakeArray([1.0])),
            _FakeInit("t2s_model.model.ar_text_embedding.word_embeddings.weight", _FakeArray([[0.0, 0.0], [0.0, 0.0]])),
            _FakeInit("onnx::MatMul_bert", _FakeArray([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])),  # [3, 2]
            _FakeInit("onnx::MatMul_pred", _FakeArray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])),    # [2, 3]
            _FakeInit("onnx::MatMul_l0_in", _FakeArray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])),   # [2, 3]
            _FakeInit("t2s_model.model.h.layers.0.norm1.weight", _FakeArray([1.0, 1.0])),
        ],
        nodes=[
            _FakeNode("MatMul", "/bert_proj/MatMul", ["x", "onnx::MatMul_bert"]),
            _FakeNode("MatMul", "/ar_predict_layer/MatMul", ["x", "onnx::MatMul_pred"]),
            _FakeNode("MatMul", "/MatMul", ["x", "onnx::MatMul_l0_in"]),
        ],
    )
    enc_path = tmpl_dir / "gpt_encoder.onnx"
    enc_path.write_bytes(enc_model.to_json_bytes())

    if quantized_step:
        step_model = _FakeModel(
            initializers=[
                _FakeInit("t2s_model.model.ar_audio_position.alpha", _FakeArray([1.0])),
                _FakeInit("onnx::MatMul_pred_quantized", _FakeArray([[0.0, 0.0]]), data_type=3),
            ],
            nodes=[
                _FakeNode("MatMulInteger", "/ar_predict_layer/MatMul_quant", ["x", "onnx::MatMul_pred_quantized"]),
            ],
        )
    else:
        step_model = _FakeModel(
            initializers=[
                _FakeInit("t2s_model.model.ar_audio_position.alpha", _FakeArray([1.0])),
                _FakeInit("onnx::MatMul_pred", _FakeArray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])),   # [2, 3]
                _FakeInit("onnx::MatMul_l0_in", _FakeArray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])),  # [2, 3]
                _FakeInit("t2s_model.model.h.layers.0.norm1.weight", _FakeArray([1.0, 1.0])),
            ],
            nodes=[
                _FakeNode("MatMul", "/ar_predict_layer/MatMul", ["x", "onnx::MatMul_pred"]),
                _FakeNode("MatMul", "/MatMul", ["x", "onnx::MatMul_l0_in"]),
            ],
        )
    step_path = tmpl_dir / "gpt_step.onnx"
    step_path.write_bytes(step_model.to_json_bytes())
    return enc_path, step_path


def _make_valid_gpt_ckpt(symbol_to_id: dict[str, int] | None = None) -> dict:
    # PyTorch Linear weights are [out, in], so they should transpose to [in, out] in ONNX MatMul.
    weights = {
        "model.ar_text_position.alpha": _FakeTensor([2.5]),
        "model.ar_audio_position.alpha": _FakeTensor([3.5]),
        "model.ar_text_embedding.word_embeddings.weight": _FakeTensor([[1.0, 2.0], [3.0, 4.0]]),
        "model.bert_proj.weight": _FakeTensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),          # [2, 3] -> ONNX [3, 2]
        "model.ar_predict_layer.weight": _FakeTensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),  # [3, 2] -> ONNX [2, 3]
        "model.h.layers.0.self_attn.in_proj_weight": _FakeTensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]),  # [3, 2] -> [2, 3]
        "model.h.layers.0.norm1.weight": _FakeTensor([1.5, 2.5]),
    }
    ckpt: dict[str, object] = {"weight": weights}
    if symbol_to_id is not None:
        ckpt["symbol_to_id"] = symbol_to_id
    return ckpt


class V5CustomGptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_prepare_custom_gpt_injects_named_and_transposed_matmul_weights(self) -> None:
        tmpl_dir = self.root / "templates"
        enc_tmpl, step_tmpl = _build_synthetic_templates(tmpl_dir)
        gpt_file = self.root / "custom_gpt.ckpt"
        gpt_file.write_bytes(b"PK-fake-gpt-checkpoint")

        store = {str(gpt_file.resolve()): _make_valid_gpt_ckpt(_make_symbol_table(732))}
        with mock.patch.dict(sys.modules, _make_fake_modules(store)):
            prepared = v5_export.prepare_custom_gpt(
                gpt_path=str(gpt_file),
                templates_dir=str(tmpl_dir),
                sovits_ckpt={"symbol_to_id": _make_symbol_table(732)},
            )

        self.assertEqual(prepared["encoder_stats"]["matched"], 7)
        self.assertEqual(prepared["encoder_stats"]["total"], 7)
        self.assertEqual(prepared["step_stats"]["matched"], 4)
        self.assertEqual(prepared["step_stats"]["total"], 4)

        enc_bytes = prepared["encoder_model"].to_json_bytes()
        step_bytes = prepared["step_model"].to_json_bytes()
        self.assertNotEqual(hashlib.sha256(enc_bytes).hexdigest(), hashlib.sha256(enc_tmpl.read_bytes()).hexdigest())
        self.assertNotEqual(hashlib.sha256(step_bytes).hexdigest(), hashlib.sha256(step_tmpl.read_bytes()).hexdigest())

        # Verify transpose: PyTorch bert_proj.weight [2, 3] -> ONNX [3, 2]
        enc_inits = {i.name: i.arr.to_list() for i in prepared["encoder_model"].graph.initializer}
        self.assertEqual(enc_inits["onnx::MatMul_bert"], [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])
        self.assertEqual(enc_inits["t2s_model.model.ar_text_position.alpha"], [2.5])

        step_inits = {i.name: i.arr.to_list() for i in prepared["step_model"].graph.initializer}
        self.assertEqual(step_inits["onnx::MatMul_pred"], [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])
        self.assertEqual(step_inits["t2s_model.model.ar_audio_position.alpha"], [3.5])

    def test_prepare_custom_gpt_rejects_unsupported_quantized_ops_and_quantized_encoder(self) -> None:
        gpt_file = self.root / "custom_gpt.ckpt"
        gpt_file.write_bytes(b"PK-fake-gpt-checkpoint")
        store = {str(gpt_file.resolve()): _make_valid_gpt_ckpt()}

        # 1. QLinearMatMul in gpt_step.onnx must be rejected
        tmpl_qlinear = self.root / "templates_qlinear"
        _, step_path = _build_synthetic_templates(tmpl_qlinear)
        step_model = _FakeModel(
            initializers=[
                _FakeInit("t2s_model.model.ar_audio_position.alpha", _FakeArray([1.0])),
                _FakeInit("onnx::MatMul_pred_quantized", _FakeArray([[0.0, 0.0]]), data_type=3),
            ],
            nodes=[
                _FakeNode("QLinearMatMul", "/ar_predict_layer/QLinearMatMul", ["x", "x_s", "x_zp", "onnx::MatMul_pred_quantized"]),
            ],
        )
        step_path.write_bytes(step_model.to_json_bytes())
        with mock.patch.dict(sys.modules, _make_fake_modules(store)):
            with self.assertRaisesRegex(ValueError, "QLinearMatMul"):
                v5_export.prepare_custom_gpt(str(gpt_file), str(tmpl_qlinear))

        # 2. DynamicQuantizeLinear without MatMulInteger in gpt_step.onnx must be rejected
        tmpl_dql = self.root / "templates_dql_only"
        _, step_path = _build_synthetic_templates(tmpl_dql)
        dql_model = _FakeModel(
            initializers=[
                _FakeInit("t2s_model.model.ar_audio_position.alpha", _FakeArray([1.0])),
            ],
            nodes=[
                _FakeNode("DynamicQuantizeLinear", "/DynamicQuantizeLinear_0", ["x"]),
            ],
        )
        step_path.write_bytes(dql_model.to_json_bytes())
        with mock.patch.dict(sys.modules, _make_fake_modules(store)):
            with self.assertRaisesRegex(ValueError, "MatMulInteger"):
                v5_export.prepare_custom_gpt(str(gpt_file), str(tmpl_dql))

        # 3. Quantized gpt_encoder.onnx must still be rejected
        tmpl_qenc = self.root / "templates_qenc"
        enc_path, _ = _build_synthetic_templates(tmpl_qenc)
        qenc_model = _FakeModel(
            initializers=[
                _FakeInit("t2s_model.model.ar_text_position.alpha", _FakeArray([1.0])),
                _FakeInit("onnx::MatMul_pred_quantized", _FakeArray([[0.0, 0.0]]), data_type=3),
            ],
            nodes=[
                _FakeNode("MatMulInteger", "/ar_predict_layer/MatMul_quant", ["x", "onnx::MatMul_pred_quantized"]),
            ],
        )
        enc_path.write_bytes(qenc_model.to_json_bytes())
        with mock.patch.dict(sys.modules, _make_fake_modules(store)):
            with self.assertRaisesRegex(ValueError, "INT8"):
                v5_export.prepare_custom_gpt(str(gpt_file), str(tmpl_qenc))

    def test_prepare_custom_gpt_rejects_mismatched_symbol_to_id(self) -> None:
        tmpl_dir = self.root / "templates_sym"
        _build_synthetic_templates(tmpl_dir)
        gpt_file = self.root / "bad_sym.ckpt"
        gpt_file.write_bytes(b"PK-fake-gpt-checkpoint")

        # 1. Wrong length (512 != 732)
        store = {str(gpt_file.resolve()): _make_valid_gpt_ckpt(_make_symbol_table(512))}
        with mock.patch.dict(sys.modules, _make_fake_modules(store)):
            with self.assertRaisesRegex(ValueError, "732"):
                v5_export.prepare_custom_gpt(str(gpt_file), str(tmpl_dir))

        # 2. Same length (732) but different mapping from template config.json
        altered = _make_symbol_table(732)
        altered["sym_0"] = 999
        store = {str(gpt_file.resolve()): _make_valid_gpt_ckpt(altered)}
        with mock.patch.dict(sys.modules, _make_fake_modules(store)):
            with self.assertRaisesRegex(ValueError, "symbol_to_id"):
                v5_export.prepare_custom_gpt(str(gpt_file), str(tmpl_dir))

    def test_prepare_custom_gpt_rejects_shape_mismatch_low_match_and_nan(self) -> None:
        tmpl_dir = self.root / "templates_err"
        _build_synthetic_templates(tmpl_dir)
        gpt_file = self.root / "bad.ckpt"
        gpt_file.write_bytes(b"PK-fake-gpt-checkpoint")

        # 1. Shape mismatch on text embedding
        bad_shape = _make_valid_gpt_ckpt()
        bad_shape["weight"]["model.ar_text_embedding.word_embeddings.weight"] = _FakeTensor([[1.0, 2.0]])
        with mock.patch.dict(sys.modules, _make_fake_modules({str(gpt_file.resolve()): bad_shape})):
            with self.assertRaisesRegex(ValueError, "形状不匹配"):
                v5_export.prepare_custom_gpt(str(gpt_file), str(tmpl_dir))

        # 2. Low match ratio (unrelated checkpoint keys)
        wrong_ckpt = {"weight": {"unrelated.layer.weight": _FakeTensor([1.0])}}
        with mock.patch.dict(sys.modules, _make_fake_modules({str(gpt_file.resolve()): wrong_ckpt})):
            with self.assertRaisesRegex(ValueError, "匹配率过低"):
                v5_export.prepare_custom_gpt(str(gpt_file), str(tmpl_dir))

        # 3. NaN weight
        nan_ckpt = _make_valid_gpt_ckpt()
        nan_ckpt["weight"]["model.ar_text_position.alpha"] = _FakeTensor([float("nan")])
        with mock.patch.dict(sys.modules, _make_fake_modules({str(gpt_file.resolve()): nan_ckpt})):
            with self.assertRaisesRegex(ValueError, "NaN/Inf"):
                v5_export.prepare_custom_gpt(str(gpt_file), str(tmpl_dir))

    def test_export_v5_fails_fast_on_corrupt_gpt_without_copying_templates(self) -> None:
        tmpl_dir = self.root / "templates_failfast"
        _build_synthetic_templates(tmpl_dir)
        out_dir = self.root / "out_failfast"
        corrupt_gpt = self.root / "corrupt.ckpt"
        corrupt_gpt.write_bytes(b"PK-corrupt")
        sovits = self.root / "s2Gv5turbo.pth"
        vocoder = self.root / "vocoder.pth"
        sovits.write_bytes(b"sovits")
        vocoder.write_bytes(b"vocoder")

        store = {str(corrupt_gpt.resolve()): RuntimeError("corrupt pickle")}
        with mock.patch.dict(sys.modules, _make_fake_modules(store)):
            with mock.patch.object(v5_export, "bootstrap_upstream") as boot_mock:
                with self.assertRaisesRegex(RuntimeError, "corrupt pickle"):
                    v5_export.export_v5(
                        sovits_path=str(sovits),
                        vocoder_path=str(vocoder),
                        out_dir=str(out_dir),
                        model_version="v5turbo",
                        templates_dir=str(tmpl_dir),
                        gpt_path=str(corrupt_gpt),
                    )
                boot_mock.assert_not_called()

        self.assertFalse((out_dir / "gpt_encoder.onnx").exists())
        self.assertFalse((out_dir / "gpt_step.onnx").exists())

    def test_write_config_records_custom_and_shared_gpt_source(self) -> None:
        out_dir = self.root / "cfg_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        sovits = self.root / "s2Gv5turbo.pth"
        vocoder = self.root / "vocoder.pth"
        gpt = self.root / "my_char.ckpt"
        sovits.write_bytes(b"sovits-bytes")
        vocoder.write_bytes(b"vocoder-bytes")
        gpt.write_bytes(b"custom-gpt-bytes")

        cfg_custom = v5_export.write_config(
            out_dir, {}, {}, "v5turbo", str(sovits), str(vocoder), {}, precision="fp16-weights", gpt_path=str(gpt)
        )
        w_custom = cfg_custom["export_options"]["weights"]
        self.assertEqual(w_custom["gpt_source"], "custom")
        self.assertEqual(w_custom["gpt"], "my_char.ckpt")
        self.assertEqual(w_custom["gpt_sha256"], hashlib.sha256(b"custom-gpt-bytes").hexdigest())

        cfg_shared = v5_export.write_config(
            out_dir, {}, {}, "v5turbo", str(sovits), str(vocoder), {}, precision="fp16-weights", gpt_path=None
        )
        w_shared = cfg_shared["export_options"]["weights"]
        self.assertEqual(w_shared["gpt_source"], "shared_template")
        self.assertNotIn("gpt", w_shared)
        self.assertNotIn("gpt_sha256", w_shared)

    def test_copy_shared_models_respects_include_gpt(self) -> None:
        tmpl_dir = self.root / "templates_copy"
        _build_synthetic_templates(tmpl_dir)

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
        enc_tmpl, step_tmpl = _build_synthetic_templates(tmpl_dir)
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
        _build_synthetic_templates(tmpl_dir)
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

        fake_mods = _make_fake_modules({})
        fake_v5_export = types.ModuleType("v5_export")
        class _UnsupportedCheckpointVersionError(ValueError):
            pass
        fake_v5_export.UnsupportedCheckpointVersionError = _UnsupportedCheckpointVersionError
        fake_v5_export.export_v5 = fake_export_v5
        fake_v5_export.load_checkpoint = lambda p: {"stub": True}
        fake_native = types.ModuleType("native_safetensors")
        fake_native.convert_model = fake_convert_native
        fake_mods["v5_export"] = fake_v5_export
        fake_mods["native_safetensors"] = fake_native

        with mock.patch.dict(sys.modules, fake_mods):
            sys.modules.pop("v2_converter", None)
            import v2_converter  # noqa: E402

            argv = [
                "v2_converter.py",
                "--model_version", "v5turbo",
                "--sovits", str(sovits),
                "--vocoder", str(vocoder),
                "--gpt", str(gpt),
                "--templates", str(tmpl_dir),
                "--out", str(out_dir),
            ]
            with mock.patch.object(sys, "argv", argv):
                v2_converter.main()

        self.assertEqual([c[0] for c in call_order], ["export_v5", "convert_native"])
        self.assertEqual(call_order[0][1]["gpt_path"], str(gpt))
        self.assertTrue(call_order[0][1]["verify"])
        self.assertEqual(call_order[1][1]["fmt"], "v5")
        self.assertTrue(call_order[1][1]["verify"])
        self.assertFalse(call_order[1][1]["allow_unverified_export"])

    def test_v2_converter_cli_no_verify_forwards_allow_unverified_export(self) -> None:
        tmpl_dir = self.root / "templates_cli_no_verify"
        _build_synthetic_templates(tmpl_dir)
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

        fake_mods = _make_fake_modules({})
        fake_v5_export = types.ModuleType("v5_export")

        class _UnsupportedCheckpointVersionError(ValueError):
            pass

        fake_v5_export.UnsupportedCheckpointVersionError = _UnsupportedCheckpointVersionError
        fake_v5_export.export_v5 = fake_export_v5
        fake_v5_export.load_checkpoint = lambda p: {"stub": True}
        fake_native = types.ModuleType("native_safetensors")
        fake_native.convert_model = fake_convert_native
        fake_mods["v5_export"] = fake_v5_export
        fake_mods["native_safetensors"] = fake_native

        with mock.patch.dict(sys.modules, fake_mods):
            sys.modules.pop("v2_converter", None)
            import v2_converter  # noqa: E402

            argv = [
                "v2_converter.py",
                "--model_version", "v5turbo",
                "--sovits", str(sovits),
                "--vocoder", str(vocoder),
                "--templates", str(tmpl_dir),
                "--out", str(out_dir),
                "--no_verify",
            ]
            with mock.patch.object(sys, "argv", argv):
                v2_converter.main()

        self.assertEqual([c[0] for c in call_order], ["export_v5", "convert_native"])
        self.assertFalse(call_order[0][1]["verify"])
        self.assertEqual(call_order[1][1]["fmt"], "v5")
        self.assertTrue(call_order[1][1]["verify"])
        self.assertTrue(call_order[1][1]["allow_unverified_export"])

    def test_inject_gpt_onnx_casts_bfloat16_tensors_before_numpy(self) -> None:
        tmpl_dir = self.root / "templates_bf16"
        _build_synthetic_templates(tmpl_dir)
        gpt_file = self.root / "bf16_gpt.ckpt"
        gpt_file.write_bytes(b"PK-fake-bf16-gpt")

        raw_ckpt = _make_valid_gpt_ckpt(_make_symbol_table(732))
        bf16_weights = {
            f"_orig_mod.module.{k}": _FakeTensor(v.numpy().to_list(), dtype="torch.bfloat16")
            for k, v in raw_ckpt["weight"].items()
        }
        store = {str(gpt_file.resolve()): {"state_dict": bf16_weights, "symbol_to_id": _make_symbol_table(732)}}

        with mock.patch.dict(sys.modules, _make_fake_modules(store)):
            prepared = v5_export.prepare_custom_gpt(
                gpt_path=str(gpt_file),
                templates_dir=str(tmpl_dir),
                sovits_ckpt={"symbol_to_id": _make_symbol_table(732)},
            )

        self.assertEqual(prepared["encoder_stats"]["matched"], 7)
        self.assertEqual(prepared["step_stats"]["matched"], 4)
        enc_inits = {i.name: i.arr.to_list() for i in prepared["encoder_model"].graph.initializer}
        self.assertEqual(enc_inits["onnx::MatMul_bert"], [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])
        self.assertEqual(enc_inits["t2s_model.model.ar_text_position.alpha"], [2.5])

        # Also verify with real torch.bfloat16 + real onnx when installed
        try:
            import numpy as np
            import onnx
            from onnx import TensorProto, helper, numpy_helper
            import torch
        except ImportError:
            return

        real_onnx_path = self.root / "real_bf16_tmpl.onnx"
        inits = [
            numpy_helper.from_array(np.zeros((1,), dtype=np.float32), name="t2s_model.model.ar_audio_position.alpha"),
            numpy_helper.from_array(np.zeros((2, 3), dtype=np.float32), name="onnx::MatMul_pred"),
        ]
        nodes = [
            helper.make_node("MatMul", ["x", "onnx::MatMul_pred"], ["y"], name="/ar_predict_layer/MatMul"),
        ]
        graph = helper.make_graph(
            nodes,
            "bf16_real_test",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])],
            initializer=inits,
        )
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(real_onnx_path))

        real_sd = {
            "t2s_model.model.ar_audio_position.alpha": torch.tensor([3.5], dtype=torch.bfloat16),
            "t2s_model.model.ar_predict_layer.weight": torch.tensor(
                [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.bfloat16
            ),
        }
        injected_model, stats = v5_export._inject_gpt_onnx(real_onnx_path, real_sd, is_encoder=False)
        self.assertEqual(stats["matched"], 2)
        out_inits = {init.name: numpy_helper.to_array(init) for init in injected_model.graph.initializer}
        self.assertEqual(out_inits["t2s_model.model.ar_audio_position.alpha"].dtype, np.float32)
        np.testing.assert_allclose(out_inits["t2s_model.model.ar_audio_position.alpha"], np.array([3.5], dtype=np.float32))
        np.testing.assert_allclose(
            out_inits["onnx::MatMul_pred"],
            np.array([[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]], dtype=np.float32),
        )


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
        self.assertNotIn("quantized_matched", step_stats)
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
        with self.assertRaisesRegex(ValueError, "形状不匹配"):
            v5_export.prepare_custom_gpt(str(bad_shape_ckpt), str(tmpl_dir))

        nan_sd = dict(self.gpt_sd)
        nan_w = nan_sd["model.ar_predict_layer.weight"].clone()
        nan_w[0, 0] = float("nan")
        nan_sd["model.ar_predict_layer.weight"] = nan_w
        nan_ckpt = self.root / "nan_weight.ckpt"
        torch.save({"weight": nan_sd}, str(nan_ckpt))
        with self.assertRaisesRegex(ValueError, "NaN/Inf"):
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
