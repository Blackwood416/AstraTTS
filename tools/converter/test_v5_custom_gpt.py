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

    def test_prepare_custom_gpt_rejects_quantized_gpt_step_template(self) -> None:
        tmpl_dir = self.root / "templates_quant"
        _build_synthetic_templates(tmpl_dir, quantized_step=True)
        gpt_file = self.root / "custom_gpt.ckpt"
        gpt_file.write_bytes(b"PK-fake-gpt-checkpoint")

        store = {str(gpt_file.resolve()): _make_valid_gpt_ckpt()}
        with mock.patch.dict(sys.modules, _make_fake_modules(store)):
            with self.assertRaisesRegex(ValueError, "INT8"):
                v5_export.prepare_custom_gpt(str(gpt_file), str(tmpl_dir))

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


if __name__ == "__main__":
    unittest.main()
