#!/usr/bin/env python3
"""Unit tests for strict V2ProPlus checkpoint routing, node-aware ONNX injection,
symmetric per-channel int8 re-quantization, sv_emb.npy handling, and provenance."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

_CONVERTER_DIR = str(Path(__file__).resolve().parent)
if _CONVERTER_DIR not in sys.path:
    sys.path.insert(0, _CONVERTER_DIR)

try:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    HAS_ML_DEPS = True
    _ML_DEPS_IMPORT_ERROR: ImportError | None = None
except ImportError as exc:  # pragma: no cover - stdlib-only environment
    HAS_ML_DEPS = False
    _ML_DEPS_IMPORT_ERROR = exc

if os.environ.get("ASTRATTS_REQUIRE_ML_DEPS") == "1" and not HAS_ML_DEPS:
    raise RuntimeError(
        f"ASTRATTS_REQUIRE_ML_DEPS=1 is set, but required ML dependencies are missing: {_ML_DEPS_IMPORT_ERROR}"
    ) from _ML_DEPS_IMPORT_ERROR


def _save_mock_checkpoint(payload: dict, path: Path) -> None:
    with path.open("wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)


def _load_mock_checkpoint(path: str, _desc: str = "Model") -> dict:
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _make_dummy_wav(path: Path, sample_rate: int = 32000, duration_s: float = 0.25) -> None:
    t = np.linspace(0.0, duration_s, int(sample_rate * duration_s), endpoint=False)
    sig = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(sig.tobytes())


def _make_synthetic_sv_onnx(path: Path) -> None:
    """Create a tiny valid sv.onnx mapping fbank_feat [1, T, 80] -> [1, 20480]."""
    rng = np.random.default_rng(123)
    proj = (rng.standard_normal((80, 20480)).astype(np.float32)) * 0.05
    proj_init = numpy_helper.from_array(proj, name="sv_proj")
    axes_init = numpy_helper.from_array(np.array([1], dtype=np.int64), name="axes")

    n_mean = helper.make_node("ReduceMean", ["fbank_feat", "axes"], ["pooled"], keepdims=0, name="/ReduceMean")
    n_mm = helper.make_node("MatMul", ["pooled", "sv_proj"], ["sv_emb"], name="/MatMul")
    graph = helper.make_graph(
        [n_mean, n_mm],
        "synthetic_sv",
        [helper.make_tensor_value_info("fbank_feat", TensorProto.FLOAT, [1, "T", 80])],
        [helper.make_tensor_value_info("sv_emb", TensorProto.FLOAT, [1, 20480])],
        initializer=[proj_init, axes_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    onnx.save(model, str(path))


def _build_gpt_state_dict(seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def t(shape: tuple[int, ...]) -> np.ndarray:
        return (rng.standard_normal(shape).astype(np.float32) * 0.1)

    sd: dict[str, np.ndarray] = {
        "t2s_model.model.ar_text_position.alpha": t((1,)),
        "t2s_model.model.ar_audio_position.alpha": t((1,)),
        "t2s_model.model.ar_text_embedding.word_embeddings.weight": t((732, 512)),
        "t2s_model.model.ar_audio_embedding.word_embeddings.weight": t((1025, 512)),
        "t2s_model.model.bert_proj.weight": t((512, 1024)),
        "t2s_model.model.bert_proj.bias": t((512,)),
        "t2s_model.model.ar_predict_layer.weight": t((1025, 512)),
    }
    for n in range(24):
        base = f"t2s_model.model.h.layers.{n}"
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


def _build_gpt_encoder_template(path: Path) -> None:
    from gpt_encoder_safetensors import get_matmul_mappings

    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def add_init(name: str, shape: tuple[int, ...]) -> None:
        inits.append(numpy_helper.from_array(np.zeros(shape, dtype=np.float32), name=name))

    # Sinusoidal position table Constant node required by gpt_encoder_safetensors.py
    pos_tensor = numpy_helper.from_array(np.zeros((1, 4000, 512), dtype=np.float32))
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

    graph = helper.make_graph(
        nodes,
        "synthetic_gpt_encoder",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 512])],
        [helper.make_tensor_value_info("mm_out_0", TensorProto.FLOAT, [1, 512])],
        initializer=inits,
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(path))


def _build_gpt_step_template(path: Path, *, quantized: bool = False) -> None:
    from gpt_step_safetensors import get_linear_mappings

    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def add_f32(name: str, shape: tuple[int, ...]) -> None:
        inits.append(numpy_helper.from_array(np.zeros(shape, dtype=np.float32), name=name))

    pos_values = np.sin(np.linspace(0.0, 2000.0 * np.pi, 4000 * 512, dtype=np.float32)).reshape(1, 4000, 512)
    pos_tensor = numpy_helper.from_array(pos_values.astype(np.float32), name="pos_value")
    nodes.append(
        helper.make_node("Constant", [], ["/Constant_52_output_0"], name="/Constant_52", value=pos_tensor)
    )
    nodes.append(
        helper.make_node("Identity", ["/Constant_52_output_0"], ["pos_used"], name="/PosUse")
    )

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
            out_name = f"qmm_out_{idx}"
            nodes.append(
                helper.make_node("MatMulInteger", ["x_q", q_name, "x_zp", zp_name], [out_name], name=node_name)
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
        "synthetic_gpt_step",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 512])],
        [helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [1, 512])],
        initializer=inits,
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(path))


def _build_sovits_state_dict_and_templates(sovits_onnx_path: Path, vq_onnx_path: Path, seed: int = 11) -> dict[str, np.ndarray]:
    """Build a minimal-but-complete V2ProPlus SoVITS state_dict plus matching sovits.onnx & vq_encoder.onnx."""
    from sovits_safetensors import MATMUL_MAP, PRELU_NODE_NAME

    rng = np.random.default_rng(seed)

    def t(shape: tuple[int, ...]) -> np.ndarray:
        return (rng.standard_normal(shape).astype(np.float32) * 0.1)

    # PyTorch linear shapes [out, in] for the 8 anonymous MatMul weights
    matmul_pt_shapes = {
        "ref_enc.spectral.0.fc.weight": (128, 704),
        "ref_enc.spectral.3.fc.weight": (128, 128),
        "ref_enc.slf_attn.w_qs.weight": (128, 128),
        "ref_enc.slf_attn.w_ks.weight": (128, 128),
        "ref_enc.slf_attn.w_vs.weight": (128, 128),
        "ref_enc.slf_attn.fc.weight": (128, 128),
        "ref_enc.fc.fc.weight": (1024, 128),
        "ge_to512.weight": (512, 1024),
    }

    sd: dict[str, np.ndarray] = {
        "ssl_proj.weight": t((768, 768, 2)),
        "ssl_proj.bias": t((768,)),
        "quantizer.vq.layers.0._codebook.embed": t((1024, 768)),
        "enc_p.ssl_proj.weight": t((192, 768, 1)),
        "enc_p.ssl_proj.bias": t((192,)),
        "enc_p.text_embedding.weight": t((732, 192)),
        "sv_emb.weight": t((1024, 20480)),
        "sv_emb.bias": t((1024,)),
        "prelu.weight": t((1024,)),
        "dec.conv_pre.weight_g": t((768, 1, 1)),
        "dec.conv_pre.weight_v": t((768, 192, 7)),
        "dec.conv_pre.bias": t((768,)),
        "dec.conv_post.weight_g": t((1, 1, 1)),
        "dec.conv_post.weight_v": t((1, 24, 7)),
    }
    for key, shape in matmul_pt_shapes.items():
        sd[key] = t(shape)

    # Build sovits.onnx template (named vq_model.* + 8 anonymous MatMul + 1 anonymous PRelu)
    sovits_inits: list[onnx.TensorProto] = []
    sovits_nodes: list[onnx.NodeProto] = []

    named_keys = [
        "quantizer.vq.layers.0._codebook.embed",
        "enc_p.ssl_proj.weight",
        "enc_p.ssl_proj.bias",
        "enc_p.text_embedding.weight",
        "sv_emb.weight",
        "sv_emb.bias",
        "dec.conv_pre.weight_g",
        "dec.conv_pre.weight_v",
        "dec.conv_pre.bias",
        "dec.conv_post.weight_g",
        "dec.conv_post.weight_v",
    ]
    for k in named_keys:
        sovits_inits.append(
            numpy_helper.from_array(np.zeros(tuple(sd[k].shape), dtype=np.float32), name=f"vq_model.{k}")
        )

    for idx, (node_name, pt_key) in enumerate(MATMUL_MAP.items()):
        out_dim, in_dim = matmul_pt_shapes[pt_key]
        anon_name = f"onnx::MatMul_{3000 + idx}"
        sovits_inits.append(numpy_helper.from_array(np.zeros((in_dim, out_dim), dtype=np.float32), name=anon_name))
        sovits_nodes.append(helper.make_node("MatMul", ["x", anon_name], [f"mm_out_{idx}"], name=node_name))

    prelu_anon = "onnx::PRelu_3999"
    sovits_inits.append(numpy_helper.from_array(np.zeros((1024, 1), dtype=np.float32), name=prelu_anon))
    sovits_nodes.append(helper.make_node("PRelu", ["x", prelu_anon], ["prelu_out"], name=PRELU_NODE_NAME))

    sovits_graph = helper.make_graph(
        sovits_nodes,
        "synthetic_sovits",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 128])],
        [helper.make_tensor_value_info("prelu_out", TensorProto.FLOAT, [1, 1024])],
        initializer=sovits_inits,
    )
    onnx.save(helper.make_model(sovits_graph, opset_imports=[helper.make_opsetid("", 17)]), str(sovits_onnx_path))

    # Build vq_encoder.onnx template (3 initializers: ssl_proj.weight, ssl_proj.bias, anonymous codebook [768, 1024])
    vq_inits = [
        numpy_helper.from_array(np.zeros((768, 768, 2), dtype=np.float32), name="vq_model.ssl_proj.weight"),
        numpy_helper.from_array(np.zeros((768,), dtype=np.float32), name="vq_model.ssl_proj.bias"),
        numpy_helper.from_array(np.zeros((768, 1024), dtype=np.float32), name="onnx::MatMul_4001"),
    ]
    vq_nodes = [
        helper.make_node("MatMul", ["x", "onnx::MatMul_4001"], ["codes"], name="/quantizer/MatMul"),
    ]
    vq_graph = helper.make_graph(
        vq_nodes,
        "synthetic_vq_encoder",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 768])],
        [helper.make_tensor_value_info("codes", TensorProto.FLOAT, [1, 1024])],
        initializer=vq_inits,
    )
    onnx.save(helper.make_model(vq_graph, opset_imports=[helper.make_opsetid("", 17)]), str(vq_onnx_path))

    return sd


@unittest.skipUnless(HAS_ML_DEPS, "requires numpy and onnx")
class V2ConverterStrictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import v2_converter

        cls._tmp = tempfile.TemporaryDirectory(prefix="astratts_v2_conv_test_")
        cls.root = Path(cls._tmp.name)
        cls.templates = cls.root / "templates"
        cls.templates.mkdir(parents=True, exist_ok=True)
        (cls.templates / "config.json").write_text(
            json.dumps({"data": {"sampling_rate": 32000}, "model": {"version": "v2ProPlus"}}),
            encoding="utf-8",
        )
        # Create dummy base models (including legacy sv.onnx to verify it is NEVER copied)
        (cls.templates / "bert.onnx").write_bytes(b"dummy-bert")
        (cls.templates / "ssl.onnx").write_bytes(b"dummy-ssl")
        _make_synthetic_sv_onnx(cls.templates / "sv.onnx")
        np.save(str(cls.templates / "sv_emb.npy"), np.ones((1, 20480), dtype=np.float32) * 0.42)

        _build_gpt_encoder_template(cls.templates / "gpt_encoder.onnx")
        _build_gpt_step_template(cls.templates / "gpt_step.onnx", quantized=False)
        cls.gpt_sd = _build_gpt_state_dict()
        cls.sovits_sd = _build_sovits_state_dict_and_templates(
            cls.templates / "sovits.onnx",
            cls.templates / "vq_encoder.onnx",
        )

        cls.gpt_ckpt = cls.root / "user_gpt.ckpt"
        cls.sovits_ckpt = cls.root / "user_sovits.pth"
        _save_mock_checkpoint({"weight": cls.gpt_sd}, cls.gpt_ckpt)
        _save_mock_checkpoint(
            {"weight": cls.sovits_sd, "config": {"data": {"sampling_rate": 32000}}},
            cls.sovits_ckpt,
        )
        cls.ref_wav = cls.root / "ref.wav"
        _make_dummy_wav(cls.ref_wav)

        cls._load_ckpt_patcher = mock.patch.object(
            v2_converter, "load_checkpoint", side_effect=_load_mock_checkpoint
        )
        cls._load_ckpt_patcher.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._load_ckpt_patcher.stop()
        cls._tmp.cleanup()

    def test_v3v4_checkpoint_rejected_by_detect_version_and_cli(self) -> None:
        import v2_converter
        import v5_export

        v3v4_ckpt = self.root / "s2Gv4.pth"
        _save_mock_checkpoint(
            {
                "weight": {
                    "cfm.estimator.proj_out.weight": np.zeros((100, 1024), dtype=np.float32),
                    "ssl_proj.weight": np.zeros((768, 768, 2), dtype=np.float32),
                    "cfm.estimator.d_embed.0.weight": np.zeros((512, 512), dtype=np.float32),
                },
                "config": {},
            },
            v3v4_ckpt,
        )
        with mock.patch.object(v5_export, "load_checkpoint", side_effect=_load_mock_checkpoint):
            loaded = v5_export.load_checkpoint(str(v3v4_ckpt))
            with self.assertRaises(v5_export.UnsupportedCheckpointVersionError) as ctx:
                v5_export.detect_version(loaded, None)
            self.assertIn("cfm.estimator.d_embed.*", str(ctx.exception))
            self.assertIn("v3/v4", str(ctx.exception))

            out_dir = self.root / "should_not_exist_v4"
            with self.assertLogs(v2_converter.logger, level="ERROR") as logs:
                with self.assertRaises(SystemExit) as exit_ctx:
                    v2_converter.main(
                        [
                            "--sovits",
                            str(v3v4_ckpt),
                            "--out",
                            str(out_dir),
                            "--templates",
                            str(self.templates),
                            "--no_native",
                        ]
                    )
            self.assertNotEqual(exit_ctx.exception.code, 0)
            combined = "\n".join(logs.output)
            self.assertIn("v3/v4", combined)
            self.assertIn("cfm.estimator.d_embed.*", combined)
            self.assertFalse(out_dir.exists())

    def test_missing_required_v2_key_fails_before_writing_dir(self) -> None:
        import v2_converter

        bad_sovits = dict(self.sovits_sd)
        del bad_sovits["prelu.weight"]
        bad_path = self.root / "bad_sovits.pth"
        _save_mock_checkpoint({"weight": bad_sovits}, bad_path)

        out_dir = self.root / "out_missing_key"
        with self.assertRaises(ValueError) as ctx:
            v2_converter.convert_v2(
                str(self.gpt_ckpt),
                str(bad_path),
                str(out_dir),
                str(self.templates),
                ref_audio=str(self.ref_wav),
            )
        self.assertIn("prelu.weight", str(ctx.exception))
        self.assertFalse(out_dir.exists())

    def test_shape_mismatch_fails_before_writing_dir(self) -> None:
        import v2_converter

        bad_gpt = dict(self.gpt_sd)
        bad_gpt["t2s_model.model.h.layers.0.linear1.weight"] = np.zeros((1024, 512), dtype=np.float32)  # wrong shape
        bad_gpt_path = self.root / "bad_gpt_shape.ckpt"
        _save_mock_checkpoint({"weight": bad_gpt}, bad_gpt_path)

        out_dir = self.root / "out_shape_mismatch"
        with self.assertRaises(ValueError) as ctx:
            v2_converter.convert_v2(
                str(bad_gpt_path),
                str(self.sovits_ckpt),
                str(out_dir),
                str(self.templates),
                ref_audio=str(self.ref_wav),
            )
        self.assertIn("Shape mismatch", str(ctx.exception))
        self.assertFalse(out_dir.exists())

    def test_unmatched_trainable_initializer_rejected(self) -> None:
        import v2_converter

        # Add an extra trainable initializer to vq_encoder.onnx
        vq_path = self.root / "extra_init_vq.onnx"
        model = onnx.load(str(self.templates / "vq_encoder.onnx"))
        model.graph.initializer.append(
            numpy_helper.from_array(np.zeros((16,), dtype=np.float32), name="extra_unmatched.weight")
        )
        onnx.save(model, str(vq_path))

        with self.assertRaises(ValueError):
            v2_converter.inject_weights_into_model(
                str(vq_path),
                self.sovits_sd,
                key_prefixes=["vq_model"],
                graph_kind="vq_encoder",
            )

    def test_full_v2_injection_with_ref_audio_and_transposes(self) -> None:
        import v2_converter
        from gpt_encoder_safetensors import get_matmul_mappings
        from sovits_safetensors import MATMUL_MAP, PRELU_NODE_NAME

        out_dir = self.root / "out_valid_v2"
        provenance = v2_converter.convert_v2(
            str(self.gpt_ckpt),
            str(self.sovits_ckpt),
            str(out_dir),
            str(self.templates),
            ref_audio=str(self.ref_wav),
        )

        # 1. Exact injection counts across all 4 graphs
        inj = provenance["injected_tensors"]
        self.assertEqual(inj["gpt_encoder"]["anonymous_matched"], 98)
        self.assertEqual(inj["gpt_encoder"]["matched"], inj["gpt_encoder"]["total"])
        self.assertEqual(inj["gpt_step"]["anonymous_matched"], 97)
        self.assertEqual(inj["gpt_step"]["matched"], inj["gpt_step"]["total"])
        self.assertEqual(inj["sovits"]["anonymous_matched"], 9)
        self.assertEqual(inj["sovits"]["matched"], inj["sovits"]["total"])
        self.assertEqual(inj["vq_encoder"]["matched"], 3)
        self.assertEqual(inj["vq_encoder"]["anonymous_matched"], 1)

        # 2. Verify transposed weights including square matrices (out_proj.weight & ref_enc.slf_attn.w_qs)
        enc_model = onnx.load(str(out_dir / "gpt_encoder.onnx"))
        enc_inits = {i.name: numpy_helper.to_array(i) for i in enc_model.graph.initializer}
        enc_nodes = {(n.op_type, n.name): n for n in enc_model.graph.node}
        for node_name, _out_name, pt_key, _shape in get_matmul_mappings():
            w_init_name = enc_nodes[("MatMul", node_name)].input[1]
            expected = self.gpt_sd[f"t2s_model.model.{pt_key}"].T
            np.testing.assert_allclose(enc_inits[w_init_name], expected, atol=1e-6)

        sovits_model = onnx.load(str(out_dir / "sovits.onnx"))
        sovits_inits = {i.name: numpy_helper.to_array(i) for i in sovits_model.graph.initializer}
        sovits_nodes = {(n.op_type, n.name): n for n in sovits_model.graph.node}
        for node_name, pt_key in MATMUL_MAP.items():
            w_init_name = sovits_nodes[("MatMul", node_name)].input[1]
            expected = self.sovits_sd[pt_key].T
            np.testing.assert_allclose(sovits_inits[w_init_name], expected, atol=1e-6)
        prelu_init = sovits_nodes[("PRelu", PRELU_NODE_NAME)].input[1]
        np.testing.assert_allclose(
            sovits_inits[prelu_init],
            self.sovits_sd["prelu.weight"].reshape(1024, 1),
            atol=1e-6,
        )

        vq_model = onnx.load(str(out_dir / "vq_encoder.onnx"))
        vq_inits = {i.name: numpy_helper.to_array(i) for i in vq_model.graph.initializer}
        np.testing.assert_allclose(
            vq_inits["onnx::MatMul_4001"],
            self.sovits_sd["quantizer.vq.layers.0._codebook.embed"].T,
            atol=1e-6,
        )

        # 3. sv_emb.npy computed from --ref_audio, NOT template, and sv.onnx NEVER copied
        self.assertFalse((out_dir / "sv.onnx").exists())
        self.assertTrue((out_dir / "bert.onnx").is_file())
        self.assertTrue((out_dir / "ssl.onnx").is_file())
        sv_emb = np.load(str(out_dir / "sv_emb.npy"))
        self.assertEqual(sv_emb.dtype, np.float32)
        self.assertEqual(sv_emb.size, 20480)
        self.assertTrue(np.isfinite(sv_emb).all())
        tmpl_sv = np.load(str(self.templates / "sv_emb.npy"))
        self.assertFalse(np.allclose(sv_emb, tmpl_sv))

        # 4. config.json provenance recorded
        cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["model"]["version"], "v2ProPlus")
        self.assertEqual(cfg["provenance"]["sv_emb"]["source"], "ref_audio")
        self.assertEqual(
            cfg["provenance"]["sv_emb"]["sha256"],
            hashlib.sha256((out_dir / "sv_emb.npy").read_bytes()).hexdigest(),
        )
        self.assertEqual(
            cfg["provenance"]["checkpoints"]["gpt"]["sha256"],
            hashlib.sha256(self.gpt_ckpt.read_bytes()).hexdigest(),
        )
        self.assertEqual(
            cfg["provenance"]["checkpoints"]["sovits"]["sha256"],
            hashlib.sha256(self.sovits_ckpt.read_bytes()).hexdigest(),
        )

    def test_quantized_gpt_step_requantization_and_safetensors_extraction(self) -> None:
        import v2_converter
        from gpt_step_safetensors import get_linear_mappings

        q_template = self.root / "gpt_step_quant.onnx"
        _build_gpt_step_template(q_template, quantized=True)
        q_out = self.root / "gpt_step_quant_out.onnx"

        stats = v2_converter.inject_weights_to_onnx(
            str(q_template),
            self.gpt_sd,
            str(q_out),
            key_prefixes=["t2s_model", "t2s_model.model", "model"],
            graph_kind="gpt_step",
        )
        self.assertEqual(stats["anonymous_matched"], 97)
        self.assertEqual(stats["quantized_matched"], 97)
        self.assertEqual(stats["matched"], stats["total"])
        self.assertEqual(stats["unmatched"], 0)

        # Verify symmetric per-channel int8 quantization accuracy
        model = onnx.load(str(q_out))
        inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
        nodes = {(n.op_type, n.name): n for n in model.graph.node}
        for node_name, _out_prefix, pt_key, _in_d, _out_d in get_linear_mappings(True):
            q_name = nodes[("MatMulInteger", node_name)].input[1]
            base = q_name[: -len("_quantized")]
            q = inits[q_name]
            scale = inits[base + "_scale"]
            zp = inits[base + "_zero_point"]
            self.assertEqual(q.dtype, np.int8)
            self.assertEqual(scale.dtype, np.float32)
            self.assertTrue(np.all(zp == 0))
            expected = self.gpt_sd[f"t2s_model.model.{pt_key}"].T
            reconstructed = q.astype(np.float32) * scale[None, :]
            max_err = np.max(np.abs(reconstructed - expected))
            self.assertLessEqual(max_err, float(np.max(scale)) * 0.5001 + 1e-6)

        # Verify gpt_step_safetensors.py can extract the re-quantized ONNX cleanly
        st_out = self.root / "gpt_step_quant.safetensors"
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(_CONVERTER_DIR) / "gpt_step_safetensors.py"),
                "--source",
                str(q_out),
                "--output",
                str(st_out),
                "--force",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertTrue(st_out.is_file())

    def test_sv_emb_missing_fails_unless_opted_in_and_explicit_sv_emb_works(self) -> None:
        import v2_converter

        out_fail = self.root / "out_no_sv"
        with self.assertRaises(ValueError) as ctx:
            v2_converter.convert_v2(
                str(self.gpt_ckpt),
                str(self.sovits_ckpt),
                str(out_fail),
                str(self.templates),
            )
        self.assertIn("--ref_audio", str(ctx.exception))
        self.assertFalse(out_fail.exists())

        # Explicit --sv_emb works
        custom_sv = self.root / "custom_sv.npy"
        expected_emb = np.linspace(-0.5, 0.5, 20480, dtype=np.float32)
        np.save(str(custom_sv), expected_emb)
        out_explicit = self.root / "out_explicit_sv"
        prov = v2_converter.convert_v2(
            str(self.gpt_ckpt),
            str(self.sovits_ckpt),
            str(out_explicit),
            str(self.templates),
            sv_emb_path=str(custom_sv),
        )
        self.assertEqual(prov["sv_emb"]["source"], "explicit_sv_emb")
        saved = np.load(str(out_explicit / "sv_emb.npy"))
        self.assertEqual(saved.shape, (1, 20480))
        np.testing.assert_allclose(saved.reshape(-1), expected_emb)

        # Explicit --allow_template_sv_emb works
        out_fallback = self.root / "out_fallback_sv"
        prov_fb = v2_converter.convert_v2(
            str(self.gpt_ckpt),
            str(self.sovits_ckpt),
            str(out_fallback),
            str(self.templates),
            allow_template_sv_emb=True,
        )
        self.assertEqual(prov_fb["sv_emb"]["source"], "template_fallback")
        self.assertTrue((out_fallback / "sv_emb.npy").is_file())

    def test_provenance_propagated_into_safetensors_headers(self) -> None:
        import struct
        import v2_converter

        out_dir = self.root / "out_prov_st"
        prov = v2_converter.convert_v2(
            str(self.gpt_ckpt),
            str(self.sovits_ckpt),
            str(out_dir),
            str(self.templates),
            ref_audio=str(self.ref_wav),
        )
        cfg_path = out_dir / "config.json"

        for script_name, onnx_name, st_name, ckpt_kind, comp in (
            ("gpt_encoder_safetensors.py", "gpt_encoder.onnx", "gpt_encoder.safetensors", "gpt", "gpt_encoder"),
            ("gpt_step_safetensors.py", "gpt_step.onnx", "gpt_step.safetensors", "gpt", "gpt_step"),
            ("vq_encoder_safetensors.py", "vq_encoder.onnx", "vq_encoder.safetensors", "sovits", "vq_encoder"),
        ):
            st_path = out_dir / st_name
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(_CONVERTER_DIR) / script_name),
                    "--source",
                    str(out_dir / onnx_name),
                    "--output",
                    str(st_path),
                    "--force",
                    "--provenance-json",
                    str(cfg_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            with st_path.open("rb") as fh:
                hdr_len = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
            meta = hdr["__metadata__"]
            self.assertEqual(meta["checkpoint_sha256"], prov["checkpoints"][ckpt_kind]["sha256"])
            self.assertEqual(meta["injected_tensors"], str(prov["injected_tensors"][comp]["matched"]))
            self.assertEqual(meta["anonymous_injected_tensors"], str(prov["injected_tensors"][comp]["anonymous_matched"]))
            self.assertEqual(meta["sv_emb_source"], "ref_audio")
            self.assertEqual(meta["sv_emb_sha256"], prov["sv_emb"]["sha256"])

    def test_3d_codebook_checkpoint_injected_into_sovits_and_vq_encoder(self) -> None:
        import v2_converter

        codebook_2d = self.sovits_sd["quantizer.vq.layers.0._codebook.embed"]
        codebook_3d = codebook_2d.unsqueeze(0).clone()  # (1, 1024, 768)
        sd_3d = dict(self.sovits_sd)
        sd_3d["quantizer.vq.layers.0._codebook.embed"] = codebook_3d

        # 1. sovits.onnx with prefixed vq_model.quantizer.vq.layers.0._codebook.embed
        sovits_model, sovits_stats = v2_converter.inject_weights_into_model(
            str(self.templates / "sovits.onnx"),
            sd_3d,
            key_prefixes=["vq_model", "model"],
            graph_kind="sovits",
        )
        self.assertEqual(sovits_stats["matched"], sovits_stats["total"])
        self.assertEqual(sovits_stats["anonymous_matched"], 9)
        self.assertEqual(sovits_stats["non_trainable_skipped"], 0)
        sovits_inits = {i.name: numpy_helper.to_array(i) for i in sovits_model.graph.initializer}
        self.assertEqual(sovits_inits["vq_model.quantizer.vq.layers.0._codebook.embed"].shape, (1024, 768))
        np.testing.assert_allclose(
            sovits_inits["vq_model.quantizer.vq.layers.0._codebook.embed"],
            codebook_2d.numpy(),
            atol=1e-6,
        )

        # 2. sovits.onnx with unprefixed quantizer.vq.layers.0._codebook.embed
        unprefixed_sovits_path = self.root / "sovits_unprefixed_codebook.onnx"
        unprefixed_model = onnx.load(str(self.templates / "sovits.onnx"))
        for init in unprefixed_model.graph.initializer:
            if init.name == "vq_model.quantizer.vq.layers.0._codebook.embed":
                init.name = "quantizer.vq.layers.0._codebook.embed"
                break
        onnx.save(unprefixed_model, str(unprefixed_sovits_path))
        sovits_unprefixed_out, unprefixed_stats = v2_converter.inject_weights_into_model(
            str(unprefixed_sovits_path),
            sd_3d,
            key_prefixes=["vq_model", "model"],
            graph_kind="sovits",
        )
        self.assertEqual(unprefixed_stats["matched"], unprefixed_stats["total"])
        unprefixed_inits = {i.name: numpy_helper.to_array(i) for i in sovits_unprefixed_out.graph.initializer}
        np.testing.assert_allclose(
            unprefixed_inits["quantizer.vq.layers.0._codebook.embed"],
            codebook_2d.numpy(),
            atol=1e-6,
        )

        # 3. vq_encoder.onnx with the same 3D codebook tensor
        vq_model, vq_stats = v2_converter.inject_weights_into_model(
            str(self.templates / "vq_encoder.onnx"),
            sd_3d,
            key_prefixes=["vq_model", "vq_model.enc_p"],
            graph_kind="vq_encoder",
        )
        self.assertEqual(vq_stats["matched"], 3)
        self.assertEqual(vq_stats["total"], 3)
        self.assertEqual(vq_stats["anonymous_matched"], 1)
        vq_inits = {i.name: numpy_helper.to_array(i) for i in vq_model.graph.initializer}
        np.testing.assert_allclose(vq_inits["onnx::MatMul_4001"], codebook_2d.numpy().T, atol=1e-6)

        # 4. Invalid 3D codebook shapes must still be rejected
        for bad_shape in ((2, 1024, 768), (1, 512, 768)):
            bad_sd = dict(self.sovits_sd)
            bad_sd["quantizer.vq.layers.0._codebook.embed"] = torch.zeros(bad_shape, dtype=torch.float32)
            with self.assertRaises(ValueError):
                v2_converter.inject_weights_into_model(
                    str(self.templates / "sovits.onnx"),
                    bad_sd,
                    key_prefixes=["vq_model", "model"],
                    graph_kind="sovits",
                )

    def test_non_trainable_int64_constant_excluded_from_total_and_passes_verify_model_dir(self) -> None:
        import shutil
        import v2_converter
        import verify_model_dir

        tmpl_with_const = self.root / "templates_with_int64_const"
        shutil.copytree(self.templates, tmpl_with_const)

        # Append an INT64 shape constant initializer to sovits.onnx template
        sovits_path = tmpl_with_const / "sovits.onnx"
        sovits_model = onnx.load(str(sovits_path))
        orig_init_count = len(sovits_model.graph.initializer)
        const_val = np.array([1, 1024, 768], dtype=np.int64)
        sovits_model.graph.initializer.append(numpy_helper.from_array(const_val, name="shape_const_int64"))
        onnx.save(sovits_model, str(sovits_path))

        out_dir = self.root / "out_with_int64_const"
        provenance = v2_converter.convert_v2(
            str(self.gpt_ckpt),
            str(self.sovits_ckpt),
            str(out_dir),
            str(tmpl_with_const),
            ref_audio=str(self.ref_wav),
        )

        sovits_stats = provenance["injected_tensors"]["sovits"]
        self.assertEqual(sovits_stats["non_trainable_skipped"], 1)
        self.assertEqual(sovits_stats["total"], orig_init_count)
        self.assertEqual(sovits_stats["matched"], sovits_stats["total"])
        self.assertEqual(sovits_stats["unmatched"], 0)

        # Constant initializer must remain untouched in the saved ONNX
        out_sovits = onnx.load(str(out_dir / "sovits.onnx"))
        out_inits = {i.name: numpy_helper.to_array(i) for i in out_sovits.graph.initializer}
        np.testing.assert_array_equal(out_inits["shape_const_int64"], const_val)

        # Verify provenance validation in verify_model_dir.py accepts matched == total > 0
        cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
        report: dict = {"files": {}, "errors": [], "warnings": []}
        verify_model_dir._validate_v2_provenance(cfg, out_dir, report)
        self.assertEqual(report["errors"], [], f"Unexpected provenance errors: {report['errors']}")
        self.assertTrue(report["provenance"]["verified"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
