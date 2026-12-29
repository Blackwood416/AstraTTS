#!/usr/bin/env python3
"""Synthetic ONNX shell tests for tools/converter/v1_converter.py (CPU-only torch + onnx)."""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

_CONVERTER_DIR = str(Path(__file__).resolve().parent)
if _CONVERTER_DIR not in sys.path:
    sys.path.insert(0, _CONVERTER_DIR)

try:
    import numpy as np
    import onnx
    import torch
    from onnx import TensorProto, helper

    HAS_ML_DEPS = True
    _ML_DEPS_IMPORT_ERROR: ImportError | None = None
except ImportError as exc:  # pragma: no cover - stdlib-only environment
    HAS_ML_DEPS = False
    _ML_DEPS_IMPORT_ERROR = exc

if os.environ.get("ASTRATTS_REQUIRE_ML_DEPS") == "1" and not HAS_ML_DEPS:
    raise RuntimeError(
        f"ASTRATTS_REQUIRE_ML_DEPS=1 is set, but required ML dependencies are missing: {_ML_DEPS_IMPORT_ERROR}"
    ) from _ML_DEPS_IMPORT_ERROR


def _make_external_shell(path: Path, initializers: list[tuple[str, list[int]]]) -> Path:
    """Create a minimal ONNX shell whose initializers use EXTERNAL data_location."""
    inits = []
    nodes = []
    outputs = []
    for idx, (name, dims) in enumerate(initializers):
        tp = TensorProto()
        tp.name = name
        tp.data_type = TensorProto.FLOAT
        tp.dims.extend(dims)
        tp.data_location = TensorProto.EXTERNAL
        ext = tp.external_data.add()
        ext.key = "location"
        ext.value = "dummy.bin"
        inits.append(tp)

        out_name = f"out_{idx}"
        nodes.append(helper.make_node("Identity", [name], [out_name]))
        outputs.append(helper.make_tensor_value_info(out_name, TensorProto.FLOAT, dims))

    graph = helper.make_graph(nodes, "synthetic_v1_shell", [], outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def _read_embedded_array(model_path: Path, initializer_name: str) -> tuple[onnx.TensorProto, np.ndarray]:
    model = onnx.load_model(str(model_path), load_external_data=False)
    for init in model.graph.initializer:
        if init.name == initializer_name:
            arr = np.frombuffer(init.raw_data, dtype=np.float32).reshape(list(init.dims))
            return init, arr
    raise KeyError(f"Initializer not found: {initializer_name}")


@unittest.skipUnless(HAS_ML_DEPS, "requires torch, onnx, and numpy")
class V1ConverterOnnxInjectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_v1_onnx_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_patch_and_save_embedded_fp16_and_fp32_casting(self) -> None:
        import v1_converter

        shell_path = _make_external_shell(self.root / "shell.onnx", [("w", [2, 3])])
        # Values with precision beyond float16 to distinguish FP16-rounded vs FP32-exact paths.
        src_tensor = torch.tensor(
            [[1.0001234, 0.1234567, -2.3456789], [3.1415927, 0.0009876, -0.5432109]],
            dtype=torch.float32,
        )

        # 1. is_fp16=True rounds via float16 and stores float32 bytes as DEFAULT embedded data.
        out_fp16 = self.root / "out_fp16.onnx"
        v1_converter.patch_and_save_embedded(str(shell_path), {"w": src_tensor}, str(out_fp16), is_fp16=True)
        proto_fp16, arr_fp16 = _read_embedded_array(out_fp16, "w")
        expected_fp16 = src_tensor.to(torch.float16).numpy().astype(np.float32)
        self.assertEqual(proto_fp16.data_location, TensorProto.DEFAULT)
        self.assertEqual(len(proto_fp16.external_data), 0)
        self.assertTrue(np.array_equal(arr_fp16, expected_fp16))
        self.assertFalse(np.array_equal(arr_fp16, src_tensor.numpy()))

        # 2. is_fp16=False preserves exact float32 values.
        out_fp32 = self.root / "out_fp32.onnx"
        v1_converter.patch_and_save_embedded(str(shell_path), {"w": src_tensor}, str(out_fp32), is_fp16=False)
        proto_fp32, arr_fp32 = _read_embedded_array(out_fp32, "w")
        self.assertEqual(proto_fp32.data_location, TensorProto.DEFAULT)
        self.assertEqual(len(proto_fp32.external_data), 0)
        self.assertTrue(np.array_equal(arr_fp32, src_tensor.numpy()))

    def test_patch_and_save_embedded_logs_shape_mismatch_and_unpatched_external(self) -> None:
        import v1_converter

        # Shape mismatch: shell expects 6 elements ([2, 3]), weight_map provides 4 elements ([2, 2]).
        mismatch_shell = _make_external_shell(self.root / "mismatch.onnx", [("w", [2, 3])])
        mismatch_out = self.root / "mismatch_out.onnx"
        with self.assertLogs(v1_converter.logger, level="ERROR") as logs:
            v1_converter.patch_and_save_embedded(
                str(mismatch_shell),
                {"w": torch.ones((2, 2), dtype=torch.float32)},
                str(mismatch_out),
                is_fp16=False,
            )
        self.assertTrue(
            any("SHAPE MISMATCH" in msg and "expects size 6, got 4" in msg for msg in logs.output),
            logs.output,
        )

        # Unpatched external-data initializer: shell has two external tensors, only one is provided.
        partial_shell = _make_external_shell(self.root / "partial.onnx", [("patched", [2]), ("missing", [2])])
        partial_out = self.root / "partial_out.onnx"
        with self.assertLogs(v1_converter.logger, level="ERROR") as logs:
            v1_converter.patch_and_save_embedded(
                str(partial_shell),
                {"patched": torch.tensor([1.0, 2.0], dtype=torch.float32)},
                str(partial_out),
                is_fp16=False,
            )
        self.assertTrue(
            any("1 tensors were NOT patched!" in msg for msg in logs.output),
            logs.output,
        )
        saved = onnx.load_model(str(partial_out), load_external_data=False)
        by_name = {init.name: init for init in saved.graph.initializer}
        self.assertEqual(by_name["patched"].data_location, TensorProto.DEFAULT)
        self.assertEqual(by_name["missing"].data_location, TensorProto.EXTERNAL)

    def test_run_conversion_end_to_end_and_clean_behavior(self) -> None:
        import v1_converter

        shells_dir = self.root / "shells"
        t_enc = torch.tensor([1.0001234, -0.1234567, 2.3456789, 0.0009876], dtype=torch.float32)
        t_ssl_w = torch.tensor([[0.25, -0.5], [0.75, 1.25]], dtype=torch.float32)
        t_ssl_b = torch.tensor([0.1, -0.2], dtype=torch.float32)
        t_codebook = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        t_t2s = torch.tensor([1.0001234, 0.1234567], dtype=torch.float32)
        t_vits = torch.tensor([0.3333333, -0.6666667], dtype=torch.float32)
        t_prompt = torch.tensor([[0.1111111, 0.2222222]], dtype=torch.float32)

        gpt_ckpt = self.root / "gpt.ckpt"
        sovits_pth = self.root / "sovits.pth"
        torch.save(
            {
                "state_dict": {
                    "model.ar_text_embedding.word_embeddings.weight": t_enc,
                    "model.h.layers.0.norm1.weight": t_t2s,
                }
            },
            str(gpt_ckpt),
        )
        torch.save(
            {
                "weight": {
                    "ssl_proj.weight": t_ssl_w,
                    "ssl_proj.bias": t_ssl_b,
                    "quantizer.vq.layers.0._codebook.embed": t_codebook,
                    "enc_p.ssl_proj.weight": t_vits,
                    "sv_emb.weight": t_prompt,
                }
            },
            str(sovits_pth),
        )

        _make_external_shell(
            shells_dir / "t2s_encoder_fp32.onnx",
            [
                ("encoder.ar_text_embedding.word_embeddings.weight", [4]),
                ("vits.ssl_proj.weight", [2, 2]),
                ("vits.ssl_proj.bias", [2]),
                ("vits.quantizer.vq.layers.0._codebook.embed", [2, 2]),
            ],
        )
        _make_external_shell(
            shells_dir / "t2s_first_stage_decoder_fp32.onnx",
            [("transformer_encoder.layers.0.norm1.weight", [2])],
        )
        _make_external_shell(
            shells_dir / "t2s_stage_decoder_fp32.onnx",
            [("transformer_encoder.layers.0.norm1.weight", [2])],
        )
        _make_external_shell(
            shells_dir / "vits_fp32.onnx",
            [("vq_model.enc_p.ssl_proj.weight", [2])],
        )
        _make_external_shell(
            shells_dir / "prompt_encoder_fp32.onnx",
            [("sv_emb.weight", [1, 2])],
        )

        # Run with --clean enabled: final ONNX files exist, intermediate *_fp32.onnx are deleted.
        out_clean = self.root / "out_clean"
        args_clean = types.SimpleNamespace(
            ckpt=str(gpt_ckpt),
            pth=str(sovits_pth),
            shells=str(shells_dir),
            out=str(out_clean),
            simplify=False,
            quantize=False,
            clean=True,
            allow_unsafe_pickle=False,
        )
        v1_converter.run_conversion(args_clean)

        expected_names = [
            "t2s_encoder",
            "t2s_first_stage_decoder",
            "t2s_stage_decoder",
            "vits",
            "prompt_encoder",
        ]
        for name in expected_names:
            self.assertTrue((out_clean / f"{name}.onnx").is_file(), f"missing final {name}.onnx")
            self.assertFalse((out_clean / f"{name}_fp32.onnx").exists(), f"intermediate {name}_fp32.onnx not cleaned")

        # t2s_encoder uses is_fp16=False (exact FP32 preserved).
        enc_proto, enc_arr = _read_embedded_array(
            out_clean / "t2s_encoder.onnx", "encoder.ar_text_embedding.word_embeddings.weight"
        )
        self.assertEqual(enc_proto.data_location, TensorProto.DEFAULT)
        self.assertTrue(np.array_equal(enc_arr, t_enc.numpy()))

        # Decoders, vits, and prompt_encoder use is_fp16=True (FP16-rounded FP32 embedded).
        dec_proto, dec_arr = _read_embedded_array(
            out_clean / "t2s_first_stage_decoder.onnx", "transformer_encoder.layers.0.norm1.weight"
        )
        self.assertEqual(dec_proto.data_location, TensorProto.DEFAULT)
        self.assertTrue(np.array_equal(dec_arr, t_t2s.to(torch.float16).numpy().astype(np.float32)))

        vits_proto, vits_arr = _read_embedded_array(out_clean / "vits.onnx", "vq_model.enc_p.ssl_proj.weight")
        self.assertEqual(vits_proto.data_location, TensorProto.DEFAULT)
        self.assertTrue(np.array_equal(vits_arr, t_vits.to(torch.float16).numpy().astype(np.float32)))

        prompt_proto, prompt_arr = _read_embedded_array(out_clean / "prompt_encoder.onnx", "sv_emb.weight")
        self.assertEqual(prompt_proto.data_location, TensorProto.DEFAULT)
        self.assertTrue(np.array_equal(prompt_arr, t_prompt.to(torch.float16).numpy().astype(np.float32)))

        # Run with clean=False and a missing shell: missing shell warns/skips, intermediates are kept.
        (shells_dir / "prompt_encoder_fp32.onnx").unlink()
        out_keep = self.root / "out_keep"
        args_keep = types.SimpleNamespace(
            ckpt=str(gpt_ckpt),
            pth=str(sovits_pth),
            shells=str(shells_dir),
            out=str(out_keep),
            simplify=False,
            quantize=False,
            clean=False,
            allow_unsafe_pickle=False,
        )
        with self.assertLogs(v1_converter.logger, level="WARNING") as logs:
            v1_converter.run_conversion(args_keep)
        self.assertTrue(any("prompt_encoder" in msg and "Shell not found" in msg for msg in logs.output), logs.output)
        self.assertFalse((out_keep / "prompt_encoder.onnx").exists())
        self.assertTrue((out_keep / "vits.onnx").is_file())
        self.assertTrue((out_keep / "vits_fp32.onnx").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
