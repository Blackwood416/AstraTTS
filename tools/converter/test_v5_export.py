#!/usr/bin/env python3
"""Unit and integration tests for FP16 weight shrinking guards and FP32 verification."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

_CONVERTER_DIR = str(Path(__file__).resolve().parent)
_TOOLS_DIR = str(Path(__file__).resolve().parent.parent)
for _p in (_CONVERTER_DIR, _TOOLS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v5_export as V  # noqa: E402
import verify_v5_pipeline as P  # noqa: E402
import verify_v5_streaming as S  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_ONNXRUNTIME = importlib.util.find_spec("onnxruntime") is not None

if os.environ.get("ASTRATTS_REQUIRE_ML_DEPS") == "1":
    _missing = [
        pkg
        for pkg, present in (("torch", HAS_TORCH), ("onnxruntime", HAS_ONNXRUNTIME))
        if not present
    ]
    if _missing:
        raise RuntimeError(
            f"ASTRATTS_REQUIRE_ML_DEPS=1 is set, but required ML dependencies are missing: {', '.join(_missing)}"
        )


def _make_test_onnx(path: Path) -> None:
    """Create an ONNX graph with normal, overflow, underflow, small-constant, and int64 initializers."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(42)
    normal_w = (rng.standard_normal((16, 16)).astype(np.float32) * 0.25)
    normal_w[0, 0] = 0.0  # exact zeros must still allow FP16 conversion

    overflow_w = np.full((16, 16), 1.0, dtype=np.float32)
    overflow_w[3, 4] = 70000.0  # > 65504 -> becomes inf in fp16

    boundary_over_w = np.full((16, 16), 1.0, dtype=np.float32)
    boundary_over_w[1, 2] = -65505.0  # |x| > 65504 -> must stay fp32

    underflow_w = np.full((16, 16), 0.5, dtype=np.float32)
    underflow_w[2, 5] = 1e-8  # 0 < |x| < 5.96e-8 -> flushes to 0 in fp16

    small_scalar = np.array(1e-4, dtype=np.float32)  # 0-D scalar (size 1 < 16)
    small_vec = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)  # size 4 < 16
    int_indices = np.arange(16, dtype=np.int64)

    inits = [
        numpy_helper.from_array(normal_w, name="normal_w"),
        numpy_helper.from_array(overflow_w, name="overflow_w"),
        numpy_helper.from_array(boundary_over_w, name="boundary_over_w"),
        numpy_helper.from_array(underflow_w, name="underflow_w"),
        numpy_helper.from_array(small_scalar, name="small_scalar"),
        numpy_helper.from_array(small_vec, name="small_vec"),
        numpy_helper.from_array(int_indices, name="int_indices"),
    ]

    x_in = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16])
    y_out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16])
    idx_out = helper.make_tensor_value_info("idx", TensorProto.INT64, [16])

    nodes = [
        helper.make_node("MatMul", ["x", "normal_w"], ["h1"]),
        helper.make_node("Add", ["h1", "small_scalar"], ["h2"]),
        helper.make_node("MatMul", ["h2", "underflow_w"], ["h3"]),
        helper.make_node("MatMul", ["h3", "overflow_w"], ["h4"]),
        helper.make_node("MatMul", ["h4", "boundary_over_w"], ["y"]),
        helper.make_node("Identity", ["int_indices"], ["idx"]),
    ]

    graph = helper.make_graph(nodes, "fp16_guard_test", [x_in], [y_out, idx_out], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


class ShrinkWeightsToFp16Tests(unittest.TestCase):
    def test_guards_keep_unsafe_initializers_fp32_and_convert_normal_weights(self) -> None:
        import onnx
        from onnx import TensorProto, numpy_helper

        with tempfile.TemporaryDirectory(prefix="v5_fp16_guard_") as tmp:
            model_path = Path(tmp) / "test.onnx"
            _make_test_onnx(model_path)

            stats = V.shrink_weights_to_fp16(str(model_path))

            self.assertEqual(stats["converted"], 1)
            self.assertEqual(stats["skipped"], 5)
            self.assertEqual(stats["skipped_reasons"]["small_constant"], 2)
            self.assertEqual(stats["skipped_reasons"]["overflow_or_nonfinite"], 2)
            self.assertEqual(stats["skipped_reasons"]["underflow"], 1)

            model = onnx.load(str(model_path))
            inits = {init.name: init for init in model.graph.initializer}

            # Normal weight converted to FP16 + Cast node added
            self.assertIn("normal_w__fp16", inits)
            self.assertNotIn("normal_w", inits)
            self.assertEqual(inits["normal_w__fp16"].data_type, TensorProto.FLOAT16)
            arr16 = numpy_helper.to_array(inits["normal_w__fp16"])
            self.assertTrue(np.all(np.isfinite(arr16)))

            # Unsafe FLOAT initializers remain FP32 with exact original values
            for name in ("overflow_w", "boundary_over_w", "underflow_w", "small_scalar", "small_vec"):
                self.assertIn(name, inits, f"{name} should remain in FP32")
                self.assertNotIn(name + "__fp16", inits)
                self.assertEqual(inits[name].data_type, TensorProto.FLOAT)

            self.assertEqual(float(numpy_helper.to_array(inits["underflow_w"])[2, 5]), float(np.float32(1e-8)))
            self.assertEqual(float(numpy_helper.to_array(inits["overflow_w"])[3, 4]), 70000.0)

            # INT64 initializer untouched
            self.assertIn("int_indices", inits)
            self.assertEqual(inits["int_indices"].data_type, TensorProto.INT64)

            # Graph remains valid ONNX
            onnx.checker.check_model(model)

    @unittest.skipUnless(HAS_ONNXRUNTIME, "requires onnxruntime")
    def test_shrunk_graph_runs_in_onnxruntime(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v5_fp16_guard_ort_") as tmp:
            model_path = Path(tmp) / "test.onnx"
            _make_test_onnx(model_path)

            V.shrink_weights_to_fp16(str(model_path))

            # Graph remains runnable in ORT with optimizations disabled
            sess = V._ort_session(str(model_path))
            x = np.ones((1, 16), dtype=np.float32) * 0.1
            y, idx = sess.run(None, {"x": x})
            self.assertTrue(np.all(np.isfinite(y)))
            np.testing.assert_array_equal(idx, np.arange(16, dtype=np.int64))


class CheckErrorMessageTests(unittest.TestCase):
    def test_fp16_weights_failure_mentions_subgraph_and_fp32_flag(self) -> None:
        ref = np.ones((1, 4), dtype=np.float32)
        got = np.ones((1, 4), dtype=np.float32) * 1.1
        with self.assertRaises(AssertionError) as ctx:
            V._check("velocity", ref, got, tol=2e-3, subgraph="cfm_step.onnx", precision="fp16-weights")
        msg = str(ctx.exception)
        self.assertIn("cfm_step.onnx", msg)
        self.assertIn("--precision fp32", msg)

    def test_fp32_failure_does_not_recommend_fp32_flag(self) -> None:
        ref = np.ones((1, 4), dtype=np.float32)
        got = np.ones((1, 4), dtype=np.float32) * 1.1
        with self.assertRaises(AssertionError) as ctx:
            V._check("velocity", ref, got, tol=2e-3, subgraph="cfm_step.onnx", precision="fp32")
        msg = str(ctx.exception)
        self.assertIn("cfm_step.onnx", msg)
        self.assertNotIn("--precision fp32", msg)

    def test_nan_output_fails_check(self) -> None:
        ref = np.ones((1, 4), dtype=np.float32)
        got = np.array([[1.0, np.nan, 1.0, 1.0]], dtype=np.float32)
        with self.assertRaises(AssertionError) as ctx:
            V._check("velocity", ref, got, tol=2e-3, subgraph="cfm_step.onnx", precision="fp16-weights")
        self.assertIn("cfm_step.onnx", str(ctx.exception))


def _build_synthetic_v5_stack(cancel_perturbation: bool = False):
    """Build lightweight PyTorch modules matching all 7 V5 subgraph contracts."""
    import torch
    import torch.nn as nn

    STATIC_DIM = 32

    class SyntheticDit(nn.Module):
        def __init__(self):
            super().__init__()
            # Two-branch weight pair for optional catastrophic-cancellation FP16 drift test.
            self.w_pos = nn.Parameter(torch.randn(STATIC_DIM, 100) * 0.1)
            self.w_neg = nn.Parameter(torch.randn(STATIC_DIM, 100) * 0.1)
            self.proj_cond = nn.Linear(512, STATIC_DIM)
            self.proj_prompt = nn.Linear(100, STATIC_DIM)
            self.proj_out = nn.Linear(STATIC_DIM, 100)
            self.register_buffer("fp32_buf", torch.linspace(0.1001, 0.2001, STATIC_DIM))

            with torch.no_grad():
                # Add deliberate FP32-only weight perturbations that round differently in FP16.
                if cancel_perturbation:
                    # 10.003 rounds to 10.0 in FP16 (ULP at 10 is 0.0078125), while
                    # (10.003 - 10.0) == 0.003 in FP32. Creates large drift under fp16-weights
                    # (> 2e-3) while staying well within tolerance in fp32.
                    self.w_pos.fill_(10.003)
                    self.w_neg.fill_(-10.0)
                    self.proj_cond.weight.mul_(0.05)
                    self.proj_cond.bias.zero_()
                    self.proj_prompt.weight.mul_(0.05)
                    self.proj_prompt.bias.zero_()
                    self.proj_out.weight.fill_(0.05)
                    self.proj_out.bias.zero_()
                else:
                    # Small FP32-only perturbation: measurable non-zero drift (~1e-4) within tolerance.
                    self.proj_out.weight.add_(1.3e-4)

        def prepare_static_cache(self, prompt, x_lens, text0):
            cond = text0.transpose(2, 1)  # [1, T, 512]
            p = prompt.transpose(2, 1)    # [1, T, 100]
            pos = self.proj_prompt(p) + self.proj_cond(cond)
            neg = self.proj_prompt(torch.zeros_like(p)) + self.proj_cond(cond)
            return (pos, neg)

        def forward(self, x, prompt, x_lens, t_batch, _none, text0,
                    drop_audio_cond=False, drop_text=False,
                    static_cache=None, infer=True, text_cache=None):
            pos, neg = static_cache
            static = neg if drop_audio_cond else pos
            x_t = x.transpose(2, 1)
            h = torch.nn.functional.linear(x_t, self.w_pos) + torch.nn.functional.linear(x_t, self.w_neg)
            h = h + static + t_batch.view(1, 1, 1) * self.fp32_buf.view(1, 1, -1)
            out = self.proj_out(h)
            return out, None, None

    class SyntheticVits(nn.Module):
        def __init__(self):
            super().__init__()
            self.ssl_proj = nn.Conv1d(768, 16, kernel_size=2, stride=2)
            if cancel_perturbation:
                # Keep VQ argmax codes stable under fp16 weight rounding so the deliberate
                # CFM drift is what triggers the expected parity failure.
                with torch.no_grad():
                    self.ssl_proj.weight.zero_()
                    self.ssl_proj.bias.copy_(torch.arange(16, dtype=torch.float32) * 0.25)
            self.cfm = nn.Module()
            self.cfm.estimator = SyntheticDit()

    class SyntheticVocoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(100, 1, kernel_size=1)

        def forward(self, mel):
            return self.conv(mel)

    class RefFrontend(nn.Module):
        def forward(self, wav):
            # Produce deterministic shapes [1, 1025, Tr] and [1, 100, Tm]
            b = wav.shape[0]
            s = wav[:, :1025].unsqueeze(-1).expand(b, 1025, 4)
            m = wav[:, :100].unsqueeze(-1).expand(b, 100, 8)
            return s, m

    class VqEncoder(nn.Module):
        def __init__(self, vits):
            super().__init__()
            self.ssl_proj = vits.ssl_proj

        def forward(self, ssl_content):
            h = self.ssl_proj(ssl_content)  # [1, 16, T/2]
            return torch.argmax(h, dim=1, keepdim=True)

    class EncpEncoder(nn.Module):
        def __init__(self, vits):
            super().__init__()
            self.proj = nn.Linear(1, 512)

        def forward(self, prompt_semantic, prompt_phones, target_semantic, target_phones, refer_spec):
            ps = prompt_semantic.float().transpose(1, 2)  # [1, Tp, 1]
            ts = target_semantic.float().transpose(1, 2)  # [1, Tt, 1]
            p_bias = prompt_phones.float().mean() * 1e-4
            t_bias = target_phones.float().mean() * 1e-4
            fea_ref = (self.proj(ps) + p_bias).transpose(1, 2).repeat_interleave(4, dim=2)
            fea_todo = (self.proj(ts) + t_bias).transpose(1, 2).repeat_interleave(4, dim=2)
            ge = refer_spec[:, :512, :1]
            return fea_ref, fea_todo, ge

    class CfmCond(nn.Module):
        def __init__(self, dit):
            super().__init__()
            self.dit = dit

        def forward(self, prompt_x, condition):
            p = prompt_x.transpose(2, 1)
            pos = self.dit.proj_prompt(p) + self.dit.proj_cond(condition)
            neg = self.dit.proj_prompt(torch.zeros_like(p)) + self.dit.proj_cond(condition)
            return pos, neg

    class CfmStep(nn.Module):
        def __init__(self, dit):
            super().__init__()
            self.dit = dit

        def forward(self, x, t, static):
            x_t = x.transpose(2, 1)
            h = torch.nn.functional.linear(x_t, self.dit.w_pos) + torch.nn.functional.linear(x_t, self.dit.w_neg)
            h = h + static + t.view(1, 1, 1) * self.dit.fp32_buf.view(1, 1, -1)
            return self.dit.proj_out(h).transpose(2, 1)

    class CfmStepMasked(CfmStep):
        def forward(self, x, t, static, mask):
            m = (mask > 0.5).unsqueeze(-1)  # [1, T, 1]
            x_t = x.transpose(2, 1).masked_fill(~m, 0.0)
            st = static.masked_fill(~m, 0.0)
            h = torch.nn.functional.linear(x_t, self.dit.w_pos) + torch.nn.functional.linear(x_t, self.dit.w_neg)
            h = (h + st + t.view(1, 1, 1) * self.dit.fp32_buf.view(1, 1, -1)).masked_fill(~m, 0.0)
            out = self.dit.proj_out(h).masked_fill(~m, 0.0)
            return out.transpose(2, 1)

    class VocoderGraph(nn.Module):
        def __init__(self, gen):
            super().__init__()
            self.gen = gen

        def forward(self, mel):
            return self.gen(mel)

    vits = SyntheticVits().eval()
    gen = SyntheticVocoder().eval()
    wrappers = {
        "RefFrontend": RefFrontend,
        "VqEncoder": VqEncoder,
        "EncpEncoder": EncpEncoder,
        "CfmCond": CfmCond,
        "CfmStep": CfmStep,
        "CfmStepMasked": CfmStepMasked,
        "VocoderGraph": VocoderGraph,
        "torch": torch,
        "F": torch.nn.functional,
    }
    return vits, gen, wrappers


class WriteConfigVerificationTests(unittest.TestCase):
    def test_write_config_records_verified_numeric_check_and_wrapper_check(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v5_write_cfg_") as tmp:
            tmp_path = Path(tmp)
            sovits = tmp_path / "sovits.pth"
            vocoder = tmp_path / "vocoder.pth"
            sovits.write_bytes(b"sovits")
            vocoder.write_bytes(b"vocoder")
            out_dir = tmp_path / "out"
            out_dir.mkdir()

            wrapper_reports = {
                "cfm_upstream_eq_80_pos": 1e-6,
                "cfm_upstream_eq_80_neg": 1e-6,
                "cfm_upstream_eq_173_pos": 1e-6,
                "cfm_upstream_eq_173_neg": 1e-6,
                "cfm_masked_ones_80": 1e-6,
                "cfm_masked_ones_173": 1e-6,
                "cfm_masked_ones_440": 1e-6,
                "cfm_pad_80_to_128": 1e-6,
                "cfm_pad_173_to_192": 1e-6,
                "cfm_pad_173_to_256": 1e-6,
                "cfm_pad_440_to_512": 1e-6,
            }

            cfg_unverified = V.write_config(
                out_dir,
                {},
                {"data": {"sampling_rate": 32000}},
                "v5turbo",
                str(sovits),
                str(vocoder),
                {},
                precision="fp16-weights",
                verify=False,
                wrapper_reports=wrapper_reports,
            )
            eo = cfg_unverified["export_options"]
            self.assertIs(eo["verified"], False)
            self.assertEqual(eo["numeric_check"], {})
            self.assertEqual(set(eo["wrapper_check"].keys()), set(wrapper_reports.keys()))
            self.assertEqual(len(eo["wrapper_check"]), 11)

            cfg_verified = V.write_config(
                out_dir,
                {},
                {"data": {"sampling_rate": 32000}},
                "v5turbo",
                str(sovits),
                str(vocoder),
                {"cfm_step_80": 1.2e-5},
                precision="fp16-weights",
                verify=True,
                wrapper_reports=wrapper_reports,
            )
            eo_ok = cfg_verified["export_options"]
            self.assertIs(eo_ok["verified"], True)
            self.assertEqual(eo_ok["numeric_check"], {"cfm_step_80": 1.2e-5})
            self.assertEqual(set(eo_ok["wrapper_check"].keys()), set(wrapper_reports.keys()))

            cfg_v5dev = V.write_config(
                out_dir,
                {},
                {"data": {"sampling_rate": 32000}},
                "v5dev",
                str(sovits),
                str(vocoder),
                {"cfm_step_80": 1.2e-5},
                precision="fp16-weights",
                verify=True,
                wrapper_reports=wrapper_reports,
            )
            self.assertEqual(cfg_v5dev["model"]["version"], "v5dev")
            self.assertEqual(cfg_v5dev["export_options"]["sample_steps"], 32)
            self.assertAlmostEqual(cfg_v5dev["export_options"]["cfg_rate"], 1.30)


EXPECTED_WRAPPER_CHECK_KEYS = {
    "cfm_upstream_eq_80_pos",
    "cfm_upstream_eq_80_neg",
    "cfm_upstream_eq_173_pos",
    "cfm_upstream_eq_173_neg",
    "cfm_masked_ones_80",
    "cfm_masked_ones_173",
    "cfm_masked_ones_440",
    "cfm_pad_80_to_128",
    "cfm_pad_173_to_192",
    "cfm_pad_173_to_256",
    "cfm_pad_440_to_512",
}


@unittest.skipUnless(HAS_TORCH and HAS_ONNXRUNTIME, "requires torch and onnxruntime")
class ExportV5IntegrationTests(unittest.TestCase):
    def _run_synthetic_export(
        self,
        tmp_dir: Path,
        precision: str,
        cancel_perturbation: bool = False,
        verify: bool = True,
        out_dir: Path | None = None,
        templates_dir: Path | None = None,
        gpt_path: Path | None = None,
        prepared_gpt: dict | None = None,
        model_version: str = "v5turbo",
    ):
        vits, gen, wrappers = _build_synthetic_v5_stack(cancel_perturbation=cancel_perturbation)
        param_snap = {k: v.detach().clone() for k, v in vits.named_parameters()}
        buf_snap = {k: v.detach().clone() for k, v in vits.named_buffers()}

        sovits_file = tmp_dir / "dummy_sovits.pth"
        vocoder_file = tmp_dir / "dummy_vocoder.pth"
        sovits_file.write_bytes(b"synthetic-sovits")
        vocoder_file.write_bytes(b"synthetic-vocoder")
        if out_dir is None:
            out_dir = tmp_dir / f"out_{model_version}_{precision}_{'verified' if verify else 'noverify'}"

        ckpt = {"weight": {}, "config": {"data": {"sampling_rate": 32000}, "model": {"version": model_version}}}
        hps = ckpt["config"]

        patches = [
            mock.patch.object(V, "bootstrap_upstream", return_value=tmp_dir),
            mock.patch.object(V, "detect_version", return_value=model_version),
            mock.patch.object(V, "build_vits", return_value=(vits, hps)),
            mock.patch.object(V, "build_vocoder", return_value=gen),
            mock.patch.object(V, "_make_wrappers", return_value=wrappers),
            mock.patch.object(V, "round_modules_to_fp16", side_effect=AssertionError("must not round vits")),
        ]
        if prepared_gpt is not None:
            patches.append(mock.patch.object(V, "prepare_custom_gpt", return_value=prepared_gpt))

        import contextlib
        with contextlib.ExitStack() as stack:
            mocks = [stack.enter_context(p) for p in patches]
            mock_round = mocks[5]
            result = V.export_v5(
                sovits_path=str(sovits_file),
                vocoder_path=str(vocoder_file),
                out_dir=str(out_dir),
                model_version=model_version,
                templates_dir=str(templates_dir) if templates_dir is not None else None,
                verify=verify,
                ckpt=ckpt,
                precision=precision,
                gpt_path=str(gpt_path) if gpt_path is not None else None,
            )
            mock_round.assert_not_called()

        return result, out_dir, vits, param_snap, buf_snap

    def test_export_v5_preserves_fp32_reference_and_verifies_cfm_masked(self) -> None:
        import torch

        with tempfile.TemporaryDirectory(prefix="v5_export_test_") as tmp:
            result, out_dir, vits, param_snap, buf_snap = self._run_synthetic_export(
                Path(tmp), precision="fp16-weights", cancel_perturbation=False
            )

            # 1. PyTorch reference parameters and buffers are never mutated
            for k, orig in param_snap.items():
                self.assertTrue(torch.equal(dict(vits.named_parameters())[k], orig), f"param {k} mutated")
            for k, orig in buf_snap.items():
                self.assertTrue(torch.equal(dict(vits.named_buffers())[k], orig), f"buffer {k} mutated")

            # 2. config.json contains ORT parity metrics for cfm_step_masked (all-ones + padded) and all subgraphs
            cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertIs(cfg["export_options"]["verified"], True)
            nc = cfg["export_options"]["numeric_check"]
            for required_key in (
                "v5_frontend_32000",
                "vq_encoder_200",
                "encp_fearef_ref_len50",
                "cfm_cond_80",
                "cfm_step_80",
                "cfm_step_masked_ones_80",
                "cfm_step_masked_ones_173",
                "cfm_step_masked_pad_80_to_128",
                "cfm_step_masked_pad_173_to_192",
                "vocoder_60",
            ):
                self.assertIn(required_key, nc, f"missing numeric_check key: {required_key}")

            # Pre-FP16 PyTorch wrapper checks are kept separate in wrapper_check, not numeric_check
            wc = cfg["export_options"]["wrapper_check"]
            self.assertEqual(set(wc.keys()), EXPECTED_WRAPPER_CHECK_KEYS)
            self.assertTrue(set(nc.keys()).isdisjoint(EXPECTED_WRAPPER_CHECK_KEYS))

            # 3. Deliberate FP32-only perturbation produces measurable non-zero drift in fp16-weights mode
            self.assertGreater(nc["cfm_step_80"], 0.0)
            self.assertGreater(nc["cfm_step_masked_ones_80"], 0.0)
            self.assertGreater(nc["cfm_step_masked_pad_80_to_128"], 0.0)

            # 4. fp16_weights_summary is recorded for all 5 compressed subgraphs, excluding skipped subgraphs
            summary = cfg["export_options"]["fp16_weights_summary"]
            self.assertEqual(
                set(summary.keys()),
                {"vq_encoder.onnx", "v5_encp.onnx", "cfm_step.onnx", "cfm_step_masked.onnx", "cfm_cond.onnx"},
            )
            for name, entry in summary.items():
                self.assertIn("converted", entry, name)
                self.assertIn("skipped", entry, name)
                self.assertGreaterEqual(entry["converted"], 0)
                self.assertGreaterEqual(entry["skipped"], 0)

    def test_export_v5_no_verify_leaves_numeric_check_empty_and_records_wrapper_check(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v5_no_verify_test_") as tmp:
            result, out_dir, _, _, _ = self._run_synthetic_export(
                Path(tmp), precision="fp16-weights", cancel_perturbation=False, verify=False
            )

            self.assertIs(result["verified"], False)
            self.assertEqual(result["reports"], {})
            self.assertEqual(set(result["wrapper_reports"].keys()), EXPECTED_WRAPPER_CHECK_KEYS)

            cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            eo = cfg["export_options"]
            self.assertIs(eo["verified"], False)
            self.assertEqual(eo["numeric_check"], {})
            self.assertEqual(set(eo["wrapper_check"].keys()), EXPECTED_WRAPPER_CHECK_KEYS)
            self.assertEqual(len(eo["wrapper_check"]), 11)

    def test_export_v5_fp16_drift_failure_recommends_fp32_and_fp32_passes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v5_drift_fail_") as tmp:
            tmp_path = Path(tmp)
            with self.assertRaises(AssertionError) as ctx:
                self._run_synthetic_export(tmp_path, precision="fp16-weights", cancel_perturbation=True)
            msg = str(ctx.exception)
            self.assertIn("cfm_step.onnx", msg)
            self.assertIn("--precision fp32", msg)

            # Retrying the exact same checkpoint with --precision fp32 succeeds cleanly
            result, out_dir, _, _, _ = self._run_synthetic_export(
                tmp_path, precision="fp32", cancel_perturbation=True
            )
            cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["export_options"]["precision"], "fp32")
            self.assertNotIn("fp16_weights_summary", cfg["export_options"])
            self.assertIn("cfm_step_masked_pad_80_to_128", cfg["export_options"]["numeric_check"])

    def test_verification_failure_leaves_populated_out_dir_byte_identical_and_cleans_stage(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v5_populated_fail_") as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "existing_model"
            out_dir.mkdir()

            # Populate with pre-existing ONNX files, config.json, safetensors, and user files
            preexisting = {
                "v5_frontend.onnx": b"old-frontend-bytes",
                "vq_encoder.onnx": b"old-vq-bytes",
                "v5_encp.onnx": b"old-encp-bytes",
                "cfm_cond.onnx": b"old-cfm-cond-bytes",
                "cfm_step.onnx": b"old-cfm-step-bytes",
                "cfm_step_masked.onnx": b"old-cfm-masked-bytes",
                "vocoder_48k.onnx": b"old-vocoder-bytes",
                "gpt_encoder.onnx": b"old-gpt-enc-bytes",
                "gpt_step.onnx": b"old-gpt-step-bytes",
                "config.json": b'{"model": {"version": "v5turbo"}, "sentinel": "keep-me"}\n',
                "user_ref.wav": b"RIFF-user-audio-payload",
            }
            for name, content in preexisting.items():
                (out_dir / name).write_bytes(content)

            with self.assertRaises(AssertionError) as ctx:
                self._run_synthetic_export(
                    tmp_path,
                    precision="fp16-weights",
                    cancel_perturbation=True,
                    out_dir=out_dir,
                )
            self.assertIn("--precision fp32", str(ctx.exception))

            # Every pre-existing file and config.json must remain byte-identical
            self.assertEqual(sorted(p.name for p in out_dir.iterdir()), sorted(preexisting.keys()))
            for name, expected in preexisting.items():
                self.assertEqual((out_dir / name).read_bytes(), expected, f"{name} was modified on failure")

            # No sibling staging directory left behind
            leftover_staging = [p for p in tmp_path.iterdir() if ".staging_" in p.name]
            self.assertEqual(leftover_staging, [], f"leftover staging dirs: {leftover_staging}")

    def test_failure_on_nonexistent_out_dir_leaves_no_out_dir_or_staging_dir(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v5_nonexistent_fail_") as tmp:
            tmp_path = Path(tmp)
            # 1. Verification failure on a non-existent out_dir (including nested missing parent)
            nested_out = tmp_path / "nested_parent" / "fresh_model"
            with self.assertRaises(AssertionError):
                self._run_synthetic_export(
                    tmp_path,
                    precision="fp16-weights",
                    cancel_perturbation=True,
                    out_dir=nested_out,
                )
            self.assertFalse(nested_out.exists(), "out_dir must not be created on verification failure")
            self.assertFalse(nested_out.parent.exists(), "newly-created empty parent must be cleaned up")
            self.assertEqual([p for p in tmp_path.rglob("*.staging_*")], [])

            # 2. Checkpoint loading failure on a non-existent out_dir
            ckpt_fail_out = tmp_path / "ckpt_fail_model"
            sovits_file = tmp_path / "bad_sovits.pth"
            vocoder_file = tmp_path / "dummy_vocoder.pth"
            sovits_file.write_bytes(b"bad")
            vocoder_file.write_bytes(b"voc")
            with mock.patch.object(V, "bootstrap_upstream", return_value=tmp_path), \
                 mock.patch.object(V, "load_checkpoint", side_effect=RuntimeError("corrupt sovits")):
                with self.assertRaisesRegex(RuntimeError, "corrupt sovits"):
                    V.export_v5(
                        sovits_path=str(sovits_file),
                        vocoder_path=str(vocoder_file),
                        out_dir=str(ckpt_fail_out),
                        model_version="v5turbo",
                    )
            self.assertFalse(ckpt_fail_out.exists(), "out_dir must not be created on checkpoint load failure")
            self.assertEqual([p for p in tmp_path.rglob("*.staging_*")], [])

    def test_reexport_without_gpt_restores_shared_template_gpt_and_preserves_user_files(self) -> None:
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        def _make_tiny_gpt_model(tag_val: float) -> onnx.ModelProto:
            w = np.full((2, 2), tag_val, dtype=np.float32)
            x_in = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])
            y_out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
            node = helper.make_node("MatMul", ["x", "w"], ["y"])
            graph = helper.make_graph(
                [node], "tiny_gpt", [x_in], [y_out], initializer=[numpy_helper.from_array(w, name="w")]
            )
            return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

        with tempfile.TemporaryDirectory(prefix="v5_gpt_reexport_") as tmp:
            tmp_path = Path(tmp)
            tmpl_dir = tmp_path / "templates"
            tmpl_dir.mkdir()
            tmpl_enc = _make_tiny_gpt_model(1.0)
            tmpl_step = _make_tiny_gpt_model(2.0)
            onnx.save(tmpl_enc, str(tmpl_dir / "gpt_encoder.onnx"))
            onnx.save(tmpl_step, str(tmpl_dir / "gpt_step.onnx"))
            (tmpl_dir / "bert.onnx").write_bytes(b"template-bert")
            (tmpl_dir / "ssl.onnx").write_bytes(b"template-ssl")
            (tmpl_dir / "sv_emb.npy").write_bytes(b"template-sv")

            tmpl_enc_bytes = (tmpl_dir / "gpt_encoder.onnx").read_bytes()
            tmpl_step_bytes = (tmpl_dir / "gpt_step.onnx").read_bytes()

            custom_enc = _make_tiny_gpt_model(9.0)
            custom_step = _make_tiny_gpt_model(10.0)
            custom_gpt_ckpt = tmp_path / "custom_voice.ckpt"
            custom_gpt_ckpt.write_bytes(b"custom-gpt-checkpoint")
            prepared_gpt = {
                "gpt_path": str(custom_gpt_ckpt),
                "gpt_symbols": None,
                "encoder_model": custom_enc,
                "step_model": custom_step,
                "encoder_stats": {"matched": 1, "total": 1, "ratio": 1.0},
                "step_stats": {"matched": 1, "total": 1, "ratio": 1.0},
            }

            out_dir = tmp_path / "voice_model"

            # 1. First export with custom --gpt
            self._run_synthetic_export(
                tmp_path,
                precision="fp16-weights",
                cancel_perturbation=False,
                verify=False,
                out_dir=out_dir,
                templates_dir=tmpl_dir,
                gpt_path=custom_gpt_ckpt,
                prepared_gpt=prepared_gpt,
            )
            cfg_custom = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_custom["export_options"]["weights"]["gpt_source"], "custom")
            self.assertNotEqual((out_dir / "gpt_encoder.onnx").read_bytes(), tmpl_enc_bytes)
            self.assertNotEqual((out_dir / "gpt_step.onnx").read_bytes(), tmpl_step_bytes)

            # Place unrelated user files inside out_dir
            user_wav = out_dir / "reference_audio.wav"
            user_note = out_dir / "notes.txt"
            user_wav.write_bytes(b"RIFF-custom-reference-wav")
            user_note.write_text("keep this user note", encoding="utf-8")

            # 2. Re-export into the same out_dir WITHOUT --gpt
            self._run_synthetic_export(
                tmp_path,
                precision="fp16-weights",
                cancel_perturbation=False,
                verify=False,
                out_dir=out_dir,
                templates_dir=tmpl_dir,
                gpt_path=None,
            )

            # GPT files must now match shared templates and config.json must record shared_template
            self.assertEqual((out_dir / "gpt_encoder.onnx").read_bytes(), tmpl_enc_bytes)
            self.assertEqual((out_dir / "gpt_step.onnx").read_bytes(), tmpl_step_bytes)
            cfg_shared = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            weights_cfg = cfg_shared["export_options"]["weights"]
            self.assertEqual(weights_cfg["gpt_source"], "shared_template")
            self.assertNotIn("gpt", weights_cfg)
            self.assertNotIn("gpt_sha256", weights_cfg)

            # Unrelated user files must survive untouched
            self.assertEqual(user_wav.read_bytes(), b"RIFF-custom-reference-wav")
            self.assertEqual(user_note.read_text(encoding="utf-8"), "keep this user note")

            # No leftover staging directories
            self.assertEqual([p for p in tmp_path.iterdir() if ".staging_" in p.name], [])

    def test_export_v5dev_defaults_and_numeric_verification(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v5dev_export_test_") as tmp:
            result, out_dir, _, _, _ = self._run_synthetic_export(
                Path(tmp), precision="fp16-weights", cancel_perturbation=False, model_version="v5dev"
            )
            self.assertIs(result["verified"], True)
            cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["model"]["version"], "v5dev")
            eo = cfg["export_options"]
            self.assertEqual(eo["sample_steps"], 32)
            self.assertAlmostEqual(eo["cfg_rate"], 1.30)
            self.assertIs(eo["verified"], True)
            nc = eo["numeric_check"]
            for required_key in (
                "v5_frontend_32000",
                "vq_encoder_200",
                "encp_fearef_ref_len50",
                "cfm_cond_80",
                "cfm_step_80",
                "cfm_step_masked_ones_80",
                "vocoder_60",
            ):
                self.assertIn(required_key, nc, f"missing numeric_check key: {required_key}")

    def test_reexport_v5_removes_stale_safetensors_and_obsolete_v2_onnx(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v5_stale_cleanup_") as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "populated_v2_model"
            out_dir.mkdir()

            stale_files = [
                "sovits.onnx",
                "sovits.safetensors",
                "vq_encoder.safetensors",
                "gpt_encoder.safetensors",
                "gpt_step.safetensors",
                "cfm_step.safetensors",
                "vocoder.safetensors",
            ]
            for name in stale_files:
                (out_dir / name).write_bytes(b"stale-" + name.encode("ascii"))
            (out_dir / "config.json").write_text('{"model": {"version": "v2ProPlus"}}\n', encoding="utf-8")

            user_files = {
                "user_ref.wav": b"RIFF-keep-audio",
                "custom.safetensors": b"keep-custom-st",
                "extra_user.onnx": b"keep-custom-onnx",
            }
            for name, payload in user_files.items():
                (out_dir / name).write_bytes(payload)

            self._run_synthetic_export(
                tmp_path,
                precision="fp16-weights",
                cancel_perturbation=False,
                verify=False,
                out_dir=out_dir,
            )

            for name in stale_files:
                self.assertFalse((out_dir / name).exists(), f"stale file should be removed: {name}")

            for v5_file in (
                "v5_frontend.onnx",
                "vq_encoder.onnx",
                "v5_encp.onnx",
                "cfm_cond.onnx",
                "cfm_step.onnx",
                "cfm_step_masked.onnx",
                "vocoder_48k.onnx",
                "config.json",
            ):
                self.assertTrue((out_dir / v5_file).is_file(), f"missing V5 file: {v5_file}")

            for name, payload in user_files.items():
                self.assertEqual((out_dir / name).read_bytes(), payload, f"user file modified: {name}")

            self.assertEqual([p for p in tmp_path.iterdir() if ".staging_" in p.name], [])


class PublishStagedFilesTests(unittest.TestCase):
    def test_stale_managed_artifacts_deleted_before_config_json_replaced(self) -> None:
        with tempfile.TemporaryDirectory(prefix="publish_stale_order_") as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "model"
            out_dir.mkdir()
            stage_dir = tmp_path / ".model.staging_test"
            stage_dir.mkdir()

            stale_files = list(V.MANAGED_SAFETENSORS_FILES) + ["sovits.onnx"]
            for name in stale_files:
                (out_dir / name).write_bytes(b"old-managed")
            (out_dir / "config.json").write_text('{"old": true}\n', encoding="utf-8")

            user_files = {
                "notes.txt": b"user note",
                "custom.safetensors": b"user safetensors",
                "custom_graph.onnx": b"user onnx",
            }
            for name, payload in user_files.items():
                (out_dir / name).write_bytes(payload)

            for name in (
                "v5_frontend.onnx",
                "vq_encoder.onnx",
                "v5_encp.onnx",
                "cfm_cond.onnx",
                "cfm_step.onnx",
                "cfm_step_masked.onnx",
                "vocoder_48k.onnx",
            ):
                (stage_dir / name).write_bytes(b"new-" + name.encode("ascii"))
            (stage_dir / "config.json").write_text('{"new": true}\n', encoding="utf-8")

            real_replace = os.replace
            replaced_order: list[str] = []
            stale_present_at_config_replace: list[str] = []

            def spy_replace(src, dst):
                dst_path = Path(dst)
                replaced_order.append(dst_path.name)
                if dst_path.name == "config.json":
                    for stale_name in stale_files:
                        if (out_dir / stale_name).exists():
                            stale_present_at_config_replace.append(stale_name)
                return real_replace(src, dst)

            with mock.patch.object(os, "replace", side_effect=spy_replace):
                V._publish_staged_files(stage_dir, out_dir)

            self.assertEqual(replaced_order[-1], "config.json")
            self.assertEqual(
                stale_present_at_config_replace,
                [],
                f"stale artifacts were still present when config.json was replaced: {stale_present_at_config_replace}",
            )
            for name in stale_files:
                self.assertFalse((out_dir / name).exists(), f"stale artifact still exists: {name}")
            for name, payload in user_files.items():
                self.assertEqual((out_dir / name).read_bytes(), payload, f"user file altered: {name}")
            self.assertEqual(json.loads((out_dir / "config.json").read_text(encoding="utf-8")), {"new": True})


def _make_v5_ckpt(declared_version: str | None = None) -> dict:
    """Create a minimal V5 checkpoint dict compatible with V.detect_version."""
    model_cfg = {}
    if declared_version is not None:
        model_cfg["version"] = declared_version
    return {
        "weight": {
            "cfm.estimator.proj_out.weight": np.zeros((100, 1024), dtype=np.float32),
            "ssl_proj.weight": np.zeros((768, 768, 2), dtype=np.float32),
        },
        "config": {"model": model_cfg},
    }


class VerifyV5StreamingOptionTests(unittest.TestCase):
    def test_reference_precision_option_defaults_to_fp32(self) -> None:
        for mod in (S, P):
            with self.subTest(module=mod.__name__):
                parser = mod.build_arg_parser()
                args_default = parser.parse_args([])
                self.assertEqual(args_default.reference_precision, "fp32")
                self.assertFalse(mod.should_round_reference_to_fp16("fp16-weights", args_default.reference_precision))

                args_match = parser.parse_args(["--reference-precision", "match-export"])
                self.assertEqual(args_match.reference_precision, "match-export")
                self.assertTrue(mod.should_round_reference_to_fp16("fp16-weights", args_match.reference_precision))
                self.assertFalse(mod.should_round_reference_to_fp16("fp32", args_match.reference_precision))

                args_alias = parser.parse_args(["--reference_precision", "fp32"])
                self.assertEqual(args_alias.reference_precision, "fp32")
                self.assertFalse(mod.should_round_reference_to_fp16("fp16-weights", args_alias.reference_precision))

    def test_model_version_cli_flag_defaults_to_none_and_accepts_aliases(self) -> None:
        for mod in (S, P):
            with self.subTest(module=mod.__name__):
                parser = mod.build_arg_parser()
                self.assertIsNone(parser.parse_args([]).model_version)
                self.assertEqual(parser.parse_args(["--model-version", "v5dev"]).model_version, "v5dev")
                self.assertEqual(parser.parse_args(["--model_version", "v5turbo"]).model_version, "v5turbo")

    def test_model_version_resolution_precedence(self) -> None:
        for mod in (S, P):
            with self.subTest(module=mod.__name__), tempfile.TemporaryDirectory(prefix="v5_ver_") as tmp:
                model_dir = Path(tmp)
                cfg_path = model_dir / "config.json"

                # 1. CLI flag overrides config.json and checkpoint metadata
                cfg_path.write_text(json.dumps({"model": {"version": "v5turbo"}}), encoding="utf-8")
                ckpt_turbo = _make_v5_ckpt("v5turbo")
                self.assertEqual(
                    mod.resolve_model_version(ckpt_turbo, model_dir, cli_version="v5dev"),
                    "v5dev",
                )

                # 2. config.json model.version overrides checkpoint metadata when CLI flag is omitted
                cfg_path.write_text(json.dumps({"model": {"version": "v5dev"}}), encoding="utf-8")
                self.assertEqual(
                    mod.resolve_model_version(ckpt_turbo, model_dir, cli_version=None),
                    "v5dev",
                )

                # 3. Checkpoint metadata is used when config.json omits model.version
                cfg_path.write_text(json.dumps({"export_options": {"precision": "fp16-weights"}}), encoding="utf-8")
                ckpt_dev = _make_v5_ckpt("v5dev")
                self.assertEqual(
                    mod.resolve_model_version(ckpt_dev, model_dir, cli_version=None),
                    "v5dev",
                )

                # 4. Missing config.json passes None -> uses checkpoint metadata or falls back to v5turbo
                cfg_path.unlink()
                self.assertEqual(
                    mod.resolve_model_version(ckpt_dev, model_dir, cli_version=None),
                    "v5dev",
                )
                ckpt_undeclared = _make_v5_ckpt(None)
                with self.assertLogs(V.log, level="WARNING"):
                    self.assertEqual(
                        mod.resolve_model_version(ckpt_undeclared, model_dir, cli_version=None),
                        "v5turbo",
                    )


class V5CheckpointNormalizationTests(unittest.TestCase):
    def test_load_checkpoint_unwraps_state_dict_strips_prefixes_and_preserves_metadata(self) -> None:
        raw_ckpt = {
            "state_dict": {
                "module._orig_mod.cfm.estimator.proj_out.weight": np.zeros((100, 1024), dtype=np.float32),
                "_orig_mod.module.ssl_proj.weight": np.zeros((768, 768, 2), dtype=np.float32),
                "module.enc_p.proj.weight": np.ones((4, 4), dtype=np.float32),
                "_orig_mod.quantizer.weight": np.ones((2, 2), dtype=np.float32),
            },
            "config": {"model": {"version": "v5dev"}, "data": {"n_speakers": 1}},
            "symbol_to_id": {"a": 0, "b": 1},
            "iteration": 42,
        }
        with tempfile.TemporaryDirectory(prefix="v5_ckpt_norm_") as tmp:
            ckpt_path = Path(tmp) / "wrapped_v5.pth"
            ckpt_path.write_bytes(b"stub")
            with mock.patch("_safe_torch_load.safe_torch_load", return_value=raw_ckpt):
                loaded = V.load_checkpoint(str(ckpt_path))

        self.assertIn("weight", loaded)
        self.assertNotIn("state_dict", loaded)
        self.assertEqual(loaded["config"], raw_ckpt["config"])
        self.assertEqual(loaded["symbol_to_id"], raw_ckpt["symbol_to_id"])
        self.assertEqual(loaded["iteration"], 42)
        self.assertEqual(
            set(loaded["weight"].keys()),
            {
                "cfm.estimator.proj_out.weight",
                "ssl_proj.weight",
                "enc_p.proj.weight",
                "quantizer.weight",
            },
        )
        self.assertEqual(V.detect_version(loaded), "v5dev")

    def test_detect_version_handles_wrapped_and_prefixed_raw_checkpoints(self) -> None:
        proj_out = np.zeros((100, 1024), dtype=np.float32)
        ssl_proj = np.zeros((768, 768, 2), dtype=np.float32)

        cases = [
            (
                "state_dict_module_prefix",
                {
                    "state_dict": {
                        "module.cfm.estimator.proj_out.weight": proj_out,
                        "module.ssl_proj.weight": ssl_proj,
                    },
                    "config": {"model": {"version": "v5turbo"}},
                },
                "v5turbo",
            ),
            (
                "state_dict_orig_mod_prefix",
                {
                    "state_dict": {
                        "_orig_mod.cfm.estimator.proj_out.weight": proj_out,
                        "_orig_mod.ssl_proj.weight": ssl_proj,
                    },
                    "config": {"model": {"version": "v5dev"}},
                },
                "v5dev",
            ),
            (
                "weight_stacked_prefixes",
                {
                    "weight": {
                        "module._orig_mod.cfm.estimator.proj_out.weight": proj_out,
                        "_orig_mod.module.ssl_proj.weight": ssl_proj,
                    },
                    "config": {"model": {"version": "v5dev"}},
                },
                "v5dev",
            ),
            (
                "flat_prefixed_dict",
                {
                    "module._orig_mod.cfm.estimator.proj_out.weight": proj_out,
                    "_orig_mod.ssl_proj.weight": ssl_proj,
                },
                "v5turbo",
            ),
        ]

        for label, ckpt, expected in cases:
            with self.subTest(case=label):
                if label == "flat_prefixed_dict":
                    with self.assertLogs(V.log, level="WARNING"):
                        self.assertEqual(V.detect_version(ckpt), expected)
                else:
                    self.assertEqual(V.detect_version(ckpt), expected)

        # Prefixed v3/v4 checkpoints must still be rejected as unsupported
        v3v4_prefixed = {
            "state_dict": {
                "module._orig_mod.cfm.estimator.proj_out.weight": proj_out,
                "module._orig_mod.ssl_proj.weight": ssl_proj,
                "module._orig_mod.cfm.estimator.d_embed.weight": np.zeros((16, 16), dtype=np.float32),
            },
            "config": {},
        }
        with self.assertRaises(V.UnsupportedCheckpointVersionError):
            V.detect_version(v3v4_prefixed)

    def test_build_vits_normalizes_state_dict_and_stacked_prefixes(self) -> None:
        loaded_sd_holder: dict = {}

        class _FakeVits:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.kwargs = kwargs
                self.eval_called = False

            def load_state_dict(self, sd, strict=False):
                loaded_sd_holder["sd"] = dict(sd)
                expected_keys = {"cfm.estimator.proj_out.weight", "ssl_proj.weight"}
                missing = sorted(expected_keys - set(sd.keys()))
                unexpected = sorted(set(sd.keys()) - expected_keys)
                return missing, unexpected

            def eval(self):
                self.eval_called = True
                return self

            def parameters(self):
                return []

        raw_ckpt = {
            "state_dict": {
                "module._orig_mod.cfm.estimator.proj_out.weight": np.zeros((100, 1024), dtype=np.float32),
                "_orig_mod.module.ssl_proj.weight": np.zeros((768, 768, 2), dtype=np.float32),
            },
            "config": {
                "data": {"filter_length": 2048, "hop_length": 640, "n_speakers": 0},
                "model": {"version": "v5dev"},
                "train": {"segment_size": 20480},
            },
        }
        fake_up = {"torch": None, "SynthesizerTrnV3": _FakeVits}
        with mock.patch.object(V, "_import_upstream", return_value=fake_up):
            vits, hps = V.build_vits(raw_ckpt, "v5dev")

        self.assertTrue(vits.eval_called)
        self.assertEqual(hps, raw_ckpt["config"])
        self.assertEqual(
            set(loaded_sd_holder["sd"].keys()),
            {"cfm.estimator.proj_out.weight", "ssl_proj.weight"},
        )

    def test_v2_converter_auto_detects_wrapped_prefixed_v5_checkpoint(self) -> None:
        import v2_converter

        raw_ckpt = {
            "state_dict": {
                "module._orig_mod.cfm.estimator.proj_out.weight": np.zeros((100, 1024), dtype=np.float32),
                "_orig_mod.module.ssl_proj.weight": np.zeros((768, 768, 2), dtype=np.float32),
            },
            "config": {"model": {"version": "v5turbo"}},
        }
        with tempfile.TemporaryDirectory(prefix="v5_autodetect_") as tmp:
            root = Path(tmp)
            sovits = root / "wrapped_v5.pth"
            sovits.write_bytes(b"stub")
            tmpl = root / "templates"
            tmpl.mkdir()
            out_dir = root / "out"

            with mock.patch("_safe_torch_load.safe_torch_load", return_value=raw_ckpt), mock.patch.object(
                v2_converter, "_resolve_templates", return_value=tmpl
            ), mock.patch.object(v2_converter, "convert_v2") as mock_convert_v2:
                with self.assertRaises(SystemExit) as ctx:
                    v2_converter.main(["--sovits", str(sovits), "--templates", str(tmpl), "--out", str(out_dir)])
                # Parser exits with code 2 because V5 was detected and --vocoder is required,
                # proving it did NOT fall back to V2.
                self.assertEqual(ctx.exception.code, 2)
                mock_convert_v2.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
