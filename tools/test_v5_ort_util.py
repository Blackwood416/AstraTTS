#!/usr/bin/env python3
"""Unit tests for tools/v5_ort_util.py and V5 split-CFM contract parity."""

from __future__ import annotations

import ast
import importlib.util
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import v5_ort_util as U  # noqa: E402
import verify_v5_pipeline  # noqa: E402


@dataclass(frozen=True)
class _NodeArg:
    name: str


class _FakeSession:
    def __init__(self, input_names, output_names, fn):
        self._inputs = [_NodeArg(n) for n in input_names]
        self._outputs = [_NodeArg(n) for n in output_names]
        self._fn = fn
        self.calls: list[dict[str, np.ndarray]] = []

    def get_inputs(self):
        return list(self._inputs)

    def get_outputs(self):
        return list(self._outputs)

    def run(self, _output_names, feed):
        self.calls.append({k: np.array(v, copy=True) for k, v in feed.items()})
        return self._fn(feed)


def _extract_v5_export_io(export_py: Path) -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
    """Parse _export(..., str(out / '<name>.onnx'), inputs, outputs, ...) calls in v5_export.py."""
    tree = ast.parse(export_py.read_text(encoding="utf-8"), filename=str(export_py))
    found: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    var_to_onnx: dict[str, str] = {}

    def _onnx_name_from_expr(node: ast.AST) -> str | None:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "str":
            if len(node.args) == 1:
                return _onnx_name_from_expr(node.args[0])
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, str):
                return node.right.value
        if isinstance(node, ast.Name) and node.id in var_to_onnx:
            return var_to_onnx[node.id]
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = _onnx_name_from_expr(node.value)
            if name and name.endswith(".onnx"):
                var_to_onnx[node.targets[0].id] = name

    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_export"):
            continue
        if len(node.args) < 5:
            continue
        onnx_name = _onnx_name_from_expr(node.args[2])
        if onnx_name is None:
            continue
        inputs = tuple(ast.literal_eval(node.args[3]))
        outputs = tuple(ast.literal_eval(node.args[4]))
        found[onnx_name] = (inputs, outputs)
    return found


def _make_linear_sessions(*, masked: bool = False, mel_ch: int = 4, static_ch: int = 4):
    """Create deterministic mock cfm_cond and cfm_step sessions for exact ODE math checks."""

    def cond_fn(feed):
        prompt_x = feed["prompt_x"]  # [1, mel_ch, T]
        condition = feed["condition"]  # [1, T, C]
        cond_proj = condition[:, :, :static_ch]  # [1, T, static_ch]
        static = prompt_x.transpose(0, 2, 1) * np.float32(0.5) + cond_proj
        negative_static = cond_proj * np.float32(0.25)
        return [static.astype(np.float32), negative_static.astype(np.float32)]

    def step_fn(feed):
        x = feed["x"]  # [1, mel_ch, T]
        t = feed["t"]  # [1]
        static = feed["static"].transpose(0, 2, 1)  # [1, mel_ch, T]
        vel = x * np.float32(0.1) + static + t.reshape(1, 1, 1)
        if masked:
            vel = vel * feed["mask"][:, None, :]
        return [vel.astype(np.float32)]

    cond_sess = _FakeSession(U.CFM_COND_INPUTS, U.CFM_COND_OUTPUTS, cond_fn)
    step_inputs = U.CFM_STEP_MASKED_INPUTS if masked else U.CFM_STEP_INPUTS
    step_sess = _FakeSession(step_inputs, U.CFM_STEP_OUTPUTS, step_fn)
    return cond_sess, step_sess


class V5ExporterContractTests(unittest.TestCase):
    def test_runner_constants_match_v5_export_py(self):
        export_py = _TOOLS_DIR / "converter" / "v5_export.py"
        exported = _extract_v5_export_io(export_py)

        self.assertIn("cfm_cond.onnx", exported)
        self.assertIn("cfm_step.onnx", exported)
        self.assertIn("cfm_step_masked.onnx", exported)

        self.assertEqual(exported["cfm_cond.onnx"], (U.CFM_COND_INPUTS, U.CFM_COND_OUTPUTS))
        self.assertEqual(exported["cfm_step.onnx"], (U.CFM_STEP_INPUTS, U.CFM_STEP_OUTPUTS))
        self.assertEqual(
            exported["cfm_step_masked.onnx"],
            (U.CFM_STEP_MASKED_INPUTS, U.CFM_STEP_OUTPUTS),
        )

    def test_all_four_scripts_use_shared_runner_without_legacy_feed(self):
        scripts = (
            "verify_v5_pipeline.py",
            "verify_v5_streaming.py",
            "v5_make_fixture.py",
            "v5_make_stream_fixture.py",
        )
        for name in scripts:
            text = (_TOOLS_DIR / name).read_text(encoding="utf-8")
            self.assertIn("V5CfmRunner", text, f"{name} should use V5CfmRunner")
            self.assertNotIn("cfm_feed", text, f"{name} must not reference legacy cfm_feed")

    def test_verify_v5_pipeline_cli_supports_steps_and_cfg(self):
        parser = verify_v5_pipeline.build_arg_parser()
        default_args = parser.parse_args([])
        self.assertEqual(default_args.steps, 4)
        self.assertAlmostEqual(default_args.cfg, 0.0)

        dev_args = parser.parse_args(["--steps", "8", "--cfg", "1.3"])
        self.assertEqual(dev_args.steps, 8)
        self.assertAlmostEqual(dev_args.cfg, 1.3)


class V5CfmRunnerValidationTests(unittest.TestCase):
    def test_rejects_legacy_four_input_cfm_step(self):
        cond_sess, _ = _make_linear_sessions()
        legacy_step = _FakeSession(
            ("x", "prompt_x", "t", "condition"),
            ("velocity",),
            lambda _feed: [np.zeros((1, 4, 5), dtype=np.float32)],
        )
        with self.assertRaisesRegex(ValueError, "cfm_step"):
            U.V5CfmRunner(cond_sess, legacy_step, mel_channels=4)

    def test_rejects_mismatched_cfm_cond_inputs_and_outputs(self):
        _, step_sess = _make_linear_sessions()
        bad_inputs = _FakeSession(("prompt_x",), U.CFM_COND_OUTPUTS, lambda _feed: [])
        with self.assertRaisesRegex(ValueError, "cfm_cond"):
            U.V5CfmRunner(bad_inputs, step_sess, mel_channels=4)

        bad_outputs = _FakeSession(
            U.CFM_COND_INPUTS, ("negative_static", "static"), lambda _feed: []
        )
        with self.assertRaisesRegex(ValueError, "cfm_cond"):
            U.V5CfmRunner(bad_outputs, step_sess, mel_channels=4)

    def test_missing_files_in_model_dir_fail_fast(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError, "cfm_cond.onnx"):
                U.V5CfmRunner.from_model_dir(root)

            (root / "cfm_cond.onnx").write_bytes(b"")
            with self.assertRaisesRegex(FileNotFoundError, "cfm_step.onnx"):
                U.V5CfmRunner.from_model_dir(root)

            with self.assertRaisesRegex(FileNotFoundError, "cfm_step_masked.onnx"):
                U.V5CfmRunner.from_model_dir(root, step_model="cfm_step_masked.onnx")

    def test_passing_mask_to_unmasked_session_raises(self):
        cond_sess, step_sess = _make_linear_sessions(masked=False, mel_ch=4, static_ch=4)
        runner = U.V5CfmRunner(cond_sess, step_sess, mel_channels=4)
        cond = np.zeros((1, 6, 8), dtype=np.float32)
        prompt = np.zeros((1, 4, 2), dtype=np.float32)
        noise = np.zeros((1, 4, 6), dtype=np.float32)
        mask = np.ones((1, 6), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "mask"):
            runner.run(cond, prompt, steps=2, cfg=0.0, noise=noise, mask=mask)

    def test_invalid_run_arguments_raise(self):
        cond_sess, step_sess = _make_linear_sessions(masked=False, mel_ch=4, static_ch=4)
        runner = U.V5CfmRunner(cond_sess, step_sess, mel_channels=4)
        cond = np.zeros((1, 6, 8), dtype=np.float32)
        prompt = np.zeros((1, 4, 2), dtype=np.float32)
        noise = np.zeros((1, 4, 6), dtype=np.float32)

        with self.assertRaises(ValueError):
            runner.run(cond, prompt, steps=0, cfg=0.0, noise=noise)
        with self.assertRaises(ValueError):
            runner.run(cond, np.zeros((1, 4, 7), dtype=np.float32), steps=2, cfg=0.0, noise=noise)
        with self.assertRaises(ValueError):
            runner.run(cond, prompt, steps=2, cfg=0.0, noise=np.zeros((1, 4, 5), dtype=np.float32))


class V5CfmRunnerMathTests(unittest.TestCase):
    def _reference_euler(self, cond_sess, step_sess, cond, prompt, noise, steps, cfg, mask=None):
        frames = cond.shape[1]
        prompt_len = prompt.shape[2]
        mel_ch = prompt.shape[1]
        prompt_x = np.zeros((1, mel_ch, frames), dtype=np.float32)
        prompt_x[:, :, :prompt_len] = prompt
        static, neg_static = cond_sess._fn({"prompt_x": prompt_x, "condition": cond})
        x = noise.astype(np.float32).reshape(1, mel_ch, frames) * np.float32(U.V5_TEMPERATURE)
        x[:, :, :prompt_len] = 0.0
        step = np.float32(1.0 / steps)
        for i in range(steps):
            t = np.array([np.float32(i) * step], dtype=np.float32)
            feed = {"x": x, "t": t, "static": static}
            if mask is not None:
                feed["mask"] = mask
            v = step_sess._fn(feed)[0]
            if cfg > U.CFG_EPSILON:
                neg_feed = {"x": x, "t": t, "static": neg_static}
                if mask is not None:
                    neg_feed["mask"] = mask
                vneg = step_sess._fn(neg_feed)[0]
                v = v + np.float32(cfg) * (v - vneg)
            x = x + step * v
            x[:, :, :prompt_len] = 0.0
        return x

    def test_unmasked_euler_no_cfg_and_prompt_zeroing(self):
        rng = np.random.default_rng(7)
        cond_sess, step_sess = _make_linear_sessions(masked=False, mel_ch=4, static_ch=4)
        runner = U.V5CfmRunner(cond_sess, step_sess, mel_channels=4)

        cond = rng.standard_normal((1, 6, 8)).astype(np.float32)
        prompt = rng.standard_normal((1, 4, 2)).astype(np.float32)
        noise = rng.standard_normal((1, 4, 6)).astype(np.float32)
        noise_copy = noise.copy()

        out_full = runner.run(cond, prompt, steps=4, cfg=0.0, noise=noise, slice_prompt=False)
        expected_full = self._reference_euler(cond_sess, step_sess, cond, prompt, noise_copy, 4, 0.0)

        # Caller's noise array must not be mutated.
        np.testing.assert_array_equal(noise, noise_copy)
        # cfm_cond called once, cfm_step called 4 times (no negative branch).
        self.assertEqual(len(cond_sess.calls), 1)
        self.assertEqual(len(step_sess.calls), 4)
        # Prompt padding checked in cfm_cond input.
        np.testing.assert_array_equal(cond_sess.calls[0]["prompt_x"][:, :, :2], prompt)
        np.testing.assert_array_equal(cond_sess.calls[0]["prompt_x"][:, :, 2:], 0.0)
        # Prompt region stays zero in every step and final output.
        for call in step_sess.calls:
            np.testing.assert_array_equal(call["x"][:, :, :2], 0.0)
        np.testing.assert_array_equal(out_full[:, :, :2], 0.0)
        np.testing.assert_allclose(out_full, expected_full, rtol=1e-6, atol=1e-6)

        # 2D noise + default slice_prompt=True matches sliced expected output.
        out_sliced = runner.run(cond, prompt, steps=4, cfg=0.0, noise=noise[0])
        self.assertEqual(out_sliced.shape, (1, 4, 4))
        np.testing.assert_allclose(out_sliced, expected_full[:, :, 2:], rtol=1e-6, atol=1e-6)

    def test_cfg_threshold_and_blending(self):
        rng = np.random.default_rng(19)
        cond = rng.standard_normal((1, 5, 8)).astype(np.float32)
        prompt = rng.standard_normal((1, 4, 2)).astype(np.float32)
        noise = rng.standard_normal((4, 5)).astype(np.float32)

        # At exact threshold 1e-5, CFG negative branch must NOT run.
        cond_sess_eq, step_sess_eq = _make_linear_sessions(masked=False, mel_ch=4, static_ch=4)
        runner_eq = U.V5CfmRunner(cond_sess_eq, step_sess_eq, mel_channels=4)
        runner_eq.run(cond, prompt, steps=3, cfg=1e-5, noise=noise)
        self.assertEqual(len(cond_sess_eq.calls), 1)
        self.assertEqual(len(step_sess_eq.calls), 3)

        # Above threshold (cfg=1.3), CFG negative branch runs on every step using negative_static.
        cond_sess, step_sess = _make_linear_sessions(masked=False, mel_ch=4, static_ch=4)
        runner = U.V5CfmRunner(cond_sess, step_sess, mel_channels=4)
        out = runner.run(cond, prompt, steps=4, cfg=1.3, noise=noise)
        expected = self._reference_euler(cond_sess, step_sess, cond, prompt, noise, 4, 1.3)[:, :, 2:]

        self.assertEqual(len(cond_sess.calls), 1)
        self.assertEqual(len(step_sess.calls), 8)
        np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)

        # Confirm positive/negative static tensors alternate per step.
        static, neg_static = cond_sess._fn(cond_sess.calls[0])
        for i in range(4):
            np.testing.assert_array_equal(step_sess.calls[2 * i]["static"], static)
            np.testing.assert_array_equal(step_sess.calls[2 * i + 1]["static"], neg_static)

    def test_masked_runner_default_and_custom_mask(self):
        rng = np.random.default_rng(23)
        cond = rng.standard_normal((1, 6, 8)).astype(np.float32)
        prompt = rng.standard_normal((1, 4, 2)).astype(np.float32)
        noise = rng.standard_normal((1, 4, 6)).astype(np.float32)

        # Default mask=None -> all ones [1, T].
        cond_sess, step_sess = _make_linear_sessions(masked=True, mel_ch=4, static_ch=4)
        runner = U.V5CfmRunner(cond_sess, step_sess, mel_channels=4)
        self.assertTrue(runner.uses_mask)
        out_default = runner.run(cond, prompt, steps=2, cfg=0.0, noise=noise)
        ones_mask = np.ones((1, 6), dtype=np.float32)
        expected_default = self._reference_euler(
            cond_sess, step_sess, cond, prompt, noise, 2, 0.0, mask=ones_mask
        )[:, :, 2:]
        np.testing.assert_allclose(out_default, expected_default, rtol=1e-6, atol=1e-6)
        for call in step_sess.calls:
            np.testing.assert_array_equal(call["mask"], ones_mask)

        # Custom 1D mask forwarded to both positive and negative CFG calls.
        cond_sess2, step_sess2 = _make_linear_sessions(masked=True, mel_ch=4, static_ch=4)
        runner2 = U.V5CfmRunner(cond_sess2, step_sess2, mel_channels=4)
        custom_mask = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float32)
        out_custom = runner2.run(cond, prompt, steps=2, cfg=1.2, noise=noise, mask=custom_mask)
        expected_custom = self._reference_euler(
            cond_sess2, step_sess2, cond, prompt, noise, 2, 1.2, mask=custom_mask.reshape(1, 6)
        )[:, :, 2:]
        self.assertEqual(len(step_sess2.calls), 4)
        for call in step_sess2.calls:
            np.testing.assert_array_equal(call["mask"], custom_mask.reshape(1, 6))
        np.testing.assert_allclose(out_custom, expected_custom, rtol=1e-6, atol=1e-6)


_HAS_ORT_AND_ONNX = (
    importlib.util.find_spec("onnx") is not None
    and importlib.util.find_spec("onnxruntime") is not None
)


@unittest.skipUnless(_HAS_ORT_AND_ONNX, "onnx and onnxruntime are required for ORT graph tests")
class V5CfmRunnerOnnxRuntimeTests(unittest.TestCase):
    @staticmethod
    def _write_synthetic_models(model_dir: Path, mel_ch: int = 4) -> None:
        import onnx
        from onnx import TensorProto, helper

        # cfm_cond.onnx:
        #   static = Transpose(prompt_x, [0, 2, 1]) + condition
        #   negative_static = condition
        cond_graph = helper.make_graph(
            nodes=[
                helper.make_node("Transpose", ["prompt_x"], ["px_t"], perm=[0, 2, 1]),
                helper.make_node("Add", ["px_t", "condition"], ["static"]),
                helper.make_node("Identity", ["condition"], ["negative_static"]),
            ],
            name="cfm_cond_test",
            inputs=[
                helper.make_tensor_value_info("prompt_x", TensorProto.FLOAT, [1, mel_ch, "frames"]),
                helper.make_tensor_value_info("condition", TensorProto.FLOAT, [1, "frames", mel_ch]),
            ],
            outputs=[
                helper.make_tensor_value_info("static", TensorProto.FLOAT, [1, "frames", mel_ch]),
                helper.make_tensor_value_info("negative_static", TensorProto.FLOAT, [1, "frames", mel_ch]),
            ],
        )
        onnx.save(
            helper.make_model(cond_graph, opset_imports=[helper.make_opsetid("", 18)]),
            model_dir / "cfm_cond.onnx",
        )

        # cfm_step.onnx:
        #   velocity = x + Transpose(static, [0, 2, 1]) + Reshape(t, [1, 1, 1])
        t_shape = helper.make_tensor("t_shape", TensorProto.INT64, [3], [1, 1, 1])
        step_graph = helper.make_graph(
            nodes=[
                helper.make_node("Transpose", ["static"], ["st_t"], perm=[0, 2, 1]),
                helper.make_node("Reshape", ["t", "t_shape"], ["t_3d"]),
                helper.make_node("Add", ["x", "st_t"], ["x_plus_st"]),
                helper.make_node("Add", ["x_plus_st", "t_3d"], ["velocity"]),
            ],
            name="cfm_step_test",
            inputs=[
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, mel_ch, "frames"]),
                helper.make_tensor_value_info("t", TensorProto.FLOAT, [1]),
                helper.make_tensor_value_info("static", TensorProto.FLOAT, [1, "frames", mel_ch]),
            ],
            outputs=[
                helper.make_tensor_value_info("velocity", TensorProto.FLOAT, [1, mel_ch, "frames"]),
            ],
            initializer=[t_shape],
        )
        onnx.save(
            helper.make_model(step_graph, opset_imports=[helper.make_opsetid("", 18)]),
            model_dir / "cfm_step.onnx",
        )

        # cfm_step_masked.onnx:
        #   velocity = (x + Transpose(static, [0, 2, 1]) + Reshape(t, [1, 1, 1])) * Unsqueeze(mask, 1)
        axes_1 = helper.make_tensor("axes_1", TensorProto.INT64, [1], [1])
        masked_graph = helper.make_graph(
            nodes=[
                helper.make_node("Transpose", ["static"], ["st_t"], perm=[0, 2, 1]),
                helper.make_node("Reshape", ["t", "t_shape"], ["t_3d"]),
                helper.make_node("Add", ["x", "st_t"], ["x_plus_st"]),
                helper.make_node("Add", ["x_plus_st", "t_3d"], ["vel_raw"]),
                helper.make_node("Unsqueeze", ["mask", "axes_1"], ["mask_3d"]),
                helper.make_node("Mul", ["vel_raw", "mask_3d"], ["velocity"]),
            ],
            name="cfm_step_masked_test",
            inputs=[
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, mel_ch, "frames"]),
                helper.make_tensor_value_info("t", TensorProto.FLOAT, [1]),
                helper.make_tensor_value_info("static", TensorProto.FLOAT, [1, "frames", mel_ch]),
                helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, "frames"]),
            ],
            outputs=[
                helper.make_tensor_value_info("velocity", TensorProto.FLOAT, [1, mel_ch, "frames"]),
            ],
            initializer=[t_shape, axes_1],
        )
        onnx.save(
            helper.make_model(masked_graph, opset_imports=[helper.make_opsetid("", 18)]),
            model_dir / "cfm_step_masked.onnx",
        )

    def test_from_model_dir_runs_real_ort_unmasked_and_masked(self):
        import onnxruntime as ort

        rng = np.random.default_rng(101)
        mel_ch, frames, prompt_len = 4, 6, 2
        cond = rng.standard_normal((1, frames, mel_ch)).astype(np.float32)
        prompt = rng.standard_normal((1, mel_ch, prompt_len)).astype(np.float32)
        noise = rng.standard_normal((1, mel_ch, frames)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_synthetic_models(root, mel_ch=mel_ch)

            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            runner = U.V5CfmRunner.from_model_dir(root, session_options=so, mel_channels=mel_ch)
            self.assertFalse(runner.uses_mask)

            out_unmasked = runner.run(cond, prompt, steps=4, cfg=1.3, noise=noise)
            self.assertEqual(out_unmasked.shape, (1, mel_ch, frames - prompt_len))
            self.assertTrue(np.isfinite(out_unmasked).all())

            masked_runner = U.V5CfmRunner.from_model_dir(
                root, step_model="cfm_step_masked.onnx", mel_channels=mel_ch
            )
            self.assertTrue(masked_runner.uses_mask)
            out_masked_default = masked_runner.run(cond, prompt, steps=4, cfg=1.3, noise=noise)
            np.testing.assert_allclose(out_masked_default, out_unmasked, rtol=1e-5, atol=1e-5)

            # Zeroing the last frame via mask should keep that frame at initial noise * temperature.
            mask = np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 0.0]], dtype=np.float32)
            out_masked_pad = masked_runner.run(
                cond, prompt, steps=4, cfg=1.3, noise=noise, mask=mask
            )
            np.testing.assert_allclose(
                out_masked_pad[:, :, -1],
                noise[:, :, -1] * np.float32(U.V5_TEMPERATURE),
                rtol=1e-6,
                atol=1e-6,
            )

    @staticmethod
    def _write_full_v5_synthetic_dir(model_dir: Path) -> None:
        import json
        import onnx
        from onnx import TensorProto, helper

        # 1. v5_encp.onnx: returns deterministic fea_ref [1, 512, Tp*4], fea_todo [1, 512, Tt*4], ge [1, 512, 1]
        c_zero_f = helper.make_tensor("c_zero_f", TensorProto.FLOAT, [1], [0.0])
        c_512 = helper.make_tensor("c_512", TensorProto.INT64, [1], [512])
        c_1 = helper.make_tensor("c_1", TensorProto.INT64, [1], [1])
        c_4 = helper.make_tensor("c_4", TensorProto.INT64, [1], [4])
        c_idx2 = helper.make_tensor("c_idx2", TensorProto.INT64, [1], [2])
        ge_val = helper.make_tensor("ge_val", TensorProto.FLOAT, [1, 512, 1], [0.0] * 512)

        encp_graph = helper.make_graph(
            nodes=[
                helper.make_node("Shape", ["prompt_semantic"], ["ps_shape"]),
                helper.make_node("Gather", ["ps_shape", "c_idx2"], ["tp"], axis=0),
                helper.make_node("Mul", ["tp", "c_4"], ["tp4"]),
                helper.make_node("Concat", ["c_1", "c_512", "tp4"], ["fea_ref_shape"], axis=0),
                helper.make_node("ConstantOfShape", ["fea_ref_shape"], ["fea_ref"], value=c_zero_f),
                helper.make_node("Shape", ["target_semantic"], ["ts_shape"]),
                helper.make_node("Gather", ["ts_shape", "c_idx2"], ["tt"], axis=0),
                helper.make_node("Mul", ["tt", "c_4"], ["tt4"]),
                helper.make_node("Concat", ["c_1", "c_512", "tt4"], ["fea_todo_shape"], axis=0),
                helper.make_node("ConstantOfShape", ["fea_todo_shape"], ["fea_todo"], value=c_zero_f),
                helper.make_node("Identity", ["ge_val"], ["ge"]),
            ],
            name="v5_encp_test",
            inputs=[
                helper.make_tensor_value_info("prompt_semantic", TensorProto.INT64, [1, 1, "tp"]),
                helper.make_tensor_value_info("prompt_phones", TensorProto.INT64, [1, "tp2"]),
                helper.make_tensor_value_info("target_semantic", TensorProto.INT64, [1, 1, "tt"]),
                helper.make_tensor_value_info("target_phones", TensorProto.INT64, [1, "tt2"]),
                helper.make_tensor_value_info("refer_spec", TensorProto.FLOAT, [1, 1025, "tr"]),
            ],
            outputs=[
                helper.make_tensor_value_info("fea_ref", TensorProto.FLOAT, [1, 512, "fea_ref_len"]),
                helper.make_tensor_value_info("fea_todo", TensorProto.FLOAT, [1, 512, "fea_todo_len"]),
                helper.make_tensor_value_info("ge", TensorProto.FLOAT, [1, 512, 1]),
            ],
            initializer=[c_512, c_1, c_4, c_idx2, ge_val],
        )
        onnx.save(
            helper.make_model(encp_graph, opset_imports=[helper.make_opsetid("", 18)]),
            model_dir / "v5_encp.onnx",
        )

        # 2. cfm_cond.onnx: static = Transpose(prompt_x) + condition[:, :, :100]; negative_static = condition[:, :, :100]
        s_start = helper.make_tensor("s_start", TensorProto.INT64, [1], [0])
        s_end = helper.make_tensor("s_end", TensorProto.INT64, [1], [100])
        s_axis = helper.make_tensor("s_axis", TensorProto.INT64, [1], [2])
        cond_graph = helper.make_graph(
            nodes=[
                helper.make_node("Slice", ["condition", "s_start", "s_end", "s_axis"], ["cond100"]),
                helper.make_node("Transpose", ["prompt_x"], ["px_t"], perm=[0, 2, 1]),
                helper.make_node("Add", ["px_t", "cond100"], ["static"]),
                helper.make_node("Identity", ["cond100"], ["negative_static"]),
            ],
            name="cfm_cond_full_test",
            inputs=[
                helper.make_tensor_value_info("prompt_x", TensorProto.FLOAT, [1, 100, "frames"]),
                helper.make_tensor_value_info("condition", TensorProto.FLOAT, [1, "frames", 512]),
            ],
            outputs=[
                helper.make_tensor_value_info("static", TensorProto.FLOAT, [1, "frames", 100]),
                helper.make_tensor_value_info("negative_static", TensorProto.FLOAT, [1, "frames", 100]),
            ],
            initializer=[s_start, s_end, s_axis],
        )
        onnx.save(
            helper.make_model(cond_graph, opset_imports=[helper.make_opsetid("", 18)]),
            model_dir / "cfm_cond.onnx",
        )

        # 3. cfm_step.onnx: velocity = x + Transpose(static) + Reshape(t, [1, 1, 1])
        t_shape = helper.make_tensor("t_shape", TensorProto.INT64, [3], [1, 1, 1])
        step_graph = helper.make_graph(
            nodes=[
                helper.make_node("Transpose", ["static"], ["st_t"], perm=[0, 2, 1]),
                helper.make_node("Reshape", ["t", "t_shape"], ["t_3d"]),
                helper.make_node("Add", ["x", "st_t"], ["x_plus_st"]),
                helper.make_node("Add", ["x_plus_st", "t_3d"], ["velocity"]),
            ],
            name="cfm_step_full_test",
            inputs=[
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 100, "frames"]),
                helper.make_tensor_value_info("t", TensorProto.FLOAT, [1]),
                helper.make_tensor_value_info("static", TensorProto.FLOAT, [1, "frames", 100]),
            ],
            outputs=[
                helper.make_tensor_value_info("velocity", TensorProto.FLOAT, [1, 100, "frames"]),
            ],
            initializer=[t_shape],
        )
        onnx.save(
            helper.make_model(step_graph, opset_imports=[helper.make_opsetid("", 18)]),
            model_dir / "cfm_step.onnx",
        )

        # 4. vocoder_48k.onnx: audio [1, 1, mel_frames * 480]
        c_480 = helper.make_tensor("c_480", TensorProto.INT64, [1], [480])
        voc_graph = helper.make_graph(
            nodes=[
                helper.make_node("Shape", ["mel"], ["m_shape"]),
                helper.make_node("Gather", ["m_shape", "c_idx2"], ["m_len"], axis=0),
                helper.make_node("Mul", ["m_len", "c_480"], ["n_samples"]),
                helper.make_node("Concat", ["c_1", "c_1", "n_samples"], ["a_shape"], axis=0),
                helper.make_node("ConstantOfShape", ["a_shape"], ["audio"], value=c_zero_f),
            ],
            name="vocoder_48k_test",
            inputs=[helper.make_tensor_value_info("mel", TensorProto.FLOAT, [1, 100, "mel_frames"])],
            outputs=[helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 1, "n_samples"])],
            initializer=[c_1, c_idx2, c_480],
        )
        onnx.save(
            helper.make_model(voc_graph, opset_imports=[helper.make_opsetid("", 18)]),
            model_dir / "vocoder_48k.onnx",
        )

        (model_dir / "config.json").write_text(
            json.dumps({"export_options": {"precision": "fp32"}}), encoding="utf-8"
        )

    def test_fixture_generators_run_end_to_end_on_split_cfm_dir(self):
        import json
        import v5_make_fixture
        import v5_make_stream_fixture

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_dir = root / "models"
            models_dir.mkdir()
            self._write_full_v5_synthetic_dir(models_dir)

            pipe_out = root / "pipe_fixture"
            rc = v5_make_fixture.main(["--models", str(models_dir), "--out", str(pipe_out)])
            self.assertEqual(rc, 0)
            pipe_manifest = json.loads((pipe_out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(pipe_manifest["scenarios"]), 2)
            for sc in pipe_manifest["scenarios"]:
                self.assertTrue((pipe_out / sc["dir"] / "expected_audio.f32").is_file())

            stream_out = root / "stream_fixture"
            rc_s = v5_make_stream_fixture.main([
                "--models", str(models_dir),
                "--out", str(stream_out),
                "--tokens", "80",
                "--steps", "4",
                "--cfg", "1.3",
            ])
            self.assertEqual(rc_s, 0)
            stream_manifest = json.loads((stream_out / "manifest.json").read_text(encoding="utf-8"))
            self.assertGreater(len(stream_manifest["noise_files"]), 0)
            self.assertTrue((stream_out / "expected_audio.f32").is_file())
            self.assertTrue((stream_out / "mu_0.f32").is_file())
            self.assertTrue((stream_out / "prompt_0.f32").is_file())
            self.assertTrue((stream_out / "mel_0.f32").is_file())


if __name__ == "__main__":
    unittest.main()
