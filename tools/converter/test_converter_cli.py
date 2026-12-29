#!/usr/bin/env python3
"""Unit tests for converter orchestration, deprecation forwarding, and mock-based CLI validation (no torch required)."""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import io
import json
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from safetensors import safe_open

_CONVERTER_DIR = str(Path(__file__).resolve().parent)
_TOOLS_DIR = str(Path(__file__).resolve().parent.parent)
for _p in (_CONVERTER_DIR, _TOOLS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import native_safetensors  # noqa: E402
import pack_v5_ci_fixtures  # noqa: E402
import v5_converter  # noqa: E402
import v5_export  # noqa: E402


class _FakeTensor:
    """Lightweight numpy-backed stand-in for torch.Tensor in torch-free CI."""

    def __init__(self, array: np.ndarray) -> None:
        self._arr = np.asarray(array)

    @property
    def dtype(self):
        return self._arr.dtype

    @property
    def shape(self):
        return self._arr.shape

    def detach(self) -> "_FakeTensor":
        return self

    def cpu(self) -> "_FakeTensor":
        return self

    def contiguous(self) -> "_FakeTensor":
        return _FakeTensor(np.ascontiguousarray(self._arr))

    def float(self) -> "_FakeTensor":
        return _FakeTensor(self._arr.astype(np.float32))

    def numpy(self) -> np.ndarray:
        return self._arr


def _make_fake_torch() -> types.ModuleType:
    mod = types.ModuleType("torch")
    mod.Tensor = _FakeTensor
    mod.float32 = np.dtype(np.float32)
    mod.float16 = np.dtype(np.float16)
    mod.load = mock.MagicMock(side_effect=AssertionError("unexpected torch.load call"))
    return mod


@contextlib.contextmanager
def _import_with_fake_torch(module_name: str, *, block_safetensors_torch: bool = False):
    """Import a torch-dependent converter module using a fake torch stub and clean up afterward."""
    fake_torch = _make_fake_torch()
    saved: dict[str, object] = {}
    targets = ["torch", module_name]
    if block_safetensors_torch:
        targets.append("safetensors.torch")
    for name in targets:
        if name in sys.modules:
            saved[name] = sys.modules[name]
    sys.modules["torch"] = fake_torch
    sys.modules.pop(module_name, None)
    if block_safetensors_torch:
        # Force fallback to _safetensors_compat.save_file without importing real torch.
        sys.modules["safetensors.torch"] = None  # type: ignore[assignment]
    try:
        loaded = importlib.import_module(module_name)
        yield loaded, fake_torch
    finally:
        for name in targets:
            if name in saved:
                sys.modules[name] = saved[name]  # type: ignore[assignment]
            else:
                sys.modules.pop(name, None)


class NativeSafetensorsOrchestrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_native_orch_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_detect_format_all_branches(self) -> None:
        d_v2 = self.root / "d_v2"
        d_v2.mkdir()
        (d_v2 / "sovits.onnx").write_bytes(b"x")
        self.assertEqual(native_safetensors.detect_format(d_v2, None, "auto"), "v2")
        self.assertEqual(native_safetensors.detect_format(d_v2, None, "v5"), "v5")
        with self.assertRaises(ValueError):
            native_safetensors.detect_format(d_v2, None, "v9")

        d_v5 = self.root / "d_v5"
        d_v5.mkdir()
        (d_v5 / "cfm_step.onnx").write_bytes(b"x")
        self.assertEqual(native_safetensors.detect_format(d_v5, None, "auto"), "v5")

        d_nested_v2 = self.root / "d_nested_v2"
        d_nested_v2.mkdir()
        (d_nested_v2 / "config.json").write_text(
            json.dumps({"model": {"version": "v2ProPlus"}, "data": {"sampling_rate": 32000}}),
            encoding="utf-8",
        )
        self.assertEqual(native_safetensors.detect_format(d_nested_v2, None, "auto"), "v2")

        d_nested_v5turbo = self.root / "d_nested_v5turbo"
        d_nested_v5turbo.mkdir()
        (d_nested_v5turbo / "config.json").write_text(
            json.dumps({"model": {"version": "v5turbo"}, "data": {"sampling_rate": 32000}}),
            encoding="utf-8",
        )
        self.assertEqual(native_safetensors.detect_format(d_nested_v5turbo, None, "auto"), "v5")

        d_nested_v5dev = self.root / "d_nested_v5dev"
        d_nested_v5dev.mkdir()
        (d_nested_v5dev / "config.json").write_text(
            json.dumps({"model": {"version": "v5dev"}, "data": {"sampling_rate": 32000}}),
            encoding="utf-8",
        )
        self.assertEqual(native_safetensors.detect_format(d_nested_v5dev, None, "auto"), "v5")

        # Nested model.version takes precedence over flat fallbacks
        d_nested_precedence = self.root / "d_nested_precedence"
        d_nested_precedence.mkdir()
        (d_nested_precedence / "config.json").write_text(
            json.dumps({"model": {"version": "v2ProPlus"}, "version": "v5turbo"}),
            encoding="utf-8",
        )
        self.assertEqual(native_safetensors.detect_format(d_nested_precedence, None, "auto"), "v2")

        # Legacy flat fallback keys remain supported when model.version is absent
        d_cfg_v5 = self.root / "d_cfg_v5"
        d_cfg_v5.mkdir()
        (d_cfg_v5 / "config.json").write_text(json.dumps({"version": "v5turbo"}), encoding="utf-8")
        self.assertEqual(native_safetensors.detect_format(d_cfg_v5, None, "auto"), "v5")

        d_cfg_v2 = self.root / "d_cfg_v2"
        d_cfg_v2.mkdir()
        (d_cfg_v2 / "config.json").write_text(json.dumps({"model_version": "v2ProPlus"}), encoding="utf-8")
        self.assertEqual(native_safetensors.detect_format(d_cfg_v2, None, "auto"), "v2")

        d_cfg_opt = self.root / "d_cfg_opt"
        d_cfg_opt.mkdir()
        (d_cfg_opt / "config.json").write_text(json.dumps({"export_options": {"model_version": "v5dev"}}), encoding="utf-8")
        self.assertEqual(native_safetensors.detect_format(d_cfg_opt, None, "auto"), "v5")

        d_empty = self.root / "d_empty"
        d_empty.mkdir()
        with self.assertRaises(ValueError):
            native_safetensors.detect_format(d_empty, None, "auto")

    def test_resolve_source_and_ensure_sv_emb(self) -> None:
        model_dir = self.root / "m"
        tmpl_dir = self.root / "t"
        model_dir.mkdir()
        tmpl_dir.mkdir()
        (tmpl_dir / "ssl.onnx").write_bytes(b"ssl")
        (tmpl_dir / "vocoder.pth").write_bytes(b"voc")
        (tmpl_dir / "sv_emb.npy").write_bytes(b"sv")

        self.assertEqual(native_safetensors.resolve_source("ssl", model_dir, tmpl_dir, None), (tmpl_dir / "ssl.onnx").resolve())
        self.assertEqual(native_safetensors.resolve_source("vocoder", model_dir, tmpl_dir, None), (tmpl_dir / "vocoder.pth").resolve())

        explicit_voc = self.root / "custom_voc.pth"
        explicit_voc.write_bytes(b"custom")
        self.assertEqual(native_safetensors.resolve_source("vocoder", model_dir, tmpl_dir, explicit_voc), explicit_voc.resolve())

        with self.assertRaises(FileNotFoundError):
            native_safetensors.resolve_source("bert", model_dir, tmpl_dir, None)
        with self.assertRaises(FileNotFoundError):
            native_safetensors.resolve_source("vocoder", model_dir, None, None)

        with self.assertRaises(FileNotFoundError):
            native_safetensors.ensure_sv_emb(model_dir, tmpl_dir)
        copied = native_safetensors.ensure_sv_emb(model_dir, tmpl_dir, allow_template_fallback=True)
        self.assertEqual(copied, model_dir / "sv_emb.npy")
        self.assertEqual(copied.read_bytes(), b"sv")

        d_no_sv = self.root / "no_sv"
        d_no_sv.mkdir()
        with self.assertRaises(FileNotFoundError):
            native_safetensors.ensure_sv_emb(d_no_sv, None)

    def test_convert_part_and_main_cli_error_paths(self) -> None:
        src = self.root / "ssl.onnx"
        src.write_bytes(b"dummy")
        out = self.root / "ssl.safetensors"

        # Subprocess returns non-zero -> RuntimeError
        with mock.patch.object(native_safetensors.subprocess, "run", return_value=mock.Mock(returncode=2)), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "conversion failed"):
                native_safetensors.convert_part("ssl", src, out)

        # Subprocess succeeds but leaves no output -> RuntimeError
        with mock.patch.object(native_safetensors.subprocess, "run", return_value=mock.Mock(returncode=0)), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "produced no output"):
                native_safetensors.convert_part("ssl", src, out)

        # Unknown --only part -> ValueError
        d = self.root / "bad_only"
        d.mkdir()
        with self.assertRaisesRegex(ValueError, "unknown converter parts"):
            native_safetensors.convert_model(d, fmt="v2", only=["nonexistent"])

        # main() returns 1 on missing model directory
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            rc = native_safetensors.main(["--model-dir", str(self.root / "does_not_exist"), "--format", "v2"])
        self.assertEqual(rc, 1)
        self.assertIn("ERROR", stderr.getvalue())


    def test_detect_format_nested_model_version_and_malformed_config(self) -> None:
        for name, version, expected in (
            ("nested_v2", "v2ProPlus", "v2"),
            ("nested_v5turbo", "v5turbo", "v5"),
            ("nested_v5dev", "v5dev", "v5"),
        ):
            d = self.root / name
            d.mkdir()
            (d / "config.json").write_text(
                json.dumps({"model": {"version": version}}),
                encoding="utf-8",
            )
            self.assertEqual(native_safetensors.detect_format(d, None, "auto"), expected)

        # config["model"]["version"] takes precedence over legacy top-level keys
        d_prec = self.root / "nested_precedence"
        d_prec.mkdir()
        (d_prec / "config.json").write_text(
            json.dumps({"model": {"version": "v2ProPlus"}, "version": "v5turbo"}),
            encoding="utf-8",
        )
        self.assertEqual(native_safetensors.detect_format(d_prec, None, "auto"), "v2")

        # Malformed JSON, non-dict roots, non-dict model/export_options, and unknown versions raise ValueError
        bad_configs = {
            "malformed_json": "{not valid json",
            "list_root": json.dumps(["v5turbo"]),
            "str_root": json.dumps("v5turbo"),
            "non_dict_model": json.dumps({"model": "v5turbo"}),
            "non_dict_export_opts": json.dumps({"export_options": "v5dev"}),
            "unknown_nested_version": json.dumps({"model": {"version": "v9"}}),
        }
        for name, payload in bad_configs.items():
            d = self.root / name
            d.mkdir()
            (d / "config.json").write_text(payload, encoding="utf-8")
            with self.assertRaises(ValueError, msg=f"expected ValueError for {name}"):
                native_safetensors.detect_format(d, None, "auto")

    def test_allow_unsafe_pickle_cli_and_part_forwarding(self) -> None:
        model_dir = self.root / "v5_model"
        model_dir.mkdir()

        # Default CLI invocation keeps allow_unsafe_pickle=False
        with mock.patch.object(native_safetensors, "convert_model", return_value=[]) as mock_conv:
            rc = native_safetensors.main(["--model-dir", str(model_dir), "--format", "v5"])
        self.assertEqual(rc, 0)
        self.assertFalse(mock_conv.call_args.kwargs["allow_unsafe_pickle"])

        # Explicit --allow-unsafe-pickle forwards allow_unsafe_pickle=True
        with mock.patch.object(native_safetensors, "convert_model", return_value=[]) as mock_conv:
            rc = native_safetensors.main([
                "--model-dir", str(model_dir),
                "--format", "v5",
                "--allow-unsafe-pickle",
            ])
        self.assertEqual(rc, 0)
        self.assertTrue(mock_conv.call_args.kwargs["allow_unsafe_pickle"])

        # convert_part forwards --allow-unsafe-pickle only to vocoder, never to other parts
        def _fake_run(cmd, **_kwargs):
            out_idx = cmd.index("--output") + 1
            Path(cmd[out_idx]).write_bytes(b"ok")
            return mock.Mock(returncode=0)

        voc_src = model_dir / "vocoder.pth"
        voc_src.write_bytes(b"voc")
        ssl_src = model_dir / "ssl.onnx"
        ssl_src.write_bytes(b"ssl")
        (model_dir / "config.json").write_text(
            json.dumps({"model": {"version": "v5turbo"}}),
            encoding="utf-8",
        )

        # Default convert_part on vocoder does NOT pass --allow-unsafe-pickle
        with mock.patch.object(native_safetensors.subprocess, "run", side_effect=_fake_run) as mock_run, \
                contextlib.redirect_stdout(io.StringIO()):
            native_safetensors.convert_part("vocoder", voc_src, model_dir / "vocoder.safetensors")
        self.assertNotIn("--allow-unsafe-pickle", mock_run.call_args[0][0])

        # convert_part with allow_unsafe_pickle=True passes flag to vocoder only
        with mock.patch.object(native_safetensors.subprocess, "run", side_effect=_fake_run) as mock_run, \
                contextlib.redirect_stdout(io.StringIO()):
            native_safetensors.convert_part(
                "vocoder", voc_src, model_dir / "vocoder.safetensors", allow_unsafe_pickle=True
            )
            voc_cmd = mock_run.call_args[0][0]
            native_safetensors.convert_part(
                "ssl", ssl_src, model_dir / "ssl.safetensors", allow_unsafe_pickle=True
            )
            ssl_cmd = mock_run.call_args[0][0]
        self.assertIn("--allow-unsafe-pickle", voc_cmd)
        self.assertNotIn("--allow-unsafe-pickle", ssl_cmd)

        # End-to-end main -> convert_model -> convert_part with nested config.json detection
        with mock.patch.object(native_safetensors.subprocess, "run", side_effect=_fake_run) as mock_run, \
                contextlib.redirect_stdout(io.StringIO()):
            rc = native_safetensors.main([
                "--model-dir", str(model_dir),
                "--only", "ssl,vocoder",
                "--skip-verify",
                "--allow-unsafe-pickle",
            ])
        self.assertEqual(rc, 0)
        self.assertEqual(mock_run.call_count, 2)
        cmds_by_script = {Path(call[0][0][1]).name: call[0][0] for call in mock_run.call_args_list}
        self.assertNotIn("--allow-unsafe-pickle", cmds_by_script["ssl_safetensors.py"])
        self.assertIn("--allow-unsafe-pickle", cmds_by_script["v5_vocoder_safetensors.py"])

    def test_main_cli_strict_flags(self) -> None:
        model_dir = self.root / "strict_cli_model"
        model_dir.mkdir()

        # Default (neither --strict nor --no-strict) forwards strict=None.
        with mock.patch.object(native_safetensors, "convert_model", return_value=[]) as mock_conv:
            rc = native_safetensors.main(["--model-dir", str(model_dir), "--format", "v5"])
        self.assertEqual(rc, 0)
        self.assertIsNone(mock_conv.call_args.kwargs["strict"])

        # --strict forwards strict=True.
        with mock.patch.object(native_safetensors, "convert_model", return_value=[]) as mock_conv:
            rc = native_safetensors.main(["--model-dir", str(model_dir), "--format", "v2", "--strict"])
        self.assertEqual(rc, 0)
        self.assertIs(mock_conv.call_args.kwargs["strict"], True)

        # --no-strict forwards strict=False.
        with mock.patch.object(native_safetensors, "convert_model", return_value=[]) as mock_conv:
            rc = native_safetensors.main(["--model-dir", str(model_dir), "--format", "v5", "--no-strict"])
        self.assertEqual(rc, 0)
        self.assertIs(mock_conv.call_args.kwargs["strict"], False)

        # Passing both --strict and --no-strict fails argument parsing.
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                native_safetensors.main(["--model-dir", str(model_dir), "--strict", "--no-strict"])
        self.assertEqual(ctx.exception.code, 2)



class V5ConverterDeprecationTests(unittest.TestCase):
    def test_convert_v5_forwards_to_v5_export_and_warns(self) -> None:
        with mock.patch.object(v5_export, "export_v5", return_value={"ok": True}) as mock_export:
            with self.assertLogs("v5_converter", level="WARNING") as logs:
                result = v5_converter.convert_v5(
                    sovits_path="s.pth",
                    vocoder_path="v.pth",
                    out_dir="out",
                    model_version="v5turbo",
                    templates_dir="tmpl",
                    upstream_dir="up",
                    verify=False,
                    precision="fp32",
                )
        self.assertEqual(result, {"ok": True})
        self.assertTrue(any("已废弃" in msg for msg in logs.output))
        mock_export.assert_called_once_with(
            sovits_path="s.pth",
            vocoder_path="v.pth",
            out_dir="out",
            model_version="v5turbo",
            templates_dir="tmpl",
            upstream_dir="up",
            verify=False,
            precision="fp32",
        )

    def test_create_test_v5_model_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            v5_converter.create_test_v5_model("unused")

    def test_main_cli_forwarding_and_validation(self) -> None:
        with mock.patch.object(v5_converter, "convert_v5", return_value={}) as mock_conv:
            rc = v5_converter.main([
                "--sovits", "s.pth",
                "--vocoder", "v.pth",
                "--out", "o",
                "--model_version", "v5dev",
                "--no_verify",
            ])
        self.assertEqual(rc, 0)
        mock_conv.assert_called_once_with("s.pth", "v.pth", "o", "v5dev", None, None, False)

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                v5_converter.main(["--sovits", "s.pth"])
        self.assertEqual(ctx.exception.code, 2)


class V1ConverterMockCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_v1_cli_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_load_weights_and_helpers_without_torch(self) -> None:
        with _import_with_fake_torch("v1_converter") as (v1, fake_torch):
            # HParams recursive dict wrapping
            hp = v1.HParams(data={"sr": 32000}, name="v1")
            self.assertEqual(hp["data"]["sr"], 32000)
            self.assertIn("name", hp)
            self.assertGreater(len(v1.get_t2s_keys()), 200)
            self.assertGreater(len(v1.get_vits_keys()), 100)

            # Missing file -> FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                v1.load_weights(str(self.root / "missing.pth"), "SoVITS")

            # Empty file -> ValueError
            empty = self.root / "empty.pth"
            empty.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "EMPTY"):
                v1.load_weights(str(empty), "SoVITS")

            # Valid PK file -> unwraps 'weight'
            pk = self.root / "valid.pth"
            pk.write_bytes(b"PK\x03\x04payload")
            fake_torch.load.side_effect = None
            fake_torch.load.return_value = {"weight": {"a": 1}}
            self.assertEqual(v1.load_weights(str(pk), "SoVITS"), {"a": 1})

            # Missing PK header -> patches BytesIO in-memory and unwraps 'state_dict'
            no_pk = self.root / "nopk.ckpt"
            no_pk.write_bytes(b"XXpayload")
            fake_torch.load.return_value = {"state_dict": {"b": 2}}
            self.assertEqual(v1.load_weights(str(no_pk), "GPT"), {"b": 2})
            called_arg = fake_torch.load.call_args[0][0]
            self.assertTrue(hasattr(called_arg, "read"))


class V2ConverterMockCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_v2_cli_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_cli_validation_and_v5_dispatch_without_torch(self) -> None:
        with _import_with_fake_torch("v2_converter") as (v2, _fake_torch):
            tmpl = self.root / "templates"
            tmpl.mkdir()

            # Missing --templates directory -> parser.error (SystemExit 2)
            with mock.patch.object(sys, "argv", ["v2_converter.py", "--sovits", "s.pth", "--out", str(self.root / "o"),
                                                "--templates", str(self.root / "missing_tmpl"), "--model_version", "v5turbo"]), \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    v2.main()
            self.assertEqual(ctx.exception.code, 2)

            # v5 without --vocoder -> parser.error (SystemExit 2)
            with mock.patch.object(sys, "argv", ["v2_converter.py", "--sovits", "s.pth", "--out", str(self.root / "o"),
                                                "--templates", str(tmpl), "--model_version", "v5turbo"]), \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    v2.main()
            self.assertEqual(ctx.exception.code, 2)

            # v2 without --gpt -> parser.error (SystemExit 2)
            with mock.patch.object(sys, "argv", ["v2_converter.py", "--sovits", "s.pth", "--out", str(self.root / "o"),
                                                "--templates", str(tmpl)]), \
                    mock.patch.object(v5_export, "load_checkpoint", side_effect=ValueError("not v5")), \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    v2.main()
            self.assertEqual(ctx.exception.code, 2)

            # v5 with --vocoder and --no_native -> forwards to v5_export.export_v5 and skips native_safetensors
            with mock.patch.object(sys, "argv", ["v2_converter.py", "--sovits", "s.pth", "--vocoder", "v.pth",
                                                "--out", str(self.root / "o"), "--templates", str(tmpl),
                                                "--model_version", "v5turbo", "--no_native"]), \
                    mock.patch.object(v5_export, "load_checkpoint", return_value={"weight": {}}), \
                    mock.patch.object(v5_export, "export_v5") as mock_export, \
                    mock.patch.object(native_safetensors, "convert_model") as mock_native:
                v2.main()
            mock_export.assert_called_once()
            mock_native.assert_not_called()

            # load_checkpoint missing file -> FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                v2.load_checkpoint(str(self.root / "missing.pth"))

    def test_blocks_output_targeting_templates_dir_in_cli_and_direct_calls(self) -> None:
        with _import_with_fake_torch("v2_converter") as (v2, _fake_torch):
            tmpl = self.root / "models_v2" / "default"
            tmpl.mkdir(parents=True)
            sentinel = tmpl / "config.json"
            sentinel.write_text('{"template": true}', encoding="utf-8")

            # Exact match, trailing separator, and relative traversal via CLI -> parser.error (SystemExit 2)
            out_candidates = [
                str(tmpl),
                str(tmpl) + "/",
                str(tmpl / ".." / "default"),
            ]
            symlink_out = self.root / "models_v2" / "default_link"
            try:
                symlink_out.symlink_to(tmpl, target_is_directory=True)
                out_candidates.append(str(symlink_out))
            except (OSError, NotImplementedError):
                symlink_out = None

            for out_arg in out_candidates:
                stderr = io.StringIO()
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "v2_converter.py",
                        "--sovits", "s.pth",
                        "--vocoder", "v.pth",
                        "--out", out_arg,
                        "--templates", str(tmpl),
                        "--model_version", "v5turbo",
                    ],
                ), mock.patch.object(v5_export, "export_v5") as mock_export, \
                        contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as ctx:
                        v2.main()
                self.assertEqual(ctx.exception.code, 2, msg=f"out={out_arg}")
                mock_export.assert_not_called()

                # Direct convert_v2 call raises ValueError before touching files
                with self.assertRaises(ValueError):
                    v2.convert_v2("g.ckpt", "s.pth", out_arg, templates_dir=str(tmpl))

            # Case-insensitive platform normalization (e.g. macOS darwin / Windows normcase)
            upper_out = str(tmpl.parent / "Default")
            with mock.patch.object(v2.sys, "platform", "darwin"):
                self.assertTrue(v2.is_same_directory_path(upper_out, str(tmpl)))
                with self.assertRaises(ValueError):
                    v2.convert_v2("g.ckpt", "s.pth", upper_out, templates_dir=str(tmpl))

            # Non-matching sibling directory is allowed by the path equality helper
            self.assertFalse(v2.is_same_directory_path(str(tmpl.parent / "custom_voice"), str(tmpl)))
            # Template sentinel file must remain untouched
            self.assertEqual(sentinel.read_text(encoding="utf-8"), '{"template": true}')


class V5ExportMockCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_v5_export_cli_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_find_upstream_copy_shared_and_cli(self) -> None:
        fake_upstream = self.root / "GPT-SoVITS-upstream"
        (fake_upstream / "GPT_SoVITS" / "module").mkdir(parents=True)
        (fake_upstream / "GPT_SoVITS" / "module" / "models.py").write_text("# stub", encoding="utf-8")
        self.assertEqual(v5_export.find_upstream(str(fake_upstream)), fake_upstream.resolve())

        with mock.patch.dict("os.environ", {"GPT_SOVITS_UPSTREAM": "", "TEMP": "", "TMP": "", "TMPDIR": ""}, clear=False):
            with self.assertRaises(FileNotFoundError):
                v5_export.find_upstream(str(self.root / "missing_upstream"))

        # copy_shared_models
        tmpl = self.root / "tmpl"
        out = self.root / "out"
        tmpl.mkdir()
        out.mkdir()
        (tmpl / "ssl.onnx").write_bytes(b"ssl_bytes")
        v5_export.copy_shared_models(tmpl, out)
        self.assertEqual((out / "ssl.onnx").read_bytes(), b"ssl_bytes")
        with self.assertRaises(FileNotFoundError):
            v5_export.copy_shared_models(self.root / "missing_tmpl", out)

        # CLI argument validation & forwarding
        with mock.patch.object(v5_export, "export_v5") as mock_export:
            rc = v5_export.main([
                "--sovits", "s.pth",
                "--vocoder", "v.pth",
                "--out", str(out),
                "--model_version", "v5turbo",
                "--precision", "fp32",
                "--no_verify",
            ])
        self.assertEqual(rc, 0)
        self.assertEqual(mock_export.call_args.kwargs["precision"], "fp32")
        self.assertFalse(mock_export.call_args.kwargs["verify"])

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                v5_export.main(["--sovits", "s.pth", "--vocoder", "v.pth", "--out", str(out), "--precision", "int4"])
        self.assertEqual(ctx.exception.code, 2)

    def test_export_v5_and_cli_block_templates_dir_overwrite(self) -> None:
        tmpl = self.root / "models_v2" / "default"
        tmpl.mkdir(parents=True)
        sentinel = tmpl / "config.json"
        sentinel.write_text('{"template": true}', encoding="utf-8")

        out_candidates = [
            str(tmpl),
            str(tmpl) + "/",
            str(tmpl / ".." / "default"),
        ]
        symlink_out = self.root / "models_v2" / "default_link"
        try:
            symlink_out.symlink_to(tmpl, target_is_directory=True)
            out_candidates.append(str(symlink_out))
        except (OSError, NotImplementedError):
            symlink_out = None

        for out_arg in out_candidates:
            # Direct export_v5 raises ValueError before touching files or bootstrapping upstream
            with self.assertRaises(ValueError):
                v5_export.export_v5(
                    sovits_path="s.pth",
                    vocoder_path="v.pth",
                    out_dir=out_arg,
                    model_version="v5turbo",
                    templates_dir=str(tmpl),
                )

            # Legacy v5_converter forwarding also raises ValueError
            with self.assertLogs("v5_converter", level="WARNING"):
                with self.assertRaises(ValueError):
                    v5_converter.convert_v5(
                        sovits_path="s.pth",
                        vocoder_path="v.pth",
                        out_dir=out_arg,
                        model_version="v5turbo",
                        templates_dir=str(tmpl),
                    )

            # v5_export.main() rejects via parser.error (SystemExit 2)
            with mock.patch.object(v5_export, "export_v5") as mock_export, \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    v5_export.main([
                        "--sovits", "s.pth",
                        "--vocoder", "v.pth",
                        "--out", out_arg,
                        "--templates", str(tmpl),
                    ])
            self.assertEqual(ctx.exception.code, 2)
            mock_export.assert_not_called()

        # Case-insensitive platform check (e.g. macOS)
        upper_out = str(tmpl.parent / "Default")
        with mock.patch.object(v5_export.sys, "platform", "darwin"):
            self.assertTrue(v5_export.is_same_directory_path(upper_out, str(tmpl)))
            with self.assertRaises(ValueError):
                v5_export.export_v5(
                    sovits_path="s.pth",
                    vocoder_path="v.pth",
                    out_dir=upper_out,
                    model_version="v5turbo",
                    templates_dir=str(tmpl),
                )

        # Sibling directory does not match
        self.assertFalse(v5_export.is_same_directory_path(str(tmpl.parent / "v5_voice"), str(tmpl)))
        self.assertEqual(sentinel.read_text(encoding="utf-8"), '{"template": true}')


class V5VocoderSafetensorsMockTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_v5_vocoder_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @staticmethod
    def _build_valid_vocoder_state(voc_mod) -> dict[str, _FakeTensor]:
        state: dict[str, _FakeTensor] = {
            "conv_pre.weight": _FakeTensor(np.zeros((512, 100, 7), dtype=np.float32)),
            "conv_pre.bias": _FakeTensor(np.zeros((512,), dtype=np.float32)),
            "conv_post.weight": _FakeTensor(np.zeros((1, 16, 7), dtype=np.float32)),
            "conv_post.bias": _FakeTensor(np.zeros((1,), dtype=np.float32)),
        }
        for i, (_rate, kernel) in enumerate(zip(voc_mod.UPSAMPLE_RATES, voc_mod.UPSAMPLE_KERNELS)):
            in_c = 512 >> i
            out_c = 512 >> (i + 1)
            state[f"ups.{i}.weight"] = _FakeTensor(np.zeros((in_c, out_c, kernel), dtype=np.float32))
            state[f"ups.{i}.bias"] = _FakeTensor(np.zeros((out_c,), dtype=np.float32))
        for block, kernel in enumerate(voc_mod.RESBLOCK_KERNELS * len(voc_mod.UPSAMPLE_RATES)):
            ch = 512 >> ((block // len(voc_mod.RESBLOCK_KERNELS)) + 1)
            for group in ("convs1", "convs2"):
                for layer in range(3):
                    state[f"resblocks.{block}.{group}.{layer}.weight"] = _FakeTensor(
                        np.zeros((ch, ch, kernel), dtype=np.float32)
                    )
                    state[f"resblocks.{block}.{group}.{layer}.bias"] = _FakeTensor(
                        np.zeros((ch,), dtype=np.float32)
                    )
        return state

    def test_validate_load_and_cli_without_torch(self) -> None:
        with _import_with_fake_torch("v5_vocoder_safetensors", block_safetensors_torch=True) as (voc, fake_torch):
            state = self._build_valid_vocoder_state(voc)
            self.assertEqual(len(state), 194)
            voc.validate_state(state)

            # Wrong shape -> ValueError
            bad_shape = dict(state)
            bad_shape["conv_pre.weight"] = _FakeTensor(np.zeros((512, 80, 7), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "expected shape"):
                voc.validate_state(bad_shape)

            # FP16 floating weights are accepted and cast to FP32
            fp16_state = dict(state)
            fp16_state["conv_post.bias"] = _FakeTensor(np.zeros((1,), dtype=np.float16))
            validated_fp16 = voc.validate_state(fp16_state)
            self.assertEqual(validated_fp16["conv_post.bias"].dtype, np.float32)

            # Non-floating dtype -> ValueError
            bad_dtype = dict(state)
            bad_dtype["conv_post.bias"] = _FakeTensor(np.zeros((1,), dtype=np.int32))
            with self.assertRaisesRegex(ValueError, "requires FP16/BF16/FP32"):
                voc.validate_state(bad_dtype)

            # Missing key -> ValueError
            missing_key = dict(state)
            del missing_key["conv_post.bias"]
            with self.assertRaisesRegex(ValueError, "vocoder state mismatch"):
                voc.validate_state(missing_key)

            # load_state rejects empty or non-tensor dict
            fake_torch.load.side_effect = None
            fake_torch.load.return_value = {}
            with self.assertRaises(TypeError):
                voc.load_state(self.root / "empty.pth")

            fake_torch.load.return_value = {"weight": {"k": "not_a_tensor"}}
            with self.assertRaises(TypeError):
                voc.load_state(self.root / "bad.pth")

            # CLI missing source -> FileNotFoundError
            out = self.root / "vocoder.safetensors"
            with mock.patch.object(sys, "argv", ["v5_vocoder_safetensors.py", "--source", str(self.root / "missing.pth"),
                                                "--output", str(out)]):
                with self.assertRaises(FileNotFoundError):
                    voc.main()

            # End-to-end mocked CLI writes valid safetensors bundle via _safetensors_compat
            src = self.root / "vocoder.pth"
            src.write_bytes(b"mock-vocoder-checkpoint")
            fake_torch.load.return_value = {"weight": state}
            with mock.patch.object(sys, "argv", ["v5_vocoder_safetensors.py", "--source", str(src), "--output", str(out)]), \
                    contextlib.redirect_stdout(io.StringIO()):
                rc = voc.main()
            self.assertEqual(rc, 0)
            with safe_open(str(out), framework="numpy") as f:
                self.assertEqual(len(f.keys()), 194)
                meta = dict(f.metadata() or {})
            self.assertEqual(meta["schema"], "astratts-v5-vocoder-inference-v1")
            self.assertEqual(meta["component"], "vocoder_48k")
            self.assertEqual(meta["output_sampling_rate"], "48000")

            # Existing output without --force -> FileExistsError
            with mock.patch.object(sys, "argv", ["v5_vocoder_safetensors.py", "--source", str(src), "--output", str(out)]):
                with self.assertRaises(FileExistsError):
                    voc.main()


class PackV5CiFixturesTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_pack_fixtures_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_deterministic_tar_gz_archive(self) -> None:
        src = self.root / "fixture"
        (src / "scenario").mkdir(parents=True)
        (src / "manifest.json").write_text('{"scenarios":[]}\n', encoding="utf-8")
        (src / "scenario" / "data.f32").write_bytes(b"\x00\x00\x80\x3f")

        a1 = pack_v5_ci_fixtures.pack_deterministic_tar_gz(src, self.root / "a1.tar.gz")
        a2 = pack_v5_ci_fixtures.pack_deterministic_tar_gz(src, self.root / "a2.tar.gz")
        self.assertEqual(
            hashlib.sha256(a1.read_bytes()).hexdigest(),
            hashlib.sha256(a2.read_bytes()).hexdigest(),
        )
        with tarfile.open(a1, "r:gz") as tf:
            self.assertEqual(tf.getnames(), ["manifest.json", "scenario/data.f32"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
