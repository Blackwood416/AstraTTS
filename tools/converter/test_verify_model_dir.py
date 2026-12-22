#!/usr/bin/env python3
"""Self-tests for tools/converter/verify_model_dir.py (standard library only)."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_CONVERTER_DIR = str(Path(__file__).resolve().parent)
if _CONVERTER_DIR not in sys.path:
    sys.path.insert(0, _CONVERTER_DIR)

import verify_model_dir as verifier  # noqa: E402


def write_safetensors(path: Path, metadata: dict[str, str], tensors: list[tuple[str, str, list[int]]]) -> None:
    header: dict[str, object] = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}}
    offset = 0
    for name, dtype, shape in tensors:
        nbytes = math.prod(shape) * verifier.DTYPE_SIZES[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((-len(raw)) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(raw)))
        stream.write(raw)
        stream.truncate(8 + len(raw) + offset)


def build_quantized_gpt_step_tensors(schema_spec: dict) -> list[tuple[str, str, list[int]]]:
    tensors: list[tuple[str, str, list[int]]] = []
    for name, (shape, dtype) in schema_spec["key_tensors"].items():
        if name.startswith("predict."):
            continue
        tensors.append((name, dtype, shape))
    for layer in range(24):
        for projection in ("in_proj", "out_proj", "linear1", "linear2"):
            tensors.append((f"layers.{layer}.{projection}.weight", "I8", [0]))
            tensors.append((f"layers.{layer}.{projection}.scale", "F32", [0]))
        for suffix in (
            "in_proj.bias",
            "out_proj.bias",
            "linear1.bias",
            "linear2.bias",
            "norm1.weight",
            "norm1.bias",
            "norm2.weight",
            "norm2.bias",
        ):
            tensors.append((f"layers.{layer}.{suffix}", "F32", [0]))
    tensors.append(("predict.weight", "I8", [1025, 512]))
    tensors.append(("predict.scale", "F32", [1025]))
    return tensors


def build_component(path: Path, component: str, quantized_gpt_step: bool = False) -> None:
    spec = verifier.COMPONENT_SPECS[component]
    if component == "gpt_step" and quantized_gpt_step:
        schema = "astratts-gpt-step-inference-v1"
        schema_spec = spec["schemas"][schema]
        tensors = build_quantized_gpt_step_tensors(schema_spec)
    else:
        schema = next(iter(spec["schemas"]))
        schema_spec = spec["schemas"][schema]
        tensors = [
            (name, dtype, list(shape))
            for name, (shape, dtype) in schema_spec["key_tensors"].items()
        ]
        index = 0
        while len(tensors) < schema_spec["tensor_count"]:
            tensors.append((f"filler.{index}", "F32", [0]))
            index += 1
    metadata = {
        "schema": schema,
        "component": sorted(spec["components"])[0],
        "format": "test",
        "source_sha256": "0" * 64,
    }
    write_safetensors(path, metadata, tensors)


def write_sv_emb(path: Path, shape: tuple[int, ...] = (1, 20480), descr: str = "<f4") -> None:
    header = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}"
    raw_header = header.encode("latin1") + b"\n"
    elements = math.prod(shape)
    path.write_bytes(
        b"\x93NUMPY\x01\x00" + struct.pack("<H", len(raw_header)) + raw_header + b"\x00" * (elements * 4)
    )


def make_v5_config() -> dict:
    return {
        "data": {"sampling_rate": 32000},
        "model": {"version": "v5turbo"},
        "export_options": {"sample_steps": 4, "cfg_rate": 0.0},
        "v5": {
            "temperature": 0.875,
            "reference_frames": 500,
            "rolling_tail_frames": 32,
            "max_target_chunk_frames": 640,
            "total_chunk_frames": 1000,
            "semantic_frames_per_token": 4,
            "spec_min": -12.0,
            "spec_max": 2.0,
            "refer_sampling_rate": 32000,
            "refer_filter_length": 2048,
            "refer_hop_length": 640,
            "refer_win_length": 2048,
            "refer_spec_channels": 1025,
            "refer_style_channels": 704,
            "mel_filter_length": 1280,
            "mel_hop_length": 320,
            "mel_win_length": 1280,
            "mel_channels": 100,
            "vocoder_upsample": 480,
            "output_sampling_rate": 48000,
            "stream_core_frames": 200,
            "stream_lookahead_frames": 12,
            "stream_overlap_frames": 4,
            "stream_holdback_frames": 50,
            "stream_left_context_frames": 24,
        },
    }


def make_v2_config() -> dict:
    return {
        "data": {"sampling_rate": 32000},
        "model": {"version": "v2ProPlus"},
    }


def make_model_dir(
    root: Path,
    fmt: str,
    *,
    include_bert: bool = False,
    include_sv_emb: bool = True,
    quantized_gpt_step: bool = False,
    config: dict | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    config = config if config is not None else (make_v5_config() if fmt == "v5" else make_v2_config())
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    components = verifier.V5_COMPONENTS if fmt == "v5" else verifier.V2_COMPONENTS
    for component in components:
        if component == "bert" and not include_bert:
            continue
        build_component(root / f"{component}.safetensors", component, quantized_gpt_step=quantized_gpt_step)
    if include_sv_emb:
        write_sv_emb(root / "sv_emb.npy")
    return root


class VerifyModelDirTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="astratts_verify_test_")
        cls.root = Path(cls._tmp.name)
        cls.shared_bert = cls.root / "shared_bert.safetensors"
        build_component(cls.shared_bert, "bert")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _verify(self, model_dir: Path, **kwargs):
        kwargs.setdefault("shared_bert", self.shared_bert)
        return verifier.verify_model_dir(model_dir, **kwargs)

    def test_valid_v5_directory(self) -> None:
        model_dir = make_model_dir(self.root / "valid_v5", "v5")
        report = self._verify(model_dir)
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["format"], "v5")
        self.assertEqual(report["tensor_counts"]["cfm_step.safetensors"], 323)
        self.assertEqual(report["tensor_counts"]["vocoder.safetensors"], 194)
        self.assertEqual(report["errors"], [])
        self.assertIn("OK", verifier.format_report(report))

    def test_valid_v2_directory(self) -> None:
        model_dir = make_model_dir(self.root / "valid_v2", "v2")
        report = self._verify(model_dir)
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["format"], "v2")
        self.assertEqual(report["tensor_counts"]["sovits.safetensors"], 543)
        self.assertEqual(report["tensor_counts"]["gpt_step.safetensors"], 292)

    def test_quantized_gpt_step_accepted(self) -> None:
        model_dir = make_model_dir(self.root / "valid_v5_q", "v5", quantized_gpt_step=True)
        report = self._verify(model_dir)
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["tensor_counts"]["gpt_step.safetensors"], 389)
        self.assertEqual(report["files"]["gpt_step.safetensors"]["dtypes"], ["F32", "I8"])

    def test_missing_required_file(self) -> None:
        model_dir = make_model_dir(self.root / "missing_ssl", "v5")
        (model_dir / "ssl.safetensors").unlink()
        report = self._verify(model_dir)
        self.assertFalse(report["valid"])
        self.assertTrue(any("ssl.safetensors: missing required file" in error for error in report["errors"]))

    def test_corrupt_header(self) -> None:
        model_dir = make_model_dir(self.root / "corrupt_header", "v5")
        (model_dir / "cfm_step.safetensors").write_bytes(struct.pack("<Q", 16) + b"{not valid json!")
        report = self._verify(model_dir)
        self.assertFalse(report["valid"])
        self.assertTrue(any("header JSON invalid" in error for error in report["errors"]))

    def test_out_of_bounds_offsets(self) -> None:
        model_dir = make_model_dir(self.root / "bad_offsets", "v5")
        header = {
            "__metadata__": {
                "schema": "astratts-v5-frontend-inference-v1",
                "component": "v5_frontend",
            },
            "spec_window": {"dtype": "F32", "shape": [2048], "data_offsets": [0, 999999]},
            "mel_window": {"dtype": "F32", "shape": [1280], "data_offsets": [0, 5120]},
            "mel_filter": {"dtype": "F32", "shape": [100, 641], "data_offsets": [0, 256400]},
        }
        raw = json.dumps(header).encode("utf-8")
        raw += b" " * ((-len(raw)) % 8)
        path = model_dir / "v5_frontend.safetensors"
        with path.open("wb") as stream:
            stream.write(struct.pack("<Q", len(raw)))
            stream.write(raw)
        report = self._verify(model_dir)
        self.assertFalse(report["valid"])
        self.assertTrue(any("exceeds data buffer" in error for error in report["errors"]))

    def test_invalid_sv_emb(self) -> None:
        model_dir = make_model_dir(self.root / "bad_sv_emb", "v2")
        write_sv_emb(model_dir / "sv_emb.npy", shape=(1, 100))
        report = self._verify(model_dir)
        self.assertFalse(report["valid"])
        self.assertTrue(any("sv_emb.npy: expected 20480" in error for error in report["errors"]))

    def test_v5_sovits_warning_only(self) -> None:
        model_dir = make_model_dir(self.root / "v5_with_sovits", "v5")
        (model_dir / "sovits.safetensors").write_bytes(b"")
        report = self._verify(model_dir)
        self.assertTrue(report["valid"], report["errors"])
        self.assertTrue(any("sovits.safetensors is present" in warning for warning in report["warnings"]))

    def test_shared_bert_autodiscovery(self) -> None:
        base = self.root / "auto_shared"
        model_dir = make_model_dir(base / "models_v2" / "model", "v5")
        shared_dir = base / "shared" / "v1_extra" / "bert"
        shared_dir.mkdir(parents=True, exist_ok=True)
        target = shared_dir / "bert.safetensors"
        try:
            os.link(self.shared_bert, target)
        except OSError:
            shutil.copy2(self.shared_bert, target)
        report = verifier.verify_model_dir(model_dir)
        self.assertTrue(report["valid"], report["errors"])
        self.assertTrue(report["files"]["bert.safetensors"].get("shared"))
        self.assertTrue(any("shared BERT" in warning for warning in report["warnings"]))

    def test_v5_autodetect_by_sampling_rate(self) -> None:
        config = make_v5_config()
        del config["model"]["version"]
        config["data"]["sampling_rate"] = 48000
        model_dir = make_model_dir(self.root / "detect_sr", "v5", config=config)
        report = self._verify(model_dir, fmt="auto")
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["format"], "v5")
        self.assertEqual(report["format_source"], "config.json data.sampling_rate=48000")

    def test_invalid_v5_config_values(self) -> None:
        config = make_v5_config()
        config["v5"]["output_sampling_rate"] = 44100
        config["v5"]["spec_min"] = 5.0
        config["export_options"]["sample_steps"] = 0
        model_dir = make_model_dir(self.root / "bad_config", "v5", config=config)
        report = self._verify(model_dir)
        self.assertFalse(report["valid"])
        joined = "\n".join(report["errors"])
        self.assertIn("v5.output_sampling_rate", joined)
        self.assertIn("v5.spec_min", joined)
        self.assertIn("export_options.sample_steps", joined)

    def test_cli_json_and_exit_codes(self) -> None:
        model_dir = make_model_dir(self.root / "cli_valid", "v5")
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = verifier.main([str(model_dir), "--shared-bert", str(self.shared_bert), "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(stdout.getvalue())
        self.assertTrue(payload["valid"])
        self.assertEqual(payload["format"], "v5")
        self.assertIn("files", payload)
        self.assertIn("tensor_counts", payload)

        bad_dir = make_model_dir(self.root / "cli_invalid", "v5")
        (bad_dir / "ssl.safetensors").unlink()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = verifier.main([str(bad_dir), "--shared-bert", str(self.shared_bert), "--quiet"])
        self.assertEqual(code, 1)

    def test_native_safetensors_verification_gate(self) -> None:
        import native_safetensors

        model_dir = self.root / "native_gate"
        model_dir.mkdir(parents=True, exist_ok=True)
        write_sv_emb(model_dir / "sv_emb.npy")

        def fake_resolve(part, model_dir_arg, templates, vocoder):
            return Path("dummy-source")

        def fake_convert(part, source, output):
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"")

        with mock.patch.object(native_safetensors, "resolve_source", side_effect=fake_resolve), mock.patch.object(
            native_safetensors, "convert_part", side_effect=fake_convert
        ), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError):
                native_safetensors.convert_model(model_dir, fmt="v2", verify=True)
            outputs = native_safetensors.convert_model(model_dir, fmt="v2", verify=False)
            self.assertEqual(len(outputs), len(native_safetensors.V2_PARTS))

        only_dir = self.root / "native_only"
        only_dir.mkdir(parents=True, exist_ok=True)
        with mock.patch.object(native_safetensors, "resolve_source", side_effect=fake_resolve), mock.patch.object(
            native_safetensors, "convert_part", side_effect=fake_convert
        ), contextlib.redirect_stdout(io.StringIO()):
            outputs = native_safetensors.convert_model(only_dir, fmt="v5", only=["v5_frontend"], verify=True)
        self.assertEqual([path.name for path in outputs], ["v5_frontend.safetensors"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
