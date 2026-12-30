#!/usr/bin/env python3
"""Self-tests for tools/converter/verify_model_dir.py (standard library only)."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import math
import os
import pickle
import shutil
import struct
import sys
import tempfile
import types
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


def build_component(
    path: Path,
    component: str,
    quantized_gpt_step: bool = False,
    extra_metadata: dict[str, str] | None = None,
) -> None:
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
    if extra_metadata:
        metadata.update(extra_metadata)
    write_safetensors(path, metadata, tensors)


def write_sv_emb(path: Path, shape: tuple[int, ...] = (1, 20480), descr: str = "<f4") -> None:
    header = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}"
    raw_header = header.encode("latin1") + b"\n"
    elements = math.prod(shape)
    path.write_bytes(
        b"\x93NUMPY\x01\x00" + struct.pack("<H", len(raw_header)) + raw_header + b"\x00" * (elements * 4)
    )


def make_v5_config(version: str = "v5turbo") -> dict:
    sample_steps = 4 if version == "v5turbo" else 32
    cfg_rate = 0.0 if version == "v5turbo" else 1.30
    return {
        "data": {"sampling_rate": 32000},
        "model": {"version": version},
        "export_options": {"sample_steps": sample_steps, "cfg_rate": cfg_rate},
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


TEST_GPT_SHA = "a" * 64
TEST_SOVITS_SHA = "b" * 64


def make_v2_config(sv_emb_sha256: str | None = None, *, include_provenance: bool = True) -> dict:
    cfg: dict = {
        "data": {"sampling_rate": 32000},
        "model": {"version": "v2ProPlus"},
    }
    if include_provenance:
        cfg["provenance"] = {
            "schema": "astratts-v2-provenance-v1",
            "converter": "v2_converter.py",
            "model_version": "v2ProPlus",
            "checkpoints": {
                "gpt": {"filename": "test_gpt.ckpt", "sha256": TEST_GPT_SHA},
                "sovits": {"filename": "test_sovits.pth", "sha256": TEST_SOVITS_SHA},
            },
            "injected_tensors": {
                "gpt_encoder": {"matched": 295, "anonymous_matched": 98, "quantized_matched": 0, "total": 295},
                "gpt_step": {"matched": 291, "anonymous_matched": 97, "quantized_matched": 0, "total": 291},
                "sovits": {"matched": 542, "anonymous_matched": 9, "quantized_matched": 0, "total": 542},
                "vq_encoder": {"matched": 3, "anonymous_matched": 1, "quantized_matched": 0, "total": 3},
            },
            "sv_emb": {
                "source": "ref_audio",
                "feature_pipeline": verifier.EXPECTED_SV_EMB_FEATURE_PIPELINE,
                "resampler": "bandlimited_sinc_16k",
                "sha256": sv_emb_sha256 or ("c" * 64),
                "elements": 20480,
                "dtype": "float32",
            },
        }
    return cfg


def make_model_dir(
    root: Path,
    fmt: str,
    *,
    include_bert: bool = False,
    include_sv_emb: bool = True,
    quantized_gpt_step: bool = False,
    config: dict | None = None,
    include_v2_provenance: bool = True,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    sv_emb_sha = None
    if include_sv_emb:
        sv_path = root / "sv_emb.npy"
        write_sv_emb(sv_path)
        sv_emb_sha = hashlib.sha256(sv_path.read_bytes()).hexdigest()
    config = (
        config
        if config is not None
        else (make_v5_config() if fmt == "v5" else make_v2_config(sv_emb_sha, include_provenance=include_v2_provenance))
    )
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    components = verifier.V5_COMPONENTS if fmt == "v5" else verifier.V2_COMPONENTS
    prov = config.get("provenance") if isinstance(config, dict) else None
    for component in components:
        if component == "bert" and not include_bert:
            continue
        extra_meta: dict[str, str] | None = None
        if fmt == "v2" and include_v2_provenance and isinstance(prov, dict) and component in verifier.V2_PROVENANCE_COMPONENTS:
            ckpt_kind = verifier.V2_PROVENANCE_COMPONENTS[component]["checkpoint"]
            ckpt_sha = ((prov.get("checkpoints") or {}).get(ckpt_kind) or {}).get("sha256")
            inj = (prov.get("injected_tensors") or {}).get(component) or {}
            extra_meta = {}
            if ckpt_sha:
                extra_meta["checkpoint_sha256"] = str(ckpt_sha)
            if "matched" in inj:
                extra_meta["injected_tensors"] = str(inj["matched"])
            if "anonymous_matched" in inj:
                extra_meta["anonymous_injected_tensors"] = str(inj["anonymous_matched"])
            if sv_emb_sha:
                extra_meta["sv_emb_sha256"] = sv_emb_sha
        build_component(
            root / f"{component}.safetensors",
            component,
            quantized_gpt_step=quantized_gpt_step,
            extra_metadata=extra_meta,
        )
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

    def test_valid_v5dev_directory(self) -> None:
        cfg = make_v5_config("v5dev")
        cfg["export_options"]["precision"] = "fp16-weights"
        cfg["export_options"]["verified"] = True
        cfg["export_options"]["numeric_check"] = {
            "v5_frontend_32000": 1.0e-5,
            "vq_encoder_200": 0.0,
            "encp_fearef_ref_len50": 2.0e-5,
            "cfm_cond_80": 3.0e-5,
            "cfm_step_80": 1.2e-5,
            "cfm_step_masked_ones_80": 1.5e-5,
            "vocoder_60": 3.0e-3,
        }
        model_dir = make_model_dir(self.root / "valid_v5dev", "v5", config=cfg)
        for strict in (False, True):
            report = self._verify(model_dir, strict=strict)
            self.assertTrue(report["valid"], report["errors"])
            self.assertEqual(report["format"], "v5")
            self.assertEqual(report["format_source"], "config.json model.version")
            cfg_entry = report["files"]["config.json"]
            self.assertEqual(cfg_entry["version"], "v5dev")
            self.assertEqual(cfg_entry["sample_steps"], 32)
            self.assertAlmostEqual(cfg_entry["cfg_rate"], 1.30)
            self.assertEqual(report["errors"], [])

    def test_invalid_v5dev_config_reports_errors(self) -> None:
        cfg = make_v5_config("v5dev")
        cfg["export_options"]["sample_steps"] = 128
        cfg["export_options"]["cfg_rate"] = -0.5
        cfg["v5"]["output_sampling_rate"] = 32000
        cfg["v5"]["spec_min"] = 2.0
        cfg["v5"]["spec_max"] = -1.0
        bad_dir = make_model_dir(self.root / "invalid_v5dev_cfg", "v5", config=cfg)
        report = self._verify(bad_dir)
        self.assertFalse(report["valid"])
        self.assertEqual(report["format"], "v5")
        joined = "\n".join(report["errors"])
        self.assertIn("export_options.sample_steps", joined)
        self.assertIn("export_options.cfg_rate", joined)
        self.assertIn("v5.output_sampling_rate", joined)
        self.assertIn("v5.spec_min", joined)

        cfg_no_export = make_v5_config("v5dev")
        del cfg_no_export["export_options"]
        no_export_dir = make_model_dir(self.root / "invalid_v5dev_no_export", "v5", config=cfg_no_export)
        strict_report = self._verify(no_export_dir, strict=True)
        self.assertFalse(strict_report["valid"])
        self.assertTrue(
            any("export_options missing" in err for err in strict_report["errors"]),
            strict_report["errors"],
        )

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


    def test_verify_model_dir_uses_stdlib_only(self) -> None:
        import ast as ast_mod

        source = (Path(_CONVERTER_DIR) / "verify_model_dir.py").read_text(encoding="utf-8")
        tree = ast_mod.parse(source)
        imported: set[str] = set()
        for node in ast_mod.walk(tree):
            if isinstance(node, ast_mod.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast_mod.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        non_stdlib = sorted(m for m in imported if m not in sys.stdlib_module_names)
        self.assertEqual(non_stdlib, [], f"non-stdlib imports found: {non_stdlib}")

    def test_check_values_valid_directories(self) -> None:
        v5_dir = make_model_dir(self.root / "valid_v5_vals", "v5")
        report = self._verify(v5_dir, check_values=True)
        self.assertTrue(report["valid"], report["errors"])
        self.assertTrue(report["files"]["cfm_step.safetensors"].get("values_checked"))
        self.assertTrue(report["files"]["sv_emb.npy"].get("values_checked"))

    def test_check_values_detects_nan_and_inf_in_safetensors(self) -> None:
        for label, bad_val in (("NaN", float("nan")), ("Inf", float("inf")), ("NegInf", float("-inf"))):
            model_dir = make_model_dir(self.root / f"bad_val_{label}", "v5")
            st_path = model_dir / "v5_frontend.safetensors"
            with st_path.open("r+b") as stream:
                header_len = struct.unpack("<Q", stream.read(8))[0]
                header = json.loads(stream.read(header_len).decode("utf-8"))
                start, end = header["mel_filter"]["data_offsets"]
                # Inject a single non-finite float near the end of mel_filter.
                stream.seek(8 + header_len + end - 4)
                stream.write(struct.pack("<f", bad_val))

            # Default header-only mode remains fast and does not scan payloads.
            fast_report = self._verify(model_dir, check_values=False)
            self.assertTrue(fast_report["valid"], fast_report["errors"])

            # --check-values must fail with exit code 1 and name the offending tensor.
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = verifier.main(
                    [str(model_dir), "--shared-bert", str(self.shared_bert), "--check-values", "--json"]
                )
            self.assertEqual(code, 1)
            payload = json.loads(stdout.getvalue())
            self.assertFalse(payload["valid"])
            expected_kind = "NaN" if math.isnan(bad_val) else "Inf"
            self.assertTrue(
                any("mel_filter" in err and expected_kind in err for err in payload["errors"]),
                payload["errors"],
            )

    def test_check_values_detects_f16_and_chunk_boundary(self) -> None:
        st_path = self.root / "f16_bad.safetensors"
        header = {
            "__metadata__": {
                "schema": "astratts-v5-frontend-inference-v1",
                "component": "v5_frontend",
            },
            "spec_window": {"dtype": "F16", "shape": [2048], "data_offsets": [0, 4096]},
            "mel_window": {"dtype": "F16", "shape": [1280], "data_offsets": [4096, 6656]},
            "mel_filter": {"dtype": "F16", "shape": [100, 641], "data_offsets": [6656, 134856]},
        }
        raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
        raw += b" " * ((-len(raw)) % 8)
        with st_path.open("wb") as stream:
            stream.write(struct.pack("<Q", len(raw)))
            stream.write(raw)
            stream.truncate(8 + len(raw) + 134856)
            # Inject F16 NaN at the last element of mel_filter.
            stream.seek(8 + len(raw) + 134856 - 2)
            stream.write(struct.pack("<e", float("nan")))

        report: dict = {"files": {}, "tensor_counts": {}, "errors": [], "warnings": [], "sources": {}}
        entry = verifier._new_entry(report, "v5_frontend.safetensors", "safetensors")
        verifier.validate_safetensors(st_path, "v5_frontend", report, entry, check_values=True)
        self.assertTrue(
            any("mel_filter" in err and "NaN" in err for err in report["errors"]),
            report["errors"],
        )

        # Verify bounded chunking across chunk boundaries directly.
        buf = io.BytesIO(struct.pack("<10f", 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, float("inf")))
        bad = verifier._scan_float_payload(buf, 0, 40, "F32", chunk_bytes=12)
        self.assertEqual(bad, (9, "Inf"))

    def test_check_values_detects_non_finite_sv_emb(self) -> None:
        for label, bad_val in (("nan", float("nan")), ("inf", float("inf"))):
            model_dir = make_model_dir(self.root / f"bad_sv_{label}", "v2")
            sv_path = model_dir / "sv_emb.npy"
            raw = bytearray(sv_path.read_bytes())
            raw[-4:] = struct.pack("<f", bad_val)
            sv_path.write_bytes(bytes(raw))

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = verifier.main(
                    [str(model_dir), "--shared-bert", str(self.shared_bert), "--check-values", "--json"]
                )
            self.assertEqual(code, 1)
            payload = json.loads(stdout.getvalue())
            self.assertFalse(payload["valid"])
            self.assertTrue(
                any("sv_emb.npy" in err and "non-finite" in err for err in payload["errors"]),
                payload["errors"],
            )

    def test_export_options_precision_and_numeric_check(self) -> None:
        full_v5_numeric_check = {
            "v5_frontend_32000": 1.0e-5,
            "vq_encoder_200": 0.0,
            "encp_fearef_ref_len50": 2.0e-5,
            "cfm_cond_80": 3.0e-5,
            "cfm_step_80": 1.2e-5,
            "cfm_step_masked_ones_80": 1.5e-5,
            "vocoder_60": 3.0e-3,
        }

        # Valid precision, verified=True, and full 7-subgraph V5 ORT parity numeric_check.
        cfg_ok = make_v5_config()
        cfg_ok["export_options"]["precision"] = "fp16-weights"
        cfg_ok["export_options"]["verified"] = True
        cfg_ok["export_options"]["numeric_check"] = dict(full_v5_numeric_check)
        ok_dir = make_model_dir(self.root / "cfg_ok", "v5", config=cfg_ok)
        report = self._verify(ok_dir, strict=True)
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["files"]["config.json"]["warnings"], [])
        self.assertEqual(report["files"]["config.json"].get("precision"), "fp16-weights")
        self.assertIs(report["files"]["config.json"].get("verified"), True)
        self.assertEqual(report["files"]["config.json"].get("numeric_check_count"), 7)

        # export_options.verified=False must fail even if numeric_check is populated.
        cfg_unverified = make_v5_config()
        cfg_unverified["export_options"]["precision"] = "fp16-weights"
        cfg_unverified["export_options"]["verified"] = False
        cfg_unverified["export_options"]["numeric_check"] = dict(full_v5_numeric_check)
        unverified_dir = make_model_dir(self.root / "cfg_unverified", "v5", config=cfg_unverified)
        for strict in (False, True):
            report = self._verify(unverified_dir, strict=strict)
            self.assertFalse(report["valid"])
            self.assertTrue(
                any("export_options.verified is false" in err for err in report["errors"]),
                report["errors"],
            )

        # Non-boolean export_options.verified must fail when present.
        for label, bad_verified in (("str", "true"), ("int", 1), ("none", None)):
            cfg_bad_ver = make_v5_config()
            cfg_bad_ver["export_options"]["verified"] = bad_verified
            cfg_bad_ver["export_options"]["numeric_check"] = dict(full_v5_numeric_check)
            bad_ver_dir = make_model_dir(self.root / f"cfg_bad_ver_{label}", "v5", config=cfg_bad_ver)
            report = self._verify(bad_ver_dir)
            self.assertFalse(report["valid"])
            self.assertTrue(
                any("export_options.verified must be a boolean" in err for err in report["errors"]),
                report["errors"],
            )

        # Legacy 11-key --no_verify V5 config (no verified field, only pre-FP16 PyTorch wrapper keys)
        # must fail in both default and --strict modes.
        legacy_wrapper_only_nc = {
            "cfm_upstream_eq_80_pos": 1.0e-6,
            "cfm_upstream_eq_80_neg": 1.0e-6,
            "cfm_upstream_eq_173_pos": 1.0e-6,
            "cfm_upstream_eq_173_neg": 1.0e-6,
            "cfm_masked_ones_80": 1.0e-6,
            "cfm_masked_ones_173": 1.0e-6,
            "cfm_masked_ones_440": 1.0e-6,
            "cfm_pad_80_to_128": 1.0e-6,
            "cfm_pad_173_to_192": 1.0e-6,
            "cfm_pad_173_to_256": 1.0e-6,
            "cfm_pad_440_to_512": 1.0e-6,
        }
        cfg_legacy = make_v5_config()
        cfg_legacy["export_options"]["precision"] = "fp16-weights"
        cfg_legacy["export_options"]["numeric_check"] = legacy_wrapper_only_nc
        legacy_dir = make_model_dir(self.root / "cfg_legacy_no_verify", "v5", config=cfg_legacy)
        for strict in (False, True):
            report = self._verify(legacy_dir, strict=strict)
            self.assertFalse(report["valid"])
            self.assertTrue(
                any("contains no V5 ONNX Runtime parity keys" in err for err in report["errors"]),
                report["errors"],
            )

        # Partial V5 ORT parity coverage: warning in default mode, error in --strict mode.
        # Specifically verify cfm_step_masked_ does NOT satisfy unmasked cfm_step.
        cfg_partial = make_v5_config()
        cfg_partial["export_options"]["numeric_check"] = {
            k: v for k, v in full_v5_numeric_check.items() if k != "cfm_step_80"
        }
        partial_dir = make_model_dir(self.root / "cfg_partial_nc", "v5", config=cfg_partial)
        default_partial = self._verify(partial_dir, strict=False)
        self.assertTrue(default_partial["valid"], default_partial["errors"])
        self.assertTrue(
            any("missing V5 ONNX Runtime parity keys" in w and "cfm_step" in w for w in default_partial["warnings"]),
            default_partial["warnings"],
        )
        strict_partial = self._verify(partial_dir, strict=True)
        self.assertFalse(strict_partial["valid"])
        self.assertTrue(
            any("missing V5 ONNX Runtime parity keys" in e and "cfm_step" in e for e in strict_partial["errors"]),
            strict_partial["errors"],
        )

        # Invalid precision.
        cfg_prec = make_v5_config()
        cfg_prec["export_options"]["precision"] = "int4-unsupported"
        prec_dir = make_model_dir(self.root / "cfg_bad_prec", "v5", config=cfg_prec)
        report = self._verify(prec_dir)
        self.assertFalse(report["valid"])
        self.assertTrue(any("export_options.precision" in err for err in report["errors"]))

        # Empty numeric_check (e.g. --no_verify) must fail.
        cfg_empty = make_v5_config()
        cfg_empty["export_options"]["numeric_check"] = {}
        empty_dir = make_model_dir(self.root / "cfg_empty_nc", "v5", config=cfg_empty)
        report = self._verify(empty_dir)
        self.assertFalse(report["valid"])
        self.assertTrue(any("numeric_check is empty" in err for err in report["errors"]))

        # Missing numeric_check: warning in default mode, error in --strict mode.
        cfg_missing = make_v5_config()
        missing_dir = make_model_dir(self.root / "cfg_missing_nc", "v5", config=cfg_missing)
        default_report = self._verify(missing_dir, strict=False)
        self.assertTrue(default_report["valid"], default_report["errors"])
        self.assertTrue(any("numeric_check is missing" in w for w in default_report["warnings"]))
        strict_report = self._verify(missing_dir, strict=True)
        self.assertFalse(strict_report["valid"])
        self.assertTrue(any("numeric_check is missing" in e for e in strict_report["errors"]))

        # Out-of-tolerance, negative, and non-finite numeric_check values.
        cfg_bad_nc = make_v5_config()
        cfg_bad_nc["export_options"]["numeric_check"] = {
            "cfm_step_80": 0.25,
            "vocoder_60": -0.01,
            "encp_ge": float("nan"),
        }
        bad_nc_dir = make_model_dir(self.root / "cfg_bad_nc", "v5", config=cfg_bad_nc)
        report = self._verify(bad_nc_dir)
        self.assertFalse(report["valid"])
        joined = "\n".join(report["errors"])
        self.assertIn("numeric_check.cfm_step_80", joined)
        self.assertIn("numeric_check.vocoder_60", joined)
        self.assertIn("numeric_check.encp_ge", joined)

    def test_v5_custom_gpt_requires_gpt_parity_keys(self) -> None:
        core_v5_nc = {
            "v5_frontend_32000": 1.0e-5,
            "vq_encoder_200": 0.0,
            "encp_fearef_ref_len50": 2.0e-5,
            "cfm_cond_80": 3.0e-5,
            "cfm_step_80": 1.2e-5,
            "cfm_step_masked_ones_80": 1.5e-5,
            "vocoder_60": 3.0e-3,
        }
        custom_gpt_nc = {
            **core_v5_nc,
            "gpt_encoder_topk_values": 1.0e-5,
            "gpt_encoder_k_cache": 1.2e-5,
            "gpt_step_topk_values": 2.0e-5,
            "gpt_step_k_new": 1.8e-5,
        }

        # 1. shared_template does NOT require gpt_encoder / gpt_step parity keys in strict mode.
        cfg_shared = make_v5_config()
        cfg_shared["export_options"]["verified"] = True
        cfg_shared["export_options"]["weights"] = {"gpt_source": "shared_template"}
        cfg_shared["export_options"]["numeric_check"] = dict(core_v5_nc)
        shared_dir = make_model_dir(self.root / "v5_shared_gpt", "v5", config=cfg_shared)
        shared_rep = self._verify(shared_dir, strict=True)
        self.assertTrue(shared_rep["valid"], shared_rep["errors"])
        self.assertEqual(shared_rep["files"]["config.json"]["warnings"], [])

        # 2. custom GPT with valid gpt_encoder_* and gpt_step_* parity keys passes strict mode.
        cfg_custom_ok = make_v5_config()
        cfg_custom_ok["export_options"]["verified"] = True
        cfg_custom_ok["export_options"]["weights"] = {"gpt_source": "custom", "gpt": "speaker.ckpt"}
        cfg_custom_ok["export_options"]["numeric_check"] = dict(custom_gpt_nc)
        custom_ok_dir = make_model_dir(self.root / "v5_custom_gpt_ok", "v5", config=cfg_custom_ok)
        custom_ok_rep = self._verify(custom_ok_dir, strict=True)
        self.assertTrue(custom_ok_rep["valid"], custom_ok_rep["errors"])
        self.assertIn("gpt_encoder", custom_ok_rep["files"]["config.json"]["ort_parity_subgraphs"])
        self.assertIn("gpt_step", custom_ok_rep["files"]["config.json"]["ort_parity_subgraphs"])

        # 3. custom GPT missing gpt_encoder or gpt_step warns in non-strict and fails in strict mode.
        for missing_name, keys_to_drop in (
            ("gpt_encoder", ("gpt_encoder_topk_values", "gpt_encoder_k_cache")),
            ("gpt_step", ("gpt_step_topk_values", "gpt_step_k_new")),
        ):
            cfg_miss = make_v5_config()
            cfg_miss["export_options"]["verified"] = True
            cfg_miss["export_options"]["weights"] = {"gpt_source": "custom", "gpt": "speaker.ckpt"}
            cfg_miss["export_options"]["numeric_check"] = {
                k: v for k, v in custom_gpt_nc.items() if k not in keys_to_drop
            }
            miss_dir = make_model_dir(self.root / f"v5_custom_gpt_missing_{missing_name}", "v5", config=cfg_miss)

            non_strict_rep = self._verify(miss_dir, strict=False)
            self.assertTrue(non_strict_rep["valid"], non_strict_rep["errors"])
            self.assertTrue(
                any(
                    "missing V5 ONNX Runtime parity keys" in w and missing_name in w
                    for w in non_strict_rep["warnings"]
                ),
                non_strict_rep["warnings"],
            )

            strict_rep = self._verify(miss_dir, strict=True)
            self.assertFalse(strict_rep["valid"])
            self.assertTrue(
                any(
                    "missing V5 ONNX Runtime parity keys" in e and missing_name in e
                    for e in strict_rep["errors"]
                ),
                strict_rep["errors"],
            )

        # 4. custom GPT with out-of-tolerance (> 5e-3) GPT parity value fails even in non-strict mode.
        cfg_bad_tol = make_v5_config()
        cfg_bad_tol["export_options"]["verified"] = True
        cfg_bad_tol["export_options"]["weights"] = {"gpt_source": "custom", "gpt": "speaker.ckpt"}
        cfg_bad_tol["export_options"]["numeric_check"] = {
            **custom_gpt_nc,
            "gpt_encoder_topk_values": 0.02,
        }
        bad_tol_dir = make_model_dir(self.root / "v5_custom_gpt_bad_tol", "v5", config=cfg_bad_tol)
        bad_tol_rep = self._verify(bad_tol_dir, strict=False)
        self.assertFalse(bad_tol_rep["valid"])
        self.assertTrue(
            any("numeric_check.gpt_encoder_topk_values" in e for e in bad_tol_rep["errors"]),
            bad_tol_rep["errors"],
        )

    def test_v5_custom_gpt_int8_step_tolerance_and_similarity_contract(self) -> None:
        base_nc = {
            "v5_frontend_32000": 1.0e-5,
            "vq_encoder_200": 0.0,
            "encp_fearef_ref_len50": 2.0e-5,
            "cfm_cond_80": 3.0e-5,
            "cfm_step_80": 1.2e-5,
            "cfm_step_masked_ones_80": 1.5e-5,
            "vocoder_60": 3.0e-3,
            "gpt_encoder_topk_values": 1.0e-5,
            "gpt_encoder_k_cache": 1.2e-5,
            "gpt_encoder_v_cache": 1.3e-5,
            "gpt_step_topk_values": 4.5e-2,
            "gpt_step_k_new": 1.51e-1,
            "gpt_step_v_new": 1.32e-1,
        }
        valid_sim = {
            "gpt_step_topk_values_cosine": 0.9999,
            "gpt_step_k_new_cosine": 0.9987,
            "gpt_step_v_new_cosine": 0.9986,
            "gpt_step_topk_indices_overlap": 0.96,
        }
        quantized_weights = {
            "gpt_source": "custom",
            "gpt": "speaker.ckpt",
            "gpt_injected_tensors": {
                "gpt_encoder": {"matched": 295, "total": 295, "anonymous_matched": 98, "quantized_matched": 0},
                "gpt_step": {"matched": 485, "total": 485, "anonymous_matched": 97, "quantized_matched": 97},
            },
        }

        # 1. Valid INT8 custom GPT export passes in strict mode.
        cfg_ok = make_v5_config()
        cfg_ok["export_options"]["verified"] = True
        cfg_ok["export_options"]["weights"] = copy.deepcopy(quantized_weights)
        cfg_ok["export_options"]["numeric_check"] = dict(base_nc)
        cfg_ok["export_options"]["gpt_step_int8_similarity"] = dict(valid_sim)
        ok_dir = make_model_dir(self.root / "v5_int8_gpt_ok", "v5", config=cfg_ok)
        ok_rep = self._verify(ok_dir, strict=True)
        self.assertTrue(ok_rep["valid"], ok_rep["errors"])
        self.assertEqual(ok_rep["files"]["config.json"]["gpt_step_int8_similarity"], valid_sim)

        # 2. Missing gpt_step_int8_similarity fails even when quantized_matched > 0.
        cfg_no_sim = copy.deepcopy(cfg_ok)
        del cfg_no_sim["export_options"]["gpt_step_int8_similarity"]
        no_sim_dir = make_model_dir(self.root / "v5_int8_gpt_no_sim", "v5", config=cfg_no_sim)
        no_sim_rep = self._verify(no_sim_dir, strict=True)
        self.assertFalse(no_sim_rep["valid"])
        self.assertTrue(
            any("gpt_step_int8_similarity" in e for e in no_sim_rep["errors"]),
            no_sim_rep["errors"],
        )

        # 3. Low cosine similarity or low top-k overlap rejects the INT8 directory.
        for bad_key, bad_val in (
            ("gpt_step_topk_values_cosine", 0.90),
            ("gpt_step_k_new_cosine", 0.95),
            ("gpt_step_v_new_cosine", 0.80),
            ("gpt_step_topk_indices_overlap", 0.50),
        ):
            cfg_bad_sim = copy.deepcopy(cfg_ok)
            cfg_bad_sim["export_options"]["gpt_step_int8_similarity"][bad_key] = bad_val
            bad_sim_dir = make_model_dir(self.root / f"v5_int8_bad_sim_{bad_key}", "v5", config=cfg_bad_sim)
            bad_sim_rep = self._verify(bad_sim_dir, strict=True)
            self.assertFalse(bad_sim_rep["valid"], f"Expected failure for {bad_key}={bad_val}")
            self.assertTrue(
                any(bad_key in e for e in bad_sim_rep["errors"]),
                bad_sim_rep["errors"],
            )

        # 4. gpt_step_* exceeding NUMERIC_CHECK_INT8_MAX_TOL (0.25) is rejected.
        cfg_step_over = copy.deepcopy(cfg_ok)
        cfg_step_over["export_options"]["numeric_check"]["gpt_step_k_new"] = 0.30
        step_over_dir = make_model_dir(self.root / "v5_int8_step_over", "v5", config=cfg_step_over)
        step_over_rep = self._verify(step_over_dir, strict=True)
        self.assertFalse(step_over_rep["valid"])
        self.assertTrue(
            any("numeric_check.gpt_step_k_new" in e for e in step_over_rep["errors"]),
            step_over_rep["errors"],
        )

        # 5. Any FP32 key exceeding 5e-3 is ALWAYS rejected even when quantized_matched > 0 and similarity passes.
        for fp32_key in (
            "gpt_encoder_topk_values",
            "v5_frontend_32000",
            "vq_encoder_200",
            "encp_fearef_ref_len50",
            "cfm_cond_80",
            "cfm_step_80",
            "cfm_step_masked_ones_80",
            "vocoder_60",
        ):
            cfg_fp32_over = copy.deepcopy(cfg_ok)
            cfg_fp32_over["export_options"]["numeric_check"][fp32_key] = 0.02
            fp32_over_dir = make_model_dir(self.root / f"v5_int8_fp32_over_{fp32_key}", "v5", config=cfg_fp32_over)
            fp32_over_rep = self._verify(fp32_over_dir, strict=True)
            self.assertFalse(fp32_over_rep["valid"], f"FP32 key {fp32_key} above 5e-3 must fail")
            self.assertTrue(
                any(f"numeric_check.{fp32_key}" in e for e in fp32_over_rep["errors"]),
                fp32_over_rep["errors"],
            )

        # 6. Unquantized gpt_step_* above 5e-3 is rejected when quantized_matched == 0, absent, bool, or shared_template.
        unquantized_cases = [
            ("qm_zero", {**quantized_weights, "gpt_injected_tensors": {
                "gpt_encoder": {"matched": 295, "total": 295, "anonymous_matched": 98, "quantized_matched": 0},
                "gpt_step": {"matched": 291, "total": 291, "anonymous_matched": 97, "quantized_matched": 0},
            }}),
            ("qm_absent", {**quantized_weights, "gpt_injected_tensors": {
                "gpt_encoder": {"matched": 295, "total": 295, "anonymous_matched": 98},
                "gpt_step": {"matched": 291, "total": 291, "anonymous_matched": 97},
            }}),
            ("qm_bool", {**quantized_weights, "gpt_injected_tensors": {
                "gpt_step": {"matched": 291, "total": 291, "anonymous_matched": 97, "quantized_matched": True},
            }}),
            ("shared_template", {"gpt_source": "shared_template"}),
        ]
        for label, w_block in unquantized_cases:
            cfg_unq = copy.deepcopy(cfg_ok)
            cfg_unq["export_options"]["weights"] = w_block
            unq_dir = make_model_dir(self.root / f"v5_unquantized_{label}", "v5", config=cfg_unq)
            unq_rep = self._verify(unq_dir, strict=True)
            self.assertFalse(unq_rep["valid"], f"Expected failure for unquantized case {label}")
            self.assertTrue(
                any("numeric_check.gpt_step_" in e for e in unq_rep["errors"]),
                unq_rep["errors"],
            )

    def test_allow_unverified_export_and_native_forwarding(self) -> None:
        import native_safetensors

        # V5 --no_verify config: verified=False and numeric_check={}.
        cfg_no_verify = make_v5_config()
        cfg_no_verify["export_options"]["precision"] = "fp16-weights"
        cfg_no_verify["export_options"]["verified"] = False
        cfg_no_verify["export_options"]["numeric_check"] = {}
        no_verify_dir = make_model_dir(self.root / "cfg_v5_no_verify", "v5", config=cfg_no_verify)

        # Default (allow_unverified_export=False): must reject both fields.
        default_report = self._verify(no_verify_dir)
        self.assertFalse(default_report["valid"])
        self.assertTrue(
            any("export_options.verified is false" in e for e in default_report["errors"]),
            default_report["errors"],
        )
        self.assertTrue(
            any("export_options.numeric_check is empty" in e for e in default_report["errors"]),
            default_report["errors"],
        )

        # allow_unverified_export=True with strict=False: passes with warnings.
        allowed_report = self._verify(no_verify_dir, allow_unverified_export=True, strict=False)
        self.assertTrue(allowed_report["valid"], allowed_report["errors"])
        self.assertEqual(allowed_report["errors"], [])
        self.assertTrue(
            any("export_options.verified is false" in w for w in allowed_report["warnings"]),
            allowed_report["warnings"],
        )
        self.assertTrue(
            any("export_options.numeric_check is empty" in w for w in allowed_report["warnings"]),
            allowed_report["warnings"],
        )

        # strict=True overrides allow_unverified_export=True and rejects both.
        strict_report = self._verify(no_verify_dir, allow_unverified_export=True, strict=True)
        self.assertFalse(strict_report["valid"])
        self.assertTrue(
            any("export_options.verified is false" in e for e in strict_report["errors"]),
            strict_report["errors"],
        )
        self.assertTrue(
            any("export_options.numeric_check is empty" in e for e in strict_report["errors"]),
            strict_report["errors"],
        )

        # Contradictory verified=True with empty numeric_check={} must still fail even when allow_unverified_export=True.
        cfg_contradictory = make_v5_config()
        cfg_contradictory["export_options"]["verified"] = True
        cfg_contradictory["export_options"]["numeric_check"] = {}
        contradictory_dir = make_model_dir(self.root / "cfg_v5_contradictory", "v5", config=cfg_contradictory)
        contradictory_report = self._verify(contradictory_dir, allow_unverified_export=True, strict=False)
        self.assertFalse(contradictory_report["valid"])
        self.assertTrue(
            any("export_options.numeric_check is empty" in e for e in contradictory_report["errors"]),
            contradictory_report["errors"],
        )

        # Missing verified with empty numeric_check={} must also fail even when allow_unverified_export=True.
        cfg_empty_only = make_v5_config()
        cfg_empty_only["export_options"]["numeric_check"] = {}
        empty_only_dir = make_model_dir(self.root / "cfg_v5_empty_only", "v5", config=cfg_empty_only)
        empty_only_report = self._verify(empty_only_dir, allow_unverified_export=True, strict=False)
        self.assertFalse(empty_only_report["valid"])
        self.assertTrue(
            any("export_options.numeric_check is empty" in e for e in empty_only_report["errors"]),
            empty_only_report["errors"],
        )

        # Non-boolean verified with empty numeric_check={} must still fail even when allow_unverified_export=True.
        cfg_bad_ver = make_v5_config()
        cfg_bad_ver["export_options"]["verified"] = "false"
        cfg_bad_ver["export_options"]["numeric_check"] = {}
        bad_ver_dir = make_model_dir(self.root / "cfg_v5_bad_ver_allow", "v5", config=cfg_bad_ver)
        bad_ver_report = self._verify(bad_ver_dir, allow_unverified_export=True, strict=False)
        self.assertFalse(bad_ver_report["valid"])
        self.assertTrue(
            any("export_options.verified must be a boolean" in e for e in bad_ver_report["errors"]),
            bad_ver_report["errors"],
        )
        self.assertTrue(
            any("export_options.numeric_check is empty" in e for e in bad_ver_report["errors"]),
            bad_ver_report["errors"],
        )

        # Out-of-tolerance numeric_check with verified=False must still fail when allow_unverified_export=True.
        cfg_bad_tol = make_v5_config()
        cfg_bad_tol["export_options"]["verified"] = False
        cfg_bad_tol["export_options"]["numeric_check"] = {"cfm_step_80": 0.25}
        bad_tol_dir = make_model_dir(self.root / "cfg_v5_bad_tol_allow", "v5", config=cfg_bad_tol)
        bad_tol_report = self._verify(bad_tol_dir, allow_unverified_export=True, strict=False)
        self.assertFalse(bad_tol_report["valid"])
        self.assertTrue(
            any("numeric_check.cfm_step_80" in e for e in bad_tol_report["errors"]),
            bad_tol_report["errors"],
        )

        # Legacy wrapper-only numeric_check with verified=False must still fail when allow_unverified_export=True.
        cfg_legacy_unver = make_v5_config()
        cfg_legacy_unver["export_options"]["verified"] = False
        cfg_legacy_unver["export_options"]["numeric_check"] = {"cfm_upstream_eq_80_pos": 1.0e-6}
        legacy_unver_dir = make_model_dir(self.root / "cfg_v5_legacy_unver", "v5", config=cfg_legacy_unver)
        legacy_unver_report = self._verify(legacy_unver_dir, allow_unverified_export=True, strict=False)
        self.assertFalse(legacy_unver_report["valid"])
        self.assertTrue(
            any("contains no V5 ONNX Runtime parity keys" in e for e in legacy_unver_report["errors"]),
            legacy_unver_report["errors"],
        )

        # native_safetensors.convert_model forwards allow_unverified_export to verify_model_dir (default False).
        captured_kwargs: dict = {}

        def spy_verify(path, **kwargs):
            captured_kwargs.clear()
            captured_kwargs.update(kwargs)
            return {"valid": True, "errors": [], "warnings": [], "files": {}, "sources": {}}

        with mock.patch.object(native_safetensors, "resolve_source", return_value=Path("dummy")), mock.patch.object(
            native_safetensors, "convert_part"
        ), mock.patch.object(verifier, "verify_model_dir", side_effect=spy_verify), contextlib.redirect_stdout(
            io.StringIO()
        ):
            native_safetensors.convert_model(no_verify_dir, fmt="v5", verify=True)
            self.assertIs(captured_kwargs.get("allow_unverified_export"), False)

            native_safetensors.convert_model(
                no_verify_dir, fmt="v5", verify=True, allow_unverified_export=True
            )
            self.assertIs(captured_kwargs.get("allow_unverified_export"), True)

    def test_check_sources_and_native_converter_enables_provenance_and_values(self) -> None:
        import hashlib
        import native_safetensors

        model_dir = make_model_dir(self.root / "src_hash_test", "v2", include_bert=True)
        # Write a source file whose SHA-256 does NOT match the dummy "0"*64 metadata.
        (model_dir / "vq_encoder.onnx").write_bytes(b"corrupted-source-onnx")
        report = self._verify(model_dir, check_sources=True)
        self.assertFalse(report["valid"])
        self.assertTrue(any("source_sha256 mismatch" in err for err in report["errors"]))

        # Fix the metadata hash to match the source file -> check_sources passes.
        actual_sha = hashlib.sha256(b"corrupted-source-onnx").hexdigest()
        spec = verifier.COMPONENT_SPECS["vq_encoder"]
        schema = next(iter(spec["schemas"]))
        schema_spec = spec["schemas"][schema]
        tensors = [(name, dtype, list(shape)) for name, (shape, dtype) in schema_spec["key_tensors"].items()]
        write_safetensors(
            model_dir / "vq_encoder.safetensors",
            {
                "schema": schema,
                "component": "vq_encoder",
                "format": "test",
                "source_sha256": actual_sha,
                "checkpoint_sha256": TEST_SOVITS_SHA,
                "injected_tensors": "3",
                "anonymous_injected_tensors": "1",
            },
            tensors,
        )
        ok_report = self._verify(model_dir, check_sources=True, check_values=True)
        self.assertTrue(ok_report["valid"], ok_report["errors"])
        self.assertEqual(ok_report["sources"]["vq_encoder.safetensors"]["status"], "verified")

        # Verify native_safetensors.convert_model enables both check_sources=True and check_values=True.
        captured_kwargs: dict = {}

        def spy_verify(path, **kwargs):
            captured_kwargs.update(kwargs)
            return {"valid": True, "errors": [], "warnings": [], "files": {}, "sources": {}}

        with mock.patch.object(native_safetensors, "resolve_source", return_value=Path("dummy")), mock.patch.object(
            native_safetensors, "convert_part"
        ), mock.patch.object(verifier, "verify_model_dir", side_effect=spy_verify), contextlib.redirect_stdout(
            io.StringIO()
        ):
            native_safetensors.convert_model(model_dir, fmt="v2", verify=True)
        self.assertTrue(captured_kwargs.get("check_sources"))
        self.assertTrue(captured_kwargs.get("check_values"))
        self.assertTrue(captured_kwargs.get("strict"))

        # Legacy V2 directory without provenance should keep non-strict verification mode.
        legacy_dir = make_model_dir(self.root / "src_hash_legacy", "v2", include_bert=True, include_v2_provenance=False)
        captured_kwargs.clear()
        with mock.patch.object(native_safetensors, "resolve_source", return_value=Path("dummy")), mock.patch.object(
            native_safetensors, "convert_part"
        ), mock.patch.object(verifier, "verify_model_dir", side_effect=spy_verify), contextlib.redirect_stdout(
            io.StringIO()
        ):
            native_safetensors.convert_model(legacy_dir, fmt="v2", verify=True)
        self.assertTrue(captured_kwargs.get("check_sources"))
        self.assertTrue(captured_kwargs.get("check_values"))
        self.assertFalse(captured_kwargs.get("strict"))

        # Explicit strict overrides work on both V2 (with and without provenance) and V5.
        captured_kwargs.clear()
        with mock.patch.object(native_safetensors, "resolve_source", return_value=Path("dummy")), mock.patch.object(
            native_safetensors, "convert_part"
        ), mock.patch.object(verifier, "verify_model_dir", side_effect=spy_verify), contextlib.redirect_stdout(
            io.StringIO()
        ):
            native_safetensors.convert_model(model_dir, fmt="v2", verify=True, strict=False)
        self.assertFalse(captured_kwargs.get("strict"))

        captured_kwargs.clear()
        with mock.patch.object(native_safetensors, "resolve_source", return_value=Path("dummy")), mock.patch.object(
            native_safetensors, "convert_part"
        ), mock.patch.object(verifier, "verify_model_dir", side_effect=spy_verify), contextlib.redirect_stdout(
            io.StringIO()
        ):
            native_safetensors.convert_model(legacy_dir, fmt="v2", verify=True, strict=True)
        self.assertTrue(captured_kwargs.get("strict"))

        # V5 directory defaults to strict=True, and honors explicit strict=False / strict=True overrides.
        v5_dir = make_model_dir(self.root / "src_hash_v5", "v5", include_bert=True)
        for strict_arg, expected_strict in ((None, True), (False, False), (True, True)):
            captured_kwargs.clear()
            with mock.patch.object(native_safetensors, "resolve_source", return_value=Path("dummy")), mock.patch.object(
                native_safetensors, "convert_part"
            ), mock.patch.object(verifier, "verify_model_dir", side_effect=spy_verify), contextlib.redirect_stdout(
                io.StringIO()
            ):
                if strict_arg is None:
                    native_safetensors.convert_model(v5_dir, fmt="v5", verify=True)
                else:
                    native_safetensors.convert_model(v5_dir, fmt="v5", verify=True, strict=strict_arg)
            self.assertTrue(captured_kwargs.get("check_sources"))
            self.assertTrue(captured_kwargs.get("check_values"))
            self.assertEqual(captured_kwargs.get("strict"), expected_strict)

    def test_native_converter_v5_strict_gate_blocks_missing_parity_by_default(self) -> None:
        import native_safetensors

        # V5 directory missing export_options fails under default strict=True, passes under strict=False.
        cfg_no_opts = make_v5_config()
        cfg_no_opts.pop("export_options", None)
        no_opts_dir = make_model_dir(self.root / "v5_gate_no_opts", "v5", include_bert=True, config=cfg_no_opts)

        with mock.patch.object(native_safetensors, "resolve_source", return_value=Path("nonexistent_src")), \
                mock.patch.object(native_safetensors, "convert_part"), \
                mock.patch.object(verifier, "find_shared_bert", return_value=None), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "export_options missing"):
                native_safetensors.convert_model(no_opts_dir, fmt="v5", verify=True)
            outputs = native_safetensors.convert_model(no_opts_dir, fmt="v5", verify=True, strict=False)
        self.assertEqual(len(outputs), len(native_safetensors.V5_PARTS))

        # V5 directory with partial numeric_check subgraphs fails by default, passes under strict=False.
        cfg_partial = make_v5_config()
        cfg_partial["export_options"]["numeric_check"] = {"cfm_step_80": 0.001}
        partial_dir = make_model_dir(self.root / "v5_gate_partial_nc", "v5", include_bert=True, config=cfg_partial)

        with mock.patch.object(native_safetensors, "resolve_source", return_value=Path("nonexistent_src")), \
                mock.patch.object(native_safetensors, "convert_part"), \
                mock.patch.object(verifier, "find_shared_bert", return_value=None), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "missing V5 ONNX Runtime parity keys"):
                native_safetensors.convert_model(partial_dir, fmt="v5", verify=True)
            outputs = native_safetensors.convert_model(partial_dir, fmt="v5", verify=True, strict=False)
        self.assertEqual(len(outputs), len(native_safetensors.V5_PARTS))

    def test_extractor_structural_and_finite_guards(self) -> None:
        import importlib
        import types

        class _Arr:
            def __init__(self, vals):
                self._vals = list(vals)
                self.shape = (len(self._vals),)
                self.size = len(self._vals)

            def all(self):
                return all(self._vals)

            def min(self):
                return min(self._vals)

            def max(self):
                return max(self._vals)

            def __getitem__(self, idx):
                return self._vals[idx]

            def __lt__(self, other):
                return _Arr([v < other for v in self._vals])

        fake_np = types.ModuleType("numpy")
        fake_np.ndarray = _Arr
        fake_np.isfinite = lambda a: _Arr([math.isfinite(x) for x in (a._vals if isinstance(a, _Arr) else [v for row in a for v in row])])
        fake_np.diff = lambda a: _Arr([a._vals[i + 1] - a._vals[i] for i in range(len(a._vals) - 1)])
        fake_np.all = lambda seq: all(seq._vals if isinstance(seq, _Arr) else seq)
        fake_np.abs = lambda a: _Arr([abs(v) for row in a for v in row])
        fake_np.allclose = lambda r0, r1: all(abs(x - y) <= 1e-5 for x, y in zip(r0, r1))

        fake_onnx = types.ModuleType("onnx")
        fake_onnx.numpy_helper = types.SimpleNamespace()

        fake_safetensors = types.ModuleType("safetensors")
        fake_safetensors_np = types.ModuleType("safetensors.numpy")
        fake_safetensors_np.save_file = lambda *args, **kwargs: None
        fake_safetensors.numpy = fake_safetensors_np

        with mock.patch.dict(
            sys.modules,
            {
                "numpy": fake_np,
                "onnx": fake_onnx,
                "onnx.numpy_helper": fake_onnx.numpy_helper,
                "safetensors": fake_safetensors,
                "safetensors.numpy": fake_safetensors_np,
            },
        ):
            sys.modules.pop("cfm_step_safetensors", None)
            sys.modules.pop("gpt_step_safetensors", None)
            try:
                cfm_mod = importlib.import_module("cfm_step_safetensors")
                gpt_mod = importlib.import_module("gpt_step_safetensors")

                # cfm_step: valid decreasing frequencies consumed by Mul pass.
                mul_node = types.SimpleNamespace(op_type="Mul", input=["t", "/freq_out"], output=["scaled"], name="/Mul")
                consumers = cfm_mod._build_consumers([mul_node])
                cfm_mod._validate_frequency_constant("rope_freq", _Arr([1.0, 0.5, 0.25]), "/freq_out", consumers)

                # cfm_step: non-decreasing frequencies or unconsumed constant fail.
                with self.assertRaises(ValueError):
                    cfm_mod._validate_frequency_constant("rope_freq", _Arr([0.25, 0.5, 1.0]), "/freq_out", consumers)
                with self.assertRaises(ValueError):
                    cfm_mod._validate_frequency_constant("rope_freq", _Arr([1.0, 0.5, 0.25]), "/dangling", consumers)

                # cfm_step: MatMul consumer chain must reach Add with matching bias.
                mm_node = types.SimpleNamespace(op_type="MatMul", input=["x", "w"], output=["mm_out"], name="/to_q/MatMul")
                add_node = types.SimpleNamespace(op_type="Add", input=["mm_out", "bias_cast"], output=["y"], name="/to_q/Add")
                c_map = cfm_mod._build_consumers([mm_node, add_node])
                cfm_mod._verify_matmul_bias_consumer(mm_node, "dit.bias__fp16", c_map, {"bias_cast": "dit.bias__fp16"})
                with self.assertRaises(ValueError):
                    cfm_mod._verify_matmul_bias_consumer(mm_node, "dit.wrong_bias__fp16", c_map, {"bias_cast": "dit.bias__fp16"})

                # gpt_step: position table range and consumer checks.
                class _Pos2D(list):
                    @property
                    def shape(self):
                        return (len(self), len(self[0]))

                gather = types.SimpleNamespace(op_type="Gather", input=["/Constant_52_output_0", "idx"], output=["p"], name="/Gather")
                gpt_consumers = gpt_mod._build_consumers([gather])
                valid_pos = _Pos2D([[0.0, 1.0], [0.84, 0.54]])
                gpt_mod._validate_position_table(valid_pos, "/Constant_52_output_0", gpt_consumers)
                with self.assertRaises(ValueError):
                    gpt_mod._validate_position_table(_Pos2D([[0.0, 2.5], [0.1, 0.2]]), "/Constant_52_output_0", gpt_consumers)
                with self.assertRaises(ValueError):
                    gpt_mod._validate_position_table(valid_pos, "/dangling_pos", gpt_consumers)

                # gpt_step: MatMulInteger -> Cast -> Mul -> Add(bias) consumer chain check.
                mmi = types.SimpleNamespace(op_type="MatMulInteger", input=["x", "w_q"], output=["mmi_out"], name="/MatMul_quant")
                cast = types.SimpleNamespace(op_type="Cast", input=["mmi_out"], output=["c_out"], name="/Cast")
                mul = types.SimpleNamespace(op_type="Mul", input=["c_out", "scale"], output=["m_out"], name="/Mul")
                add = types.SimpleNamespace(op_type="Add", input=["m_out", "layer.0.bias"], output=["y"], name="/Add")
                g_cons = gpt_mod._build_consumers([mmi, cast, mul, add])
                gpt_mod._verify_linear_consumer(mmi, "layer.0.bias", g_cons, set())
                with self.assertRaises(ValueError):
                    gpt_mod._verify_linear_consumer(mmi, "layer.1.bias", g_cons, set())
            finally:
                sys.modules.pop("cfm_step_safetensors", None)
                sys.modules.pop("gpt_step_safetensors", None)

    def test_v2_missing_provenance_warns_by_default_and_fails_strict(self) -> None:
        model_dir = make_model_dir(self.root / "v2_no_prov", "v2", include_v2_provenance=False)

        # Default mode: legacy V2 directory without provenance passes with a warning.
        default_report = self._verify(model_dir, strict=False)
        self.assertTrue(default_report["valid"], default_report["errors"])
        self.assertEqual(default_report["errors"], [])
        self.assertTrue(
            any("V2ProPlus 'provenance'" in w for w in default_report["warnings"]),
            default_report["warnings"],
        )
        self.assertFalse((default_report.get("provenance") or {}).get("verified", False))

        # CLI without --strict exits 0.
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            rc_default = verifier.main([str(model_dir), "--shared-bert", str(self.shared_bert), "--json"])
        self.assertEqual(rc_default, 0)
        cli_default = json.loads(stdout.getvalue())
        self.assertTrue(cli_default["valid"])
        self.assertTrue(any("V2ProPlus 'provenance'" in w for w in cli_default["warnings"]))

        # Strict mode: missing V2 provenance is a hard error.
        strict_report = self._verify(model_dir, strict=True)
        self.assertFalse(strict_report["valid"])
        self.assertTrue(
            any("V2ProPlus 'provenance'" in e for e in strict_report["errors"]),
            strict_report["errors"],
        )
        self.assertFalse((strict_report.get("provenance") or {}).get("verified", False))

        # CLI with --strict exits 1.
        stdout_strict = io.StringIO()
        with contextlib.redirect_stdout(stdout_strict):
            rc_strict = verifier.main([str(model_dir), "--shared-bert", str(self.shared_bert), "--strict", "--json"])
        self.assertEqual(rc_strict, 1)
        cli_strict = json.loads(stdout_strict.getvalue())
        self.assertFalse(cli_strict["valid"])
        self.assertTrue(any("V2ProPlus 'provenance'" in e for e in cli_strict["errors"]))

        # Malformed (non-object) provenance block must fail even in default mode.
        bad_cfg = make_v2_config(include_provenance=False)
        bad_cfg["provenance"] = "not-an-object"
        bad_prov_dir = make_model_dir(self.root / "v2_malformed_prov", "v2", config=bad_cfg, include_v2_provenance=False)
        bad_report = self._verify(bad_prov_dir, strict=False)
        self.assertFalse(bad_report["valid"])
        self.assertTrue(any("provenance must be an object" in e for e in bad_report["errors"]), bad_report["errors"])

    def test_v2_ref_audio_feature_pipeline_provenance_warnings(self) -> None:
        # 1. Valid Kaldi-stamped ref_audio passes with zero warnings
        valid_dir = make_model_dir(self.root / "v2_kaldi_ok", "v2", include_bert=True)
        valid_report = self._verify(valid_dir)
        self.assertTrue(valid_report["valid"], valid_report["errors"])
        self.assertEqual(valid_report["warnings"], [])

        # 2. Legacy ref_audio missing feature_pipeline warns (does not fail)
        legacy_dir = make_model_dir(self.root / "v2_legacy_ref_audio", "v2", include_bert=True)
        cfg_path = legacy_dir / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["provenance"]["sv_emb"].pop("feature_pipeline", None)
        cfg["provenance"]["sv_emb"].pop("resampler", None)
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        legacy_report = self._verify(legacy_dir)
        self.assertTrue(legacy_report["valid"], legacy_report["errors"])
        self.assertTrue(
            any("feature_pipeline" in w and "reconvert" in w for w in legacy_report["warnings"]),
            legacy_report["warnings"],
        )

        # 3. Mismatched feature_pipeline on ref_audio warns (does not fail)
        mismatch_dir = make_model_dir(self.root / "v2_mismatch_ref_audio", "v2", include_bert=True)
        mcfg_path = mismatch_dir / "config.json"
        mcfg = json.loads(mcfg_path.read_text(encoding="utf-8"))
        mcfg["provenance"]["sv_emb"]["feature_pipeline"] = "legacy_hann_v0"
        mcfg_path.write_text(json.dumps(mcfg, indent=2), encoding="utf-8")
        mismatch_report = self._verify(mismatch_dir)
        self.assertTrue(mismatch_report["valid"], mismatch_report["errors"])
        self.assertTrue(
            any("legacy_hann_v0" in w and "reconvert" in w for w in mismatch_report["warnings"]),
            mismatch_report["warnings"],
        )

        # 4. explicit_sv_emb without feature_pipeline produces zero warnings
        explicit_dir = make_model_dir(self.root / "v2_explicit_sv", "v2", include_bert=True)
        ecfg_path = explicit_dir / "config.json"
        ecfg = json.loads(ecfg_path.read_text(encoding="utf-8"))
        ecfg["provenance"]["sv_emb"]["source"] = "explicit_sv_emb"
        ecfg["provenance"]["sv_emb"].pop("feature_pipeline", None)
        ecfg["provenance"]["sv_emb"].pop("resampler", None)
        ecfg_path.write_text(json.dumps(ecfg, indent=2), encoding="utf-8")
        explicit_report = self._verify(explicit_dir)
        self.assertTrue(explicit_report["valid"], explicit_report["errors"])
        self.assertEqual(explicit_report["warnings"], [])

        # 5. template_fallback without feature_pipeline only emits template_fallback warning
        fb_dir = make_model_dir(self.root / "v2_template_fb", "v2", include_bert=True)
        fcfg_path = fb_dir / "config.json"
        fcfg = json.loads(fcfg_path.read_text(encoding="utf-8"))
        fcfg["provenance"]["sv_emb"]["source"] = "template_fallback"
        fcfg["provenance"]["sv_emb"].pop("feature_pipeline", None)
        fcfg["provenance"]["sv_emb"].pop("resampler", None)
        fcfg_path.write_text(json.dumps(fcfg, indent=2), encoding="utf-8")
        fb_report = self._verify(fb_dir)
        self.assertTrue(fb_report["valid"], fb_report["errors"])
        self.assertTrue(any("template_fallback" in w for w in fb_report["warnings"]), fb_report["warnings"])
        self.assertFalse(any("feature_pipeline" in w for w in fb_report["warnings"]), fb_report["warnings"])

    def test_v2_mismatched_sv_emb_sha256_rejected(self) -> None:
        model_dir = make_model_dir(self.root / "v2_bad_sv_sha", "v2")
        # Tamper with sv_emb.npy after provenance was recorded
        sv_path = model_dir / "sv_emb.npy"
        data = bytearray(sv_path.read_bytes())
        data[-1] ^= 0xFF
        sv_path.write_bytes(bytes(data))
        for strict in (False, True):
            report = self._verify(model_dir, strict=strict)
            self.assertFalse(report["valid"])
            self.assertTrue(any("SHA-256 mismatch" in e for e in report["errors"]), report["errors"])

    def test_v2_mismatched_checkpoint_metadata_rejected(self) -> None:
        model_dir = make_model_dir(self.root / "v2_bad_ckpt_meta", "v2")
        # Overwrite sovits.safetensors with wrong checkpoint_sha256
        build_component(
            model_dir / "sovits.safetensors",
            "sovits",
            extra_metadata={"checkpoint_sha256": "f" * 64, "injected_tensors": "542"},
        )
        for strict in (False, True):
            report = self._verify(model_dir, strict=strict)
            self.assertFalse(report["valid"])
            self.assertTrue(
                any("checkpoint_sha256" in e and "does not match" in e for e in report["errors"]),
                report["errors"],
            )

    def test_native_ensure_sv_emb_blocks_silent_template_fallback(self) -> None:
        import native_safetensors

        tmpl = self.root / "sv_tmpl"
        tmpl.mkdir(parents=True, exist_ok=True)
        write_sv_emb(tmpl / "sv_emb.npy")

        model_dir = self.root / "sv_no_fallback"
        model_dir.mkdir(parents=True, exist_ok=True)
        with self.assertRaises(FileNotFoundError):
            native_safetensors.ensure_sv_emb(model_dir, tmpl, allow_template_fallback=False, fmt="v2")
        self.assertFalse((model_dir / "sv_emb.npy").exists())

        with contextlib.redirect_stdout(io.StringIO()):
            copied = native_safetensors.ensure_sv_emb(model_dir, tmpl, allow_template_fallback=True, fmt="v2")
        self.assertEqual(copied, model_dir / "sv_emb.npy")
        self.assertTrue((model_dir / "sv_emb.npy").is_file())


    def test_check_sources_accepts_vocoder_48k_onnx(self) -> None:
        model_dir = make_model_dir(self.root / "check_sources_onnx", "v5")
        onnx_path = model_dir / "vocoder_48k.onnx"
        onnx_path.write_bytes(b"fake-vocoder-onnx-bytes")
        digest = hashlib.sha256(onnx_path.read_bytes()).hexdigest()

        spec = verifier.COMPONENT_SPECS["vocoder"]
        schema = "astratts-v5-vocoder-inference-v1"
        schema_spec = spec["schemas"][schema]
        tensors = [(name, dtype, list(shape)) for name, (shape, dtype) in schema_spec["key_tensors"].items()]
        index = 0
        while len(tensors) < schema_spec["tensor_count"]:
            tensors.append((f"filler.{index}", "F32", [0]))
            index += 1
        write_safetensors(
            model_dir / "vocoder.safetensors",
            {
                "schema": schema,
                "component": "vocoder_48k",
                "format": "onnx",
                "source_sha256": digest,
            },
            tensors,
        )

        # Also place a vocoder.pth with different bytes to verify format=onnx prefers vocoder_48k.onnx.
        (model_dir / "vocoder.pth").write_bytes(b"different-pth-bytes")

        report = self._verify(model_dir, check_sources=True)
        self.assertTrue(report["valid"], report["errors"])
        voc_source = report["sources"]["vocoder.safetensors"]
        self.assertEqual(voc_source["status"], "verified")
        self.assertEqual(Path(voc_source["source"]).name, "vocoder_48k.onnx")

        # Tampering with vocoder_48k.onnx must fail --check-sources.
        onnx_path.write_bytes(b"tampered-vocoder-onnx-bytes")
        bad_report = self._verify(model_dir, check_sources=True)
        self.assertFalse(bad_report["valid"])
        self.assertEqual(bad_report["sources"]["vocoder.safetensors"]["status"], "mismatch")

    def _write_vocoder_safetensors(self, model_dir: Path, fmt: str, digest: str) -> None:
        spec = verifier.COMPONENT_SPECS["vocoder"]
        schema = "astratts-v5-vocoder-inference-v1"
        schema_spec = spec["schemas"][schema]
        tensors = [(name, dtype, list(shape)) for name, (shape, dtype) in schema_spec["key_tensors"].items()]
        index = 0
        while len(tensors) < schema_spec["tensor_count"]:
            tensors.append((f"filler.{index}", "F32", [0]))
            index += 1
        write_safetensors(
            model_dir / "vocoder.safetensors",
            {
                "schema": schema,
                "component": "vocoder_48k",
                "format": fmt,
                "source_sha256": digest,
            },
            tensors,
        )

    def test_check_sources_pt_vocoder_ignores_onnx_in_model_dir(self) -> None:
        model_dir = make_model_dir(self.root / "check_sources_pt_only_onnx", "v5")
        (model_dir / "vocoder_48k.onnx").write_bytes(b"fake-vocoder-onnx-bytes")
        pt_digest = hashlib.sha256(b"external-vocoder-pth-bytes").hexdigest()
        self._write_vocoder_safetensors(model_dir, "pt", pt_digest)

        report = self._verify(model_dir, check_sources=True)
        self.assertTrue(report["valid"], report["errors"])
        voc_source = report["sources"]["vocoder.safetensors"]
        self.assertEqual(voc_source["status"], "missing")
        self.assertEqual(voc_source["expected"], ["vocoder.pth", "vocoder.pt"])
        self.assertTrue(
            any("vocoder.safetensors" in w and "source file not found" in w for w in report["warnings"]),
            report["warnings"],
        )

    def test_check_sources_onnx_vocoder_ignores_pth_in_model_dir(self) -> None:
        model_dir = make_model_dir(self.root / "check_sources_onnx_only_pth", "v5")
        (model_dir / "vocoder.pth").write_bytes(b"fake-vocoder-pth-bytes")
        onnx_digest = hashlib.sha256(b"external-vocoder-onnx-bytes").hexdigest()
        self._write_vocoder_safetensors(model_dir, "onnx", onnx_digest)

        report = self._verify(model_dir, check_sources=True)
        self.assertTrue(report["valid"], report["errors"])
        voc_source = report["sources"]["vocoder.safetensors"]
        self.assertEqual(voc_source["status"], "missing")
        self.assertEqual(voc_source["expected"], ["vocoder_48k.onnx"])
        self.assertTrue(
            any("vocoder.safetensors" in w and "source file not found" in w for w in report["warnings"]),
            report["warnings"],
        )

    def test_check_sources_external_vocoder_via_source_overrides(self) -> None:
        import native_safetensors

        model_dir = make_model_dir(self.root / "check_sources_external_vocoder", "v5")
        (model_dir / "vocoder_48k.onnx").write_bytes(b"different-onnx-bytes")

        external_dir = self.root / "external_checkpoints"
        external_dir.mkdir(parents=True, exist_ok=True)
        external_pth = external_dir / "custom_vocoder_48k.pth"
        external_pth.write_bytes(b"real-external-vocoder-checkpoint-bytes")
        pt_digest = hashlib.sha256(external_pth.read_bytes()).hexdigest()
        self._write_vocoder_safetensors(model_dir, "pt", pt_digest)

        report = self._verify(
            model_dir,
            check_sources=True,
            source_overrides={"vocoder": external_pth},
        )
        self.assertTrue(report["valid"], report["errors"])
        voc_source = report["sources"]["vocoder.safetensors"]
        self.assertEqual(voc_source["status"], "verified")
        self.assertEqual(Path(voc_source["source"]), external_pth.resolve())

        # Nonexistent override path must be ignored and fall back to filtered model_dir candidates.
        missing_override_report = self._verify(
            model_dir,
            check_sources=True,
            source_overrides={"vocoder": external_dir / "does_not_exist.pth"},
        )
        self.assertTrue(missing_override_report["valid"], missing_override_report["errors"])
        self.assertEqual(
            missing_override_report["sources"]["vocoder.safetensors"],
            {"status": "missing", "expected": ["vocoder.pth", "vocoder.pt"]},
        )

        # Tampering with the external override checkpoint must fail --check-sources.
        external_pth.write_bytes(b"tampered-external-vocoder-checkpoint-bytes")
        bad_report = self._verify(
            model_dir,
            check_sources=True,
            source_overrides={"vocoder": external_pth},
        )
        self.assertFalse(bad_report["valid"])
        self.assertEqual(bad_report["sources"]["vocoder.safetensors"]["status"], "mismatch")

        # Verify native_safetensors.convert_model forwards resolved source_overrides to verify_model_dir.
        captured_kwargs: dict = {}

        def spy_verify(path, **kwargs):
            captured_kwargs.update(kwargs)
            return {"valid": True, "errors": [], "warnings": [], "files": {}, "sources": {}}

        def fake_resolve(part, model_dir_arg, templates, vocoder):
            if part == "vocoder":
                return external_pth.resolve()
            return (model_dir_arg / f"{part}.onnx").resolve()

        with mock.patch.object(native_safetensors, "resolve_source", side_effect=fake_resolve), mock.patch.object(
            native_safetensors, "convert_part"
        ), mock.patch.object(verifier, "verify_model_dir", side_effect=spy_verify), contextlib.redirect_stdout(
            io.StringIO()
        ):
            native_safetensors.convert_model(model_dir, fmt="v5", vocoder=external_pth, verify=True)

        overrides = captured_kwargs.get("source_overrides")
        self.assertIsInstance(overrides, dict)
        self.assertEqual(overrides["vocoder"], external_pth.resolve())
        self.assertEqual(set(overrides.keys()), set(native_safetensors.V5_PARTS))

    def test_default_checks_colocated_sources_accepts_native_only_and_supports_skip_flag(self) -> None:
        # 1. Native-only V2 and V5 directories (no ONNX files) pass default verification cleanly with zero warnings.
        v2_dir = make_model_dir(self.root / "default_native_v2", "v2", include_bert=True)
        v5_dir = make_model_dir(self.root / "default_native_v5", "v5", include_bert=True)

        v2_report = self._verify(v2_dir)
        self.assertTrue(v2_report["valid"], v2_report["errors"])
        self.assertEqual(v2_report["warnings"], [])

        v5_report = self._verify(v5_dir)
        self.assertTrue(v5_report["valid"], v5_report["errors"])
        self.assertFalse(any("source" in w for w in v5_report["warnings"]), v5_report["warnings"])

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = verifier.main([str(v5_dir), "--format", "v5", "--json"])
        self.assertEqual(rc, 0)
        cli_v5 = json.loads(buf.getvalue())
        self.assertTrue(cli_v5["valid"])
        self.assertFalse(any("source" in w for w in cli_v5["warnings"]), cli_v5["warnings"])

        # 2. Co-located mismatched ONNX fails default verification (API and CLI) as INVALID.
        (v2_dir / "vq_encoder.onnx").write_bytes(b"stale-or-reexported-v2-vq-onnx")
        (v5_dir / "cfm_step.onnx").write_bytes(b"stale-or-reexported-v5-cfm-onnx")

        bad_v2 = self._verify(v2_dir)
        self.assertFalse(bad_v2["valid"])
        self.assertEqual(bad_v2["sources"]["vq_encoder.safetensors"]["status"], "mismatch")
        self.assertTrue(any("source_sha256 mismatch" in err for err in bad_v2["errors"]), bad_v2["errors"])

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = verifier.main([str(v5_dir), "--format", "v5", "--json"])
        self.assertEqual(rc, 1)
        bad_v5 = json.loads(buf.getvalue())
        self.assertFalse(bad_v5["valid"])
        self.assertEqual(bad_v5["sources"]["cfm_step.safetensors"]["status"], "mismatch")

        # 3. --skip-check-sources / check_sources=False skips source hashing even with mismatched ONNX.
        skipped_api = self._verify(v2_dir, check_sources=False)
        self.assertTrue(skipped_api["valid"], skipped_api["errors"])
        self.assertEqual(skipped_api["sources"], {})

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = verifier.main([str(v5_dir), "--format", "v5", "--skip-check-sources", "--json"])
        self.assertEqual(rc, 0)
        skipped_cli = json.loads(buf.getvalue())
        self.assertTrue(skipped_cli["valid"], skipped_cli["errors"])
        self.assertEqual(skipped_cli["sources"], {})

        # 4. Explicit --check-sources still warns on missing sources for native-only directories.
        native_only_v5 = make_model_dir(self.root / "explicit_check_sources_v5", "v5", include_bert=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = verifier.main([str(native_only_v5), "--format", "v5", "--check-sources", "--json"])
        self.assertEqual(rc, 0)
        explicit_cli = json.loads(buf.getvalue())
        self.assertTrue(explicit_cli["valid"])
        self.assertTrue(
            any("source file not found" in w for w in explicit_cli["warnings"]),
            explicit_cli["warnings"],
        )


class _FakeDtype:
    def __init__(self, name: str) -> None:
        self.name = name

    def __str__(self) -> str:
        return self.name

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _FakeDtype):
            return self.name == other.name
        return self.name == other


class _FakeArray:
    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: str | _FakeDtype = "float32",
        values: tuple[float, ...] = (0.0,),
        contiguous: bool = True,
    ) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype if isinstance(dtype, _FakeDtype) else _FakeDtype(str(dtype))
        self.values = tuple(values)
        self.contiguous_flag = contiguous

    def astype(self, dtype: str | _FakeDtype) -> _FakeArray:
        return _FakeArray(self.shape, dtype, self.values, contiguous=True)

    def all(self) -> bool:
        return all(bool(v) for v in self.values)


class _FakeTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: str = "torch.float32",
        values: tuple[float, ...] = (0.0,),
        contiguous: bool = True,
    ) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        self.values = tuple(values)
        self.contiguous_flag = contiguous

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def contiguous(self) -> _FakeTensor:
        return _FakeTensor(self.shape, self.dtype, self.values, contiguous=True)

    def float(self) -> _FakeTensor:
        return _FakeTensor(self.shape, "torch.float32", self.values, contiguous=self.contiguous_flag)

    def numpy(self) -> _FakeArray:
        if self.dtype == "torch.bfloat16":
            raise TypeError("Got unsupported ScalarType BFloat16")
        short = self.dtype.replace("torch.", "")
        return _FakeArray(self.shape, short, self.values, contiguous=self.contiguous_flag)


def _make_fake_numpy() -> types.ModuleType:
    mod = types.ModuleType("numpy")
    mod.float16 = _FakeDtype("float16")
    mod.float32 = _FakeDtype("float32")
    mod.float64 = _FakeDtype("float64")
    mod.int64 = _FakeDtype("int64")

    def ascontiguousarray(arr: _FakeArray, dtype: _FakeDtype | str | None = None) -> _FakeArray:
        target = arr.dtype if dtype is None else (dtype if isinstance(dtype, _FakeDtype) else _FakeDtype(str(dtype)))
        return _FakeArray(arr.shape, target, arr.values, contiguous=True)

    def isfinite(arr: _FakeArray) -> _FakeArray:
        return _FakeArray(arr.shape, "bool", tuple(math.isfinite(v) for v in arr.values), contiguous=True)

    mod.ascontiguousarray = ascontiguousarray
    mod.isfinite = isfinite
    return mod


class V5VocoderConverterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="astratts_vocoder_test_")
        cls.root = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _build_full_state(
        self,
        *,
        kind: str = "torch",
        dtype: str = "torch.float32",
        override_values: dict[str, tuple[float, ...]] | None = None,
        override_dtypes: dict[str, str] | None = None,
        prefix: str = "",
    ) -> dict[str, object]:
        import v5_vocoder_safetensors as voc

        override_values = override_values or {}
        override_dtypes = override_dtypes or {}
        state: dict[str, object] = {}
        for name, shape in voc._expected_shapes().items():
            dt = override_dtypes.get(name, dtype)
            vals = override_values.get(name, (0.25,))
            if kind == "torch":
                state[prefix + name] = _FakeTensor(shape, dtype=dt, values=vals, contiguous=False)
            else:
                state[prefix + name] = _FakeArray(shape, dtype=dt, values=vals, contiguous=False)
        return state

    def test_validate_state_casts_fp16_bf16_and_rejects_non_floating(self) -> None:
        import v5_vocoder_safetensors as voc

        fake_np = _make_fake_numpy()
        with mock.patch.dict(sys.modules, {"numpy": fake_np}):
            for dtype in ("torch.float16", "torch.bfloat16", "torch.float32"):
                state = self._build_full_state(kind="torch", dtype=dtype)
                validated = voc.validate_state(state)
                self.assertEqual(len(validated), 194)
                for arr in validated.values():
                    self.assertEqual(arr.dtype, fake_np.float32)
                    self.assertTrue(arr.contiguous_flag)

            # ONNX/numpy float16 and bfloat16 arrays also cast cleanly.
            for dtype in ("float16", "bfloat16", "float32"):
                state = self._build_full_state(kind="numpy", dtype=dtype)
                validated = voc.validate_state(state)
                self.assertEqual(len(validated), 194)
                self.assertEqual(validated["conv_pre.weight"].dtype, fake_np.float32)

            # Non-floating dtypes are rejected.
            bad_int = self._build_full_state(kind="torch", dtype="torch.float32", override_dtypes={"conv_pre.bias": "torch.int64"})
            with self.assertRaisesRegex(ValueError, "FP16/BF16/FP32"):
                voc.validate_state(bad_int)

            bad_bool = self._build_full_state(kind="numpy", dtype="float32", override_dtypes={"conv_post.bias": "bool"})
            with self.assertRaisesRegex(ValueError, "FP16/BF16/FP32"):
                voc.validate_state(bad_bool)

    def test_validate_state_rejects_nan_inf_and_weight_norm(self) -> None:
        import v5_vocoder_safetensors as voc

        fake_np = _make_fake_numpy()
        with mock.patch.dict(sys.modules, {"numpy": fake_np}):
            nan_state = self._build_full_state(
                kind="torch",
                dtype="torch.float16",
                override_values={"resblocks.0.convs1.0.weight": (0.1, float("nan"))},
            )
            with self.assertRaisesRegex(ValueError, "non-finite"):
                voc.validate_state(nan_state)

            inf_state = self._build_full_state(
                kind="numpy",
                dtype="float32",
                override_values={"ups.0.bias": (float("inf"),)},
            )
            with self.assertRaisesRegex(ValueError, "non-finite"):
                voc.validate_state(inf_state)

            wn_state = self._build_full_state(kind="torch", dtype="torch.float32")
            wn_state["conv_pre.weight_g"] = _FakeTensor((512, 1, 1))
            wn_state["conv_pre.weight_v"] = _FakeTensor((512, 100, 7))
            with self.assertRaisesRegex(ValueError, "weight-norm"):
                voc.validate_state(wn_state)

    def test_load_state_falls_back_from_weights_only_true_to_false(self) -> None:
        import v5_vocoder_safetensors as voc

        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = _FakeTensor
        calls: list[bool] = []
        payload = {"weight": {"conv_pre.bias": _FakeTensor((512,), "torch.float16")}}

        def fake_load(path, map_location="cpu", weights_only=True):
            calls.append(weights_only)
            if weights_only:
                raise pickle.UnpicklingError("Weights only load failed: unsupported global")
            return payload

        fake_torch.load = fake_load

        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            with self.assertRaises(pickle.UnpicklingError):
                voc.load_state(self.root / "dummy.pth")
            self.assertEqual(calls, [True])

            calls.clear()
            state = voc.load_state(self.root / "dummy.pth", allow_unsafe_pickle=True)
        self.assertEqual(calls, [True, False])
        self.assertIn("conv_pre.bias", state)
        self.assertTrue(state["conv_pre.bias"].contiguous_flag)

    def test_onnx_extraction_strips_gen_prefix_without_importing_torch(self) -> None:
        import v5_vocoder_safetensors as voc

        fake_np = _make_fake_numpy()
        onnx_source = self.root / "vocoder_48k.onnx"
        onnx_source.write_bytes(b"synthetic-vocoder-onnx-payload")
        output_path = self.root / "vocoder_from_onnx.safetensors"

        prefixed = self._build_full_state(kind="numpy", dtype="float16", prefix="gen.")
        initializers = [types.SimpleNamespace(name=k, data=v) for k, v in prefixed.items()]

        fake_onnx = types.ModuleType("onnx")
        fake_onnx.load = lambda _path: types.SimpleNamespace(graph=types.SimpleNamespace(initializer=initializers))
        fake_numpy_helper = types.ModuleType("onnx.numpy_helper")
        fake_numpy_helper.to_array = lambda init: init.data
        fake_onnx.numpy_helper = fake_numpy_helper

        saved: dict[str, object] = {}

        def fake_save_file(tensors, path, metadata=None):
            saved["tensors"] = tensors
            saved["metadata"] = dict(metadata or {})
            Path(path).write_bytes(b"stub-safetensors")

        fake_st = types.ModuleType("safetensors")
        fake_st_np = types.ModuleType("safetensors.numpy")
        fake_st_np.save_file = fake_save_file
        fake_st.numpy = fake_st_np

        with mock.patch.dict(
            sys.modules,
            {
                "torch": None,  # Guarantee torch is NOT imported on the .onnx path.
                "numpy": fake_np,
                "onnx": fake_onnx,
                "onnx.numpy_helper": fake_numpy_helper,
                "safetensors": fake_st,
                "safetensors.numpy": fake_st_np,
            },
        ), contextlib.redirect_stdout(io.StringIO()):
            code = voc.main(["--source", str(onnx_source), "--output", str(output_path), "--force"])

        self.assertEqual(code, 0)
        self.assertEqual(len(saved["tensors"]), 194)
        self.assertIn("conv_pre.weight", saved["tensors"])
        self.assertNotIn("gen.conv_pre.weight", saved["tensors"])
        self.assertEqual(saved["metadata"]["schema"], "astratts-v5-vocoder-inference-v1")
        self.assertEqual(saved["metadata"]["format"], "onnx")
        self.assertEqual(saved["metadata"]["source_sha256"], hashlib.sha256(onnx_source.read_bytes()).hexdigest())

        # Unexpected ONNX initializer names must raise ValueError.
        bad_inits = initializers + [types.SimpleNamespace(name="gen.unexpected.weight", data=_FakeArray((1,), "float32"))]
        fake_onnx.load = lambda _path: types.SimpleNamespace(graph=types.SimpleNamespace(initializer=bad_inits))
        with mock.patch.dict(
            sys.modules,
            {
                "torch": None,
                "numpy": fake_np,
                "onnx": fake_onnx,
                "onnx.numpy_helper": fake_numpy_helper,
            },
        ):
            with self.assertRaisesRegex(ValueError, "vocoder state mismatch"):
                voc.validate_state(voc.load_onnx_state(onnx_source))

    def test_pt_cli_writes_pt_format_metadata(self) -> None:
        import v5_vocoder_safetensors as voc

        fake_np = _make_fake_numpy()
        pth_source = self.root / "vocoder.pth"
        pth_source.write_bytes(b"synthetic-vocoder-pth-payload")
        output_path = self.root / "vocoder_from_pt.safetensors"

        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = _FakeTensor
        fake_torch.load = lambda _path, map_location="cpu", weights_only=True: self._build_full_state(
            kind="torch", dtype="torch.bfloat16"
        )

        saved: dict[str, object] = {}

        def fake_save_file(tensors, path, metadata=None):
            saved["tensors"] = tensors
            saved["metadata"] = dict(metadata or {})
            Path(path).write_bytes(b"stub-safetensors")

        fake_st = types.ModuleType("safetensors")
        fake_st_np = types.ModuleType("safetensors.numpy")
        fake_st_np.save_file = fake_save_file
        fake_st.numpy = fake_st_np

        with mock.patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "numpy": fake_np,
                "safetensors": fake_st,
                "safetensors.numpy": fake_st_np,
            },
        ), contextlib.redirect_stdout(io.StringIO()):
            code = voc.main(["--source", str(pth_source), "--output", str(output_path), "--force"])

        self.assertEqual(code, 0)
        self.assertEqual(saved["metadata"]["schema"], "astratts-v5-vocoder-inference-v1")
        self.assertEqual(saved["metadata"]["format"], "pt")
        self.assertEqual(saved["metadata"]["source_sha256"], hashlib.sha256(pth_source.read_bytes()).hexdigest())

    def test_resolve_source_vocoder_priority(self) -> None:
        import native_safetensors

        self.assertEqual(native_safetensors.ONNX_SOURCE["vocoder"], "vocoder_48k.onnx")

        base = self.root / "resolve_priority"
        model_dir = base / "model"
        templates = base / "templates"
        explicit = base / "explicit_vocoder.pth"
        model_dir.mkdir(parents=True, exist_ok=True)
        templates.mkdir(parents=True, exist_ok=True)

        # Nothing present -> FileNotFoundError.
        with self.assertRaises(FileNotFoundError):
            native_safetensors.resolve_source("vocoder", model_dir, templates, None)

        # Lowest priority: templates/vocoder_48k.onnx
        tpl_onnx = templates / "vocoder_48k.onnx"
        tpl_onnx.write_bytes(b"tpl-onnx")
        self.assertEqual(native_safetensors.resolve_source("vocoder", model_dir, templates, None), tpl_onnx.resolve())

        # Next: model_dir/vocoder_48k.onnx
        model_onnx = model_dir / "vocoder_48k.onnx"
        model_onnx.write_bytes(b"model-onnx")
        self.assertEqual(native_safetensors.resolve_source("vocoder", model_dir, templates, None), model_onnx.resolve())

        # Next: templates/vocoder.pt > templates/vocoder.pth
        tpl_pt = templates / "vocoder.pt"
        tpl_pt.write_bytes(b"tpl-pt")
        self.assertEqual(native_safetensors.resolve_source("vocoder", model_dir, templates, None), tpl_pt.resolve())

        tpl_pth = templates / "vocoder.pth"
        tpl_pth.write_bytes(b"tpl-pth")
        self.assertEqual(native_safetensors.resolve_source("vocoder", model_dir, templates, None), tpl_pth.resolve())

        # Next: model_dir/vocoder.pt > model_dir/vocoder.pth
        model_pt = model_dir / "vocoder.pt"
        model_pt.write_bytes(b"model-pt")
        self.assertEqual(native_safetensors.resolve_source("vocoder", model_dir, templates, None), model_pt.resolve())

        model_pth = model_dir / "vocoder.pth"
        model_pth.write_bytes(b"model-pth")
        self.assertEqual(native_safetensors.resolve_source("vocoder", model_dir, templates, None), model_pth.resolve())

        # Highest priority: explicit --vocoder
        explicit.write_bytes(b"explicit")
        self.assertEqual(
            native_safetensors.resolve_source("vocoder", model_dir, templates, explicit),
            explicit.resolve(),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
