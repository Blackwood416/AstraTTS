#!/usr/bin/env python3
"""Self-tests for tools/converter/verify_model_dir.py (standard library only)."""

from __future__ import annotations

import contextlib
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

    def test_v2_missing_provenance_rejected(self) -> None:
        model_dir = make_model_dir(self.root / "v2_no_prov", "v2", include_v2_provenance=False)
        report = self._verify(model_dir)
        self.assertFalse(report["valid"])
        self.assertTrue(any("missing required V2ProPlus 'provenance'" in e for e in report["errors"]), report["errors"])

    def test_v2_mismatched_sv_emb_sha256_rejected(self) -> None:
        model_dir = make_model_dir(self.root / "v2_bad_sv_sha", "v2")
        # Tamper with sv_emb.npy after provenance was recorded
        sv_path = model_dir / "sv_emb.npy"
        data = bytearray(sv_path.read_bytes())
        data[-1] ^= 0xFF
        sv_path.write_bytes(bytes(data))
        report = self._verify(model_dir)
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
        report = self._verify(model_dir)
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
            state = voc.load_state(self.root / "dummy.pth")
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
