#!/usr/bin/env python3
"""Security tests for strict upstream discovery and weights_only=True checkpoint loading."""

from __future__ import annotations

import contextlib
import importlib
import io
import os
import pickle
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

_CONVERTER_DIR = str(Path(__file__).resolve().parent)
if _CONVERTER_DIR not in sys.path:
    sys.path.insert(0, _CONVERTER_DIR)

import v5_export  # noqa: E402


def _write_zip_checkpoint(path: Path, payload: object, *, strip_pk: bool = False) -> None:
    """Write a PyTorch-like ZIP checkpoint containing data.pkl (optionally without the 'PK' prefix)."""
    raw_pickle = pickle.dumps(payload)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("archive/data.pkl", raw_pickle)
    data = buf.getvalue()
    assert data[:2] == b"PK"
    path.write_bytes(data[2:] if strip_pk else data)


class _SideEffectTracker:
    triggered = False


def _trigger_side_effect(label: str) -> dict:
    _SideEffectTracker.triggered = True
    return {"pwned": label}


class _EvilReducePayload:
    """Malicious pickle gadget that attempts arbitrary code execution via __reduce__."""

    def __reduce__(self):
        return (_trigger_side_effect, ("executed",))


class _StrictWeightsOnlyFakeTorch:
    """Minimal torch stand-in that genuinely enforces weights_only=True with safe_globals."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self._safe_globals: list[type] = []

        class _FakeTensor:
            pass

        self.Tensor = _FakeTensor
        self.serialization = types.SimpleNamespace(safe_globals=self._safe_globals_ctx)

    @contextlib.contextmanager
    def _safe_globals_ctx(self, items):
        prev = list(self._safe_globals)
        self._safe_globals.extend(items)
        try:
            yield
        finally:
            self._safe_globals = prev

    def load(self, target, map_location="cpu", weights_only=True):
        self.calls.append(
            {
                "target": target,
                "map_location": map_location,
                "weights_only": weights_only,
                "safe_globals": list(self._safe_globals),
            }
        )
        if hasattr(target, "read"):
            raw = target.read()
        else:
            raw = Path(target).read_bytes()

        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            pkl_bytes = zf.read("archive/data.pkl")

        if not weights_only:
            return pickle.loads(pkl_bytes)

        allowed = set(self._safe_globals)

        class _RestrictedUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "builtins" and name in {"dict", "list", "tuple", "set", "str", "int", "float", "bool", "bytes"}:
                    return super().find_class(module, name)
                obj = super().find_class(module, name)
                if obj in allowed:
                    return obj
                raise pickle.UnpicklingError(
                    f"Weights only load failed: unsupported global {module}.{name}"
                )

        return _RestrictedUnpickler(io.BytesIO(pkl_bytes)).load()


@contextlib.contextmanager
def _with_strict_fake_torch(*module_names: str):
    fake_torch = _StrictWeightsOnlyFakeTorch()
    mod = types.ModuleType("torch")
    mod.Tensor = fake_torch.Tensor
    mod.serialization = fake_torch.serialization
    mod.load = fake_torch.load

    saved: dict[str, object] = {}
    targets = ["torch", "_safe_torch_load", *module_names]
    for name in targets:
        if name in sys.modules:
            saved[name] = sys.modules[name]
    sys.modules["torch"] = mod
    sys.modules.pop("_safe_torch_load", None)
    for name in module_names:
        sys.modules.pop(name, None)

    try:
        loaded = [importlib.import_module(name) for name in module_names]
        yield loaded, fake_torch
    finally:
        for name in targets:
            if name in saved:
                sys.modules[name] = saved[name]  # type: ignore[assignment]
            else:
                sys.modules.pop(name, None)


class StrictUpstreamDiscoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_strict_upstream_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _create_fake_upstream(self, base: Path) -> Path:
        repo = base / "GPT-SoVITS-upstream"
        (repo / "GPT_SoVITS" / "module").mkdir(parents=True, exist_ok=True)
        (repo / "GPT_SoVITS" / "module" / "models.py").write_text("# stub\n", encoding="utf-8")
        return repo

    def test_strict_mode_ignores_temp_and_cwd_fallbacks(self) -> None:
        temp_base = self.root / "temp_dir"
        cwd_base = self.root / "cwd_dir"
        temp_repo = self._create_fake_upstream(temp_base)
        cwd_repo = self._create_fake_upstream(cwd_base)

        env = {
            "GPT_SOVITS_UPSTREAM": "",
            "TEMP": str(temp_base),
            "TMP": str(temp_base),
            "TMPDIR": str(temp_base),
        }
        with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(Path, "cwd", return_value=cwd_base):
            # Non-strict CLI mode still discovers TEMP fallback.
            self.assertEqual(v5_export.find_upstream(None, strict=False), temp_repo.resolve())
            # Strict web mode refuses TEMP/TMP/TMPDIR and CWD fallbacks.
            with self.assertRaises(FileNotFoundError):
                v5_export.find_upstream(None, strict=True)

            # Even if TEMP is unset, CWD fallback is also disabled in strict mode.
            with mock.patch.dict(os.environ, {"TEMP": "", "TMP": "", "TMPDIR": ""}, clear=False):
                self.assertEqual(v5_export.find_upstream(None, strict=False), cwd_repo.resolve())
                with self.assertRaises(FileNotFoundError):
                    v5_export.find_upstream(None, strict=True)

    def test_strict_mode_allows_explicit_and_env_upstream(self) -> None:
        pinned = self._create_fake_upstream(self.root / "pinned")
        env_repo = self._create_fake_upstream(self.root / "env")

        with mock.patch.dict(os.environ, {"GPT_SOVITS_UPSTREAM": str(env_repo)}, clear=False):
            self.assertEqual(v5_export.find_upstream(None, strict=True), env_repo.resolve())
            self.assertEqual(v5_export.find_upstream(str(pinned), strict=True), pinned.resolve())


class SafeCheckpointLoadingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="astratts_safe_ckpt_")
        self.root = Path(self._tmp.name)
        _SideEffectTracker.triggered = False

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_all_loaders_reject_malicious_reduce_payload_by_default(self) -> None:
        evil_pk = self.root / "evil.pth"
        evil_nopk = self.root / "evil_nopk.pth"
        _write_zip_checkpoint(evil_pk, {"weight": _EvilReducePayload()}, strip_pk=False)
        _write_zip_checkpoint(evil_nopk, {"weight": _EvilReducePayload()}, strip_pk=True)

        with _with_strict_fake_torch(
            "v5_export", "v2_converter", "v1_converter", "v5_vocoder_safetensors"
        ) as ((v5, v2, v1, voc), fake_torch):
            # v5_export.load_checkpoint (PK and stripped-PK)
            for p in (evil_pk, evil_nopk):
                with self.assertRaises(pickle.UnpicklingError):
                    v5.load_checkpoint(str(p))

            # v5_export._load_gpt_checkpoint (PK and stripped-PK)
            for p in (evil_pk, evil_nopk):
                with self.assertRaises(pickle.UnpicklingError):
                    v5._load_gpt_checkpoint(str(p))

            # v5_export.build_vocoder
            with mock.patch.object(v5, "_import_upstream", return_value={"torch": sys.modules["torch"], "Generator": mock.MagicMock()}):
                with self.assertRaises(pickle.UnpicklingError):
                    v5.build_vocoder(str(evil_pk))

            # v2_converter.load_checkpoint (PK and stripped-PK)
            for p in (evil_pk, evil_nopk):
                with self.assertRaises(pickle.UnpicklingError):
                    v2.load_checkpoint(str(p))

            # v1_converter.load_weights (PK and stripped-PK)
            for p in (evil_pk, evil_nopk):
                with self.assertRaises(pickle.UnpicklingError):
                    v1.load_weights(str(p))

            # v5_vocoder_safetensors.load_state
            with self.assertRaises(pickle.UnpicklingError):
                voc.load_state(evil_pk)

            self.assertFalse(_SideEffectTracker.triggered, "__reduce__ gadget must never execute by default")
            self.assertTrue(all(call["weights_only"] is True for call in fake_torch.calls))

    def test_stripped_pk_valid_checkpoints_load_with_weights_only_true(self) -> None:
        valid_nopk = self.root / "valid_nopk.pth"
        _write_zip_checkpoint(valid_nopk, {"weight": {"k": 123}, "config": {"sr": 32000}}, strip_pk=True)

        with _with_strict_fake_torch("v5_export", "v2_converter", "v1_converter") as ((v5, v2, v1), fake_torch):
            self.assertEqual(v5.load_checkpoint(str(valid_nopk))["weight"], {"k": 123})
            self.assertEqual(v5._load_gpt_checkpoint(str(valid_nopk))["weight"], {"k": 123})
            self.assertEqual(v2.load_checkpoint(str(valid_nopk))["weight"], {"k": 123})
            self.assertEqual(v1.load_weights(str(valid_nopk)), {"k": 123})
            self.assertTrue(all(call["weights_only"] is True for call in fake_torch.calls))

    def test_v1_converter_allows_utils_hparams_under_weights_only_true(self) -> None:
        with _with_strict_fake_torch("v1_converter") as ((v1,), fake_torch):
            # Ensure pickled object resolves as utils.HParams (matching legacy v1 checkpoints).
            v1.HParams.__module__ = "utils"
            hp = v1.HParams(data={"sampling_rate": 32000})
            v1_ckpt = self.root / "legacy_v1.pth"
            _write_zip_checkpoint(v1_ckpt, {"weight": {"layer.w": 1.0}, "config": hp}, strip_pk=False)

            loaded = v1.load_weights(str(v1_ckpt), "SoVITS")
            self.assertEqual(loaded, {"layer.w": 1.0})
            self.assertTrue(all(call["weights_only"] is True for call in fake_torch.calls))
            self.assertIn(v1.HParams, fake_torch.calls[-1]["safe_globals"])

    def test_explicit_allow_unsafe_pickle_flag_enables_legacy_fallback(self) -> None:
        legacy_ckpt = self.root / "legacy_reduce.pth"
        _write_zip_checkpoint(legacy_ckpt, {"weight": _EvilReducePayload()}, strip_pk=False)

        with _with_strict_fake_torch("v2_converter") as ((v2,), fake_torch):
            loaded = v2.load_checkpoint(str(legacy_ckpt), allow_unsafe_pickle=True)
            self.assertEqual(loaded["weight"], {"pwned": "executed"})
            self.assertTrue(_SideEffectTracker.triggered)
            self.assertEqual([c["weights_only"] for c in fake_torch.calls], [True, False])


if __name__ == "__main__":
    unittest.main(verbosity=2)
