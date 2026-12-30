#!/usr/bin/env python3
"""Verify an AstraTTS native model directory without loading tensor data.

The verifier is dependency-free (standard library only) so it also runs under
the bundled Windows converter runtime, which may not ship ``torch`` or
``safetensors``.  It checks the native V2/V2ProPlus and V5 directory contracts:

* required ``*.safetensors`` files and ``config.json`` (``sv_emb.npy`` for V2);
* safetensors container structure (header length/JSON, metadata schema/component,
  tensor count, dtype, data offsets and key tensor shapes) by reading only the
  JSON header;
* ``config.json`` values used by the runtime (sampling rate, model version,
  export options and the V5 block);
* the ``sv_emb.npy`` NumPy header (float32, 20480 elements) when present.

By default, ``__metadata__.source_sha256`` is verified against any matching
co-located ``*.onnx`` / ``vocoder.pth`` files when present (native-only
directories without ONNX files remain cleanly ``VALID``).  Pass
``--check-sources`` to also warn when source files are missing, or
``--skip-check-sources`` to disable source hashing.

Exit codes: ``0`` when the directory is valid (warnings allowed), ``1`` on errors.
"""

from __future__ import annotations

import argparse
import array
import ast
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

# Embedded Windows Python ignores the script directory (python311._pth); keep
# the import pattern consistent with _safetensors_compat.py for sibling modules.
_CONVERTER_DIR = str(Path(__file__).resolve().parent)
if _CONVERTER_DIR not in sys.path:
    sys.path.insert(0, _CONVERTER_DIR)

DTYPE_SIZES = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "F64": 8,
    "I8": 1,
    "U8": 1,
    "I16": 2,
    "U16": 2,
    "I32": 4,
    "U32": 4,
    "I64": 8,
    "U64": 8,
    "BOOL": 1,
}

# Tensor counts and key shapes mirror the converter scripts in this directory.
COMPONENT_SPECS: dict[str, dict[str, Any]] = {
    "ssl": {
        "components": {"ssl"},
        "schemas": {
            "astratts-ssl-inference-v1": {
                "tensor_count": 210,
                "dtypes": {"F32"},
                "key_tensors": {
                    "feature_extractor.conv0.norm.weight": ([512], "F32"),
                    "feature_extractor.conv0.norm.bias": ([512], "F32"),
                    "encoder.layer_norm.weight": ([768], "F32"),
                    "encoder.layer_norm.bias": ([768], "F32"),
                    "feature_projection.projection.weight": ([512, 768], "F32"),
                },
            },
        },
    },
    "bert": {
        "components": {"bert"},
        "schemas": {
            "astratts-bert-inference-v1": {
                "tensor_count": 357,
                "dtypes": {"F32"},
                "key_tensors": {
                    "embeddings.layer_norm.weight": ([1024], "F32"),
                    "embeddings.layer_norm.bias": ([1024], "F32"),
                    "embeddings.position_embeddings.weight": ([512, 1024], "F32"),
                    "embeddings.token_type_embeddings.weight": ([2, 1024], "F32"),
                    "embeddings.word_embeddings.weight": ([21128, 1024], "F32"),
                },
            },
        },
    },
    "vq_encoder": {
        "components": {"vq_encoder"},
        "schemas": {
            "astratts-vq-encoder-inference-v1": {
                "tensor_count": 3,
                "dtypes": {"F32"},
                "key_tensors": {
                    "quantizer.codebook": ([768, 1024], "F32"),
                    "ssl_proj.weight": ([768, 768, 2], "F32"),
                    "ssl_proj.bias": ([768], "F32"),
                },
            },
        },
    },
    "gpt_encoder": {
        "components": {"gpt_encoder"},
        "schemas": {
            "astratts-gpt-encoder-inference-v1": {
                "tensor_count": 296,
                "dtypes": {"F32"},
                "key_tensors": {
                    "position_table": ([4000, 512], "F32"),
                    "audio_embedding": ([1025, 512], "F32"),
                    "audio_alpha": ([1], "F32"),
                    "predict.weight": ([512, 1025], "F32"),
                    "bert_proj.weight": ([1024, 512], "F32"),
                    "bert_proj.bias": ([512], "F32"),
                },
            },
        },
    },
    "gpt_step": {
        "components": {"gpt_step"},
        "schemas": {
            "astratts-gpt-step-f32-inference-v1": {
                "tensor_count": 292,
                "dtypes": {"F32"},
                "key_tensors": {
                    "position_table": ([4000, 512], "F32"),
                    "audio_embedding": ([1025, 512], "F32"),
                    "audio_alpha": ([1], "F32"),
                    "predict.weight": ([1025, 512], "F32"),
                },
            },
            "astratts-gpt-step-inference-v1": {
                "tensor_count": 389,
                "dtypes": {"F32", "I8"},
                "quantized": True,
                "key_tensors": {
                    "position_table": ([4000, 512], "F32"),
                    "audio_embedding": ([1025, 512], "F32"),
                    "audio_alpha": ([1], "F32"),
                    "predict.weight": ([1025, 512], "I8"),
                    "predict.scale": ([1025], "F32"),
                },
            },
        },
    },
    "sovits": {
        "components": {"sovits"},
        "schemas": {
            "astratts-sovits-v2-inference-v1": {
                "tensor_count": 543,
                "dtypes": {"F32"},
                "key_tensors": {
                    "dec.conv_pre.weight": ([768, 192, 7], "F32"),
                    "dec.conv_post.weight": ([1, 24, 7], "F32"),
                    "enc_p.ssl_proj.weight": ([192, 768, 1], "F32"),
                    "quantizer.vq.layers.0._codebook.embed": ([1024, 768], "F32"),
                },
            },
        },
    },
    "v5_frontend": {
        "components": {"v5_frontend"},
        "schemas": {
            "astratts-v5-frontend-inference-v1": {
                "tensor_count": 3,
                "dtypes": {"F32"},
                "key_tensors": {
                    "spec_window": ([2048], "F32"),
                    "mel_window": ([1280], "F32"),
                    "mel_filter": ([100, 641], "F32"),
                },
            },
        },
    },
    "cfm_cond": {
        "components": {"cfm_cond"},
        "schemas": {
            "astratts-cfm-cond-inference-v1": {
                "tensor_count": 43,
                "dtypes": {"F32"},
                "key_tensors": {
                    "pos_embed": ([4096, 512], "F32"),
                    "input_embed.proj.weight": ([1024, 712], "F32"),
                    "input_embed.proj.bias": ([1024], "F32"),
                },
            },
        },
    },
    "cfm_step": {
        "components": {"cfm_step"},
        "schemas": {
            "astratts-cfm-step-inference-v1": {
                "tensor_count": 323,
                "dtypes": {"F32"},
                "key_tensors": {
                    "time_freq": ([128], "F32"),
                    "rope_freq": ([32], "F32"),
                    "input_embed.proj.weight": ([100, 1024], "F32"),
                    "proj_out.weight": ([1024, 100], "F32"),
                    "proj_out.bias": ([100], "F32"),
                    "time_mlp.0.weight": ([1024, 256], "F32"),
                },
            },
        },
    },
    "v5_encp": {
        "components": {"v5_encp"},
        "schemas": {
            "astratts-v5-encp-inference-v1": {
                "tensor_count": 292,
                "dtypes": {"F32"},
                "key_tensors": {
                    "enc_p.ssl_proj.weight": ([192, 768, 1], "F32"),
                    "enc_p.ssl_proj.bias": ([192], "F32"),
                    "bridge.0.weight": ([512, 192, 1], "F32"),
                    "quantizer.vq.layers.0._codebook.embed": ([1024, 768], "F32"),
                },
            },
        },
    },
    "vocoder": {
        "components": {"vocoder_48k", "vocoder"},
        "schemas": {
            "astratts-v5-vocoder-inference-v1": {
                "tensor_count": 194,
                "dtypes": {"F32"},
                "key_tensors": {
                    "conv_pre.weight": ([512, 100, 7], "F32"),
                    "conv_post.weight": ([1, 16, 7], "F32"),
                    "conv_pre.bias": ([512], "F32"),
                    "conv_post.bias": ([1], "F32"),
                },
            },
        },
    },
}

V2_COMPONENTS = ("ssl", "bert", "vq_encoder", "gpt_encoder", "gpt_step", "sovits")
V5_COMPONENTS = (
    "ssl",
    "bert",
    "vq_encoder",
    "gpt_encoder",
    "gpt_step",
    "v5_frontend",
    "cfm_cond",
    "cfm_step",
    "v5_encp",
    "vocoder",
)

SOURCE_FILES: dict[str, tuple[str, ...]] = {
    "ssl": ("ssl.onnx",),
    "bert": ("bert.onnx", "roberta.onnx"),
    "vq_encoder": ("vq_encoder.onnx",),
    "gpt_encoder": ("gpt_encoder.onnx",),
    "gpt_step": ("gpt_step.onnx",),
    "sovits": ("sovits.onnx",),
    "v5_frontend": ("v5_frontend.onnx",),
    "cfm_cond": ("cfm_cond.onnx",),
    "cfm_step": ("cfm_step.onnx",),
    "v5_encp": ("v5_encp.onnx",),
    "vocoder": ("vocoder.pth", "vocoder.pt", "vocoder_48k.onnx"),
}

SV_EMB_ELEMENTS = 20480
SUPPORTED_EXPORT_PRECISIONS = ("fp32", "fp16-weights")
NUMERIC_CHECK_MAX_TOL = 5e-3
NUMERIC_CHECK_INT8_MAX_TOL = 0.25
NUMERIC_CHECK_INT8_MIN_COSINE_SIM = 0.98
NUMERIC_CHECK_INT8_MIN_TOPK_OVERLAP = 0.70
GPT_STEP_INT8_COSINE_KEYS: tuple[str, ...] = (
    "gpt_step_topk_values_cosine",
    "gpt_step_k_new_cosine",
    "gpt_step_v_new_cosine",
)
GPT_STEP_INT8_OVERLAP_KEY = "gpt_step_topk_indices_overlap"
V5_REQUIRED_ORT_PARITY_SUBGRAPHS: tuple[tuple[str, str], ...] = (
    ("v5_frontend", "v5_frontend_"),
    ("vq_encoder", "vq_encoder_"),
    ("encp", "encp_"),
    ("cfm_cond", "cfm_cond_"),
    ("cfm_step", "cfm_step_"),
    ("cfm_step_masked", "cfm_step_masked_"),
    ("vocoder", "vocoder_"),
)
V5_CUSTOM_GPT_ORT_PARITY_SUBGRAPHS: tuple[tuple[str, str], ...] = (
    ("gpt_encoder", "gpt_encoder_"),
    ("gpt_step", "gpt_step_"),
)
VALUE_CHECK_CHUNK_BYTES = 1024 * 1024
FLOAT_DTYPES = frozenset({"F32", "F16", "BF16", "F64"})

V2_PROVENANCE_COMPONENTS: dict[str, dict[str, Any]] = {
    "gpt_encoder": {"checkpoint": "gpt", "min_anonymous": 98},
    "gpt_step": {"checkpoint": "gpt", "min_anonymous": 97},
    "sovits": {"checkpoint": "sovits", "min_anonymous": 9},
    "vq_encoder": {"checkpoint": "sovits", "min_anonymous": 1},
}
VALID_SV_EMB_SOURCES = {"ref_audio", "explicit_sv_emb", "template_fallback"}
EXPECTED_SV_EMB_FEATURE_PIPELINE = "kaldi_fbank_80_v1"


def _is_sha256_hex(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
        return True
    except ValueError:
        return False


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _new_entry(report: dict[str, Any], filename: str, kind: str) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "kind": kind,
        "exists": False,
        "errors": [],
        "warnings": [],
    }
    report["files"][filename] = entry
    return entry


def _err(report: dict[str, Any], filename: str | None, message: str) -> None:
    text = f"{filename}: {message}" if filename else message
    report["errors"].append(text)
    if filename:
        entry = report["files"].get(filename)
        if entry is not None:
            entry["errors"].append(message)


def _warn(report: dict[str, Any], filename: str | None, message: str) -> None:
    text = f"{filename}: {message}" if filename else message
    report["warnings"].append(text)
    if filename:
        entry = report["files"].get(filename)
        if entry is not None:
            entry["warnings"].append(message)


def detect_format(model_dir: Path, config: Any, explicit: str) -> tuple[str, str]:
    if explicit and explicit != "auto":
        if explicit not in ("v2", "v5"):
            raise ValueError(f"unknown format: {explicit}")
        return explicit, "explicit"

    version = ""
    sampling_rate: int | None = None
    if isinstance(config, dict):
        model = config.get("model")
        if isinstance(model, dict) and isinstance(model.get("version"), str):
            version = model["version"]
        elif isinstance(config.get("version"), str):
            version = config["version"]
        data = config.get("data")
        if isinstance(data, dict) and _is_int(data.get("sampling_rate")):
            sampling_rate = data["sampling_rate"]
        if not version:
            export_options = config.get("export_options")
            if isinstance(export_options, dict) and isinstance(export_options.get("model_version"), str):
                version = export_options["model_version"]

    if "v5" in version.lower():
        return "v5", "config.json model.version"
    if sampling_rate == 48000:
        return "v5", "config.json data.sampling_rate=48000"
    if version or sampling_rate is not None:
        return "v2", "config.json model.version" if version else "config.json data.sampling_rate"

    v5_markers = (
        "cfm_step.safetensors",
        "cfm_cond.safetensors",
        "v5_encp.safetensors",
        "v5_frontend.safetensors",
        "vocoder.safetensors",
    )
    if any((model_dir / name).is_file() for name in v5_markers):
        return "v5", "file presence"
    if (model_dir / "sovits.safetensors").is_file():
        return "v2", "file presence"
    return "v2", "default"


def find_shared_bert(model_dir: Path) -> Path | None:
    candidates: list[Path] = []
    for parent in model_dir.parents:
        candidates.append(parent / "shared" / "v1_extra" / "bert" / "bert.safetensors")
    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(repo_root / "resources" / "shared" / "v1_extra" / "bert" / "bert.safetensors")
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_file():
            return candidate.resolve()
    return None


def validate_config(
    path: Path,
    config: Any,
    load_error: str | None,
    fmt: str,
    report: dict[str, Any],
    *,
    strict: bool = False,
    allow_unverified_export: bool = False,
) -> None:
    entry = report["files"]["config.json"]
    if not path.is_file():
        _err(report, "config.json", "missing required file")
        return
    entry["exists"] = True
    entry["path"] = str(path)
    entry["size"] = path.stat().st_size
    if load_error is not None:
        _err(report, "config.json", f"invalid JSON: {load_error}")
        return
    if not isinstance(config, dict):
        _err(report, "config.json", "top-level JSON value must be an object")
        return

    data = config.get("data")
    if not isinstance(data, dict):
        _err(report, "config.json", "missing or invalid 'data' object")
    else:
        sampling_rate = data.get("sampling_rate")
        if not _is_int(sampling_rate) or sampling_rate <= 0:
            _err(report, "config.json", f"data.sampling_rate must be a positive integer, got {sampling_rate!r}")
        else:
            entry["sampling_rate"] = sampling_rate
            if sampling_rate != 32000:
                _warn(report, "config.json", f"data.sampling_rate is {sampling_rate} (expected 32000 for V2/V5 reference audio)")

    model = config.get("model")
    if not isinstance(model, dict):
        _err(report, "config.json", "missing or invalid 'model' object")
    else:
        version = model.get("version")
        if version is None:
            _warn(report, "config.json", "model.version is missing")
        elif not isinstance(version, str) or not version.strip():
            _err(report, "config.json", f"model.version must be a non-empty string, got {version!r}")
        else:
            entry["version"] = version
            lower = version.lower()
            if fmt == "v2" and "v2" not in lower:
                _warn(report, "config.json", f"model.version {version!r} does not contain 'v2' for a V2 model")
            if fmt == "v5" and "v5" not in lower:
                _warn(report, "config.json", f"model.version {version!r} does not contain 'v5' for a V5 model")

    export_options = config.get("export_options")
    if export_options is not None:
        if not isinstance(export_options, dict):
            _err(report, "config.json", "'export_options' must be an object")
        else:
            sample_steps = export_options.get("sample_steps")
            if sample_steps is not None:
                if not _is_int(sample_steps) or not 1 <= sample_steps <= 64:
                    _err(report, "config.json", f"export_options.sample_steps out of range: {sample_steps!r}")
                else:
                    entry["sample_steps"] = sample_steps
            cfg_rate = export_options.get("cfg_rate")
            if cfg_rate is not None:
                if not _is_number(cfg_rate) or not math.isfinite(float(cfg_rate)) or float(cfg_rate) < 0:
                    _err(report, "config.json", f"export_options.cfg_rate must be a non-negative finite number, got {cfg_rate!r}")
                else:
                    entry["cfg_rate"] = cfg_rate
                    if float(cfg_rate) > 10:
                        _warn(report, "config.json", f"export_options.cfg_rate unusually large: {cfg_rate!r}")

            precision = export_options.get("precision")
            if precision is not None:
                if not isinstance(precision, str) or precision not in SUPPORTED_EXPORT_PRECISIONS:
                    _err(
                        report,
                        "config.json",
                        f"export_options.precision must be one of {list(SUPPORTED_EXPORT_PRECISIONS)}, got {precision!r}",
                    )
                else:
                    entry["precision"] = precision

            _validate_numeric_check(
                export_options,
                fmt,
                report,
                entry,
                strict=strict,
                allow_unverified_export=allow_unverified_export,
            )
    elif fmt == "v5":
        if strict:
            _err(report, "config.json", "export_options missing (required in strict mode for V5)")
        else:
            _warn(report, "config.json", "export_options missing (V5 runtime defaults will be used)")

    if fmt == "v5":
        v5 = config.get("v5")
        if v5 is None:
            _warn(report, "config.json", "'v5' config block missing (runtime defaults will be used)")
        elif not isinstance(v5, dict):
            _err(report, "config.json", "'v5' must be an object")
        else:
            _validate_v5_block(v5, report)


def _validate_v5_block(v5: dict[str, Any], report: dict[str, Any]) -> None:
    def check_int(key: str, minimum: int, expected: int | None = None, warn_only: bool = False) -> None:
        if key not in v5:
            return
        value = v5[key]
        if not _is_int(value) or value < minimum:
            _err(report, "config.json", f"v5.{key} must be an integer >= {minimum}, got {value!r}")
            return
        if expected is not None and value != expected:
            message = f"v5.{key} is {value} (expected {expected})"
            if warn_only:
                _warn(report, "config.json", message)
            else:
                _err(report, "config.json", message)

    check_int("output_sampling_rate", 1, expected=48000)
    check_int("refer_sampling_rate", 1, expected=32000, warn_only=True)
    check_int("mel_channels", 1, expected=100, warn_only=True)
    check_int("vocoder_upsample", 1, expected=480, warn_only=True)
    check_int("refer_spec_channels", 1, expected=1025, warn_only=True)
    check_int("refer_style_channels", 1, expected=704, warn_only=True)
    check_int("semantic_frames_per_token", 1)
    check_int("reference_frames", 1)
    check_int("rolling_tail_frames", 0)
    check_int("max_target_chunk_frames", 1)
    check_int("total_chunk_frames", 1)
    check_int("stream_core_frames", 1)
    check_int("stream_lookahead_frames", 0)
    check_int("stream_overlap_frames", 0)
    check_int("stream_holdback_frames", 0)
    check_int("stream_left_context_frames", 0)
    check_int("stream_core_frames_max", 1)
    for key in (
        "refer_filter_length",
        "refer_hop_length",
        "refer_win_length",
        "mel_filter_length",
        "mel_hop_length",
        "mel_win_length",
    ):
        if key in v5 and (not _is_int(v5[key]) or v5[key] <= 0):
            _err(report, "config.json", f"v5.{key} must be a positive integer, got {v5[key]!r}")

    if "temperature" in v5:
        temperature = v5["temperature"]
        if not _is_number(temperature) or not math.isfinite(float(temperature)) or float(temperature) < 0:
            _err(report, "config.json", f"v5.temperature must be a non-negative finite number, got {temperature!r}")

    spec_min = v5.get("spec_min")
    spec_max = v5.get("spec_max")
    if spec_min is not None or spec_max is not None:
        if (
            not _is_number(spec_min)
            or not _is_number(spec_max)
            or not math.isfinite(float(spec_min))
            or not math.isfinite(float(spec_max))
        ):
            _err(report, "config.json", f"v5.spec_min/spec_max must be finite numbers, got {spec_min!r}/{spec_max!r}")
        elif float(spec_min) >= float(spec_max):
            _err(report, "config.json", f"v5.spec_min ({spec_min}) must be < v5.spec_max ({spec_max})")


def _match_v5_ort_parity_subgraph(key: str) -> str | None:
    if key.startswith("cfm_step_masked_"):
        return "cfm_step_masked"
    if key.startswith("cfm_step_"):
        return "cfm_step"
    for name, prefix in V5_REQUIRED_ORT_PARITY_SUBGRAPHS + V5_CUSTOM_GPT_ORT_PARITY_SUBGRAPHS:
        if name in ("cfm_step", "cfm_step_masked"):
            continue
        if key.startswith(prefix):
            return name
    return None


def _is_quantized_custom_gpt_step(
    export_options: dict[str, Any],
    fmt: str,
    report: dict[str, Any],
) -> bool:
    if fmt != "v5":
        return False
    weights = export_options.get("weights")
    if not isinstance(weights, dict) or weights.get("gpt_source") != "custom":
        return False
    injected = weights.get("gpt_injected_tensors")
    if not isinstance(injected, dict):
        return False
    step_stats = injected.get("gpt_step")
    if not isinstance(step_stats, dict) or "quantized_matched" not in step_stats:
        return False
    qm = step_stats.get("quantized_matched")
    if not _is_int(qm) or qm < 0:
        _err(
            report,
            "config.json",
            "export_options.weights.gpt_injected_tensors.gpt_step.quantized_matched "
            f"must be a non-negative integer, got {qm!r}",
        )
        return False
    return qm > 0


def _validate_gpt_step_int8_similarity(
    export_options: dict[str, Any],
    report: dict[str, Any],
    entry: dict[str, Any],
) -> bool:
    sim = export_options.get("gpt_step_int8_similarity")
    if not isinstance(sim, dict):
        _err(
            report,
            "config.json",
            "export_options.gpt_step_int8_similarity is required as an object when "
            "gpt_injected_tensors.gpt_step.quantized_matched > 0",
        )
        return False

    all_ok = True
    validated: dict[str, float] = {}

    for key in GPT_STEP_INT8_COSINE_KEYS:
        if key not in sim:
            _err(
                report,
                "config.json",
                f"export_options.gpt_step_int8_similarity.{key} is missing",
            )
            all_ok = False
            continue
        val = sim[key]
        if not _is_number(val) or not math.isfinite(float(val)):
            _err(
                report,
                "config.json",
                f"export_options.gpt_step_int8_similarity.{key} must be a finite number, got {val!r}",
            )
            all_ok = False
            continue
        fval = float(val)
        if fval < NUMERIC_CHECK_INT8_MIN_COSINE_SIM or fval > 1.0 + 1e-6:
            _err(
                report,
                "config.json",
                f"export_options.gpt_step_int8_similarity.{key} out of range "
                f"[{NUMERIC_CHECK_INT8_MIN_COSINE_SIM:g}, 1]: {fval!r}",
            )
            all_ok = False
            continue
        validated[key] = fval

    if GPT_STEP_INT8_OVERLAP_KEY not in sim:
        _err(
            report,
            "config.json",
            f"export_options.gpt_step_int8_similarity.{GPT_STEP_INT8_OVERLAP_KEY} is missing",
        )
        all_ok = False
    else:
        val = sim[GPT_STEP_INT8_OVERLAP_KEY]
        if not _is_number(val) or not math.isfinite(float(val)):
            _err(
                report,
                "config.json",
                f"export_options.gpt_step_int8_similarity.{GPT_STEP_INT8_OVERLAP_KEY} "
                f"must be a finite number, got {val!r}",
            )
            all_ok = False
        else:
            fval = float(val)
            if fval < NUMERIC_CHECK_INT8_MIN_TOPK_OVERLAP or fval > 1.0:
                _err(
                    report,
                    "config.json",
                    f"export_options.gpt_step_int8_similarity.{GPT_STEP_INT8_OVERLAP_KEY} out of range "
                    f"[{NUMERIC_CHECK_INT8_MIN_TOPK_OVERLAP:g}, 1]: {fval!r}",
                )
                all_ok = False
            else:
                validated[GPT_STEP_INT8_OVERLAP_KEY] = fval

    if validated:
        entry["gpt_step_int8_similarity"] = validated
    return all_ok


def _validate_numeric_check(
    export_options: dict[str, Any],
    fmt: str,
    report: dict[str, Any],
    entry: dict[str, Any],
    *,
    strict: bool = False,
    allow_unverified_export: bool = False,
) -> None:
    unverified_allowed = (
        allow_unverified_export
        and not strict
        and export_options.get("verified") is False
    )

    if "verified" in export_options:
        verified = export_options["verified"]
        if not isinstance(verified, bool):
            _err(
                report,
                "config.json",
                f"export_options.verified must be a boolean, got {type(verified).__name__}",
            )
        else:
            entry["verified"] = verified
            if not verified:
                msg = "export_options.verified is false (model was exported without numeric verification)"
                if unverified_allowed:
                    _warn(report, "config.json", msg)
                else:
                    _err(report, "config.json", msg)

    if "numeric_check" not in export_options or export_options["numeric_check"] is None:
        if fmt == "v5":
            msg = "export_options.numeric_check is missing (export parity was not recorded)"
            if strict:
                _err(report, "config.json", msg)
            else:
                _warn(report, "config.json", msg)
        return

    numeric_check = export_options["numeric_check"]
    if not isinstance(numeric_check, dict):
        _err(report, "config.json", f"export_options.numeric_check must be an object, got {type(numeric_check).__name__}")
        return
    if not numeric_check:
        msg = "export_options.numeric_check is empty (model was exported without numeric verification)"
        if unverified_allowed:
            _warn(report, "config.json", msg)
        else:
            _err(report, "config.json", msg)
        return

    is_quantized_gpt_step = _is_quantized_custom_gpt_step(export_options, fmt, report)
    int8_similarity_valid = False
    if is_quantized_gpt_step:
        int8_similarity_valid = _validate_gpt_step_int8_similarity(export_options, report, entry)

    max_err = 0.0
    valid_count = 0
    for check_name, value in numeric_check.items():
        if not _is_number(value) or not math.isfinite(float(value)):
            _err(
                report,
                "config.json",
                f"export_options.numeric_check.{check_name} must be a finite number, got {value!r}",
            )
            continue
        fval = float(value)
        use_int8_tol = (
            is_quantized_gpt_step
            and int8_similarity_valid
            and isinstance(check_name, str)
            and check_name.startswith("gpt_step_")
        )
        max_tol = NUMERIC_CHECK_INT8_MAX_TOL if use_int8_tol else NUMERIC_CHECK_MAX_TOL
        if fval < 0.0 or fval > max_tol:
            _err(
                report,
                "config.json",
                f"export_options.numeric_check.{check_name} out of range [0, {max_tol:g}]: {fval!r}",
            )
            continue
        valid_count += 1
        if fval > max_err:
            max_err = fval

    entry["numeric_check_count"] = len(numeric_check)
    if valid_count > 0:
        entry["numeric_check_max"] = max_err

    if fmt == "v5":
        weights = export_options.get("weights")
        is_custom_gpt = isinstance(weights, dict) and weights.get("gpt_source") == "custom"
        required_subgraphs = V5_REQUIRED_ORT_PARITY_SUBGRAPHS + (
            V5_CUSTOM_GPT_ORT_PARITY_SUBGRAPHS if is_custom_gpt else ()
        )
        matched_subgraphs: set[str] = set()
        for check_name in numeric_check:
            if isinstance(check_name, str):
                subgraph = _match_v5_ort_parity_subgraph(check_name)
                if subgraph is not None:
                    matched_subgraphs.add(subgraph)
        entry["ort_parity_subgraphs"] = sorted(matched_subgraphs)
        missing_subgraphs = [
            name for name, _ in required_subgraphs if name not in matched_subgraphs
        ]
        if not matched_subgraphs:
            _err(
                report,
                "config.json",
                "export_options.numeric_check contains no V5 ONNX Runtime parity keys "
                f"(missing all required subgraphs: {', '.join(missing_subgraphs)})",
            )
        elif missing_subgraphs:
            msg = (
                "export_options.numeric_check is missing V5 ONNX Runtime parity keys for subgraph(s): "
                + ", ".join(missing_subgraphs)
            )
            if strict:
                _err(report, "config.json", msg)
            else:
                _warn(report, "config.json", msg)


def _find_non_finite_in_chunk(chunk: bytes, dtype: str, base_index: int) -> tuple[int, str] | None:
    elem_size = DTYPE_SIZES[dtype]
    count = len(chunk) // elem_size
    if count == 0:
        return None

    if dtype == "F32":
        values = array.array("f")
        values.frombytes(chunk)
        if sys.byteorder != "little":
            values.byteswap()
        if math.isfinite(sum(values)):
            return None
        for idx, val in enumerate(values):
            if not math.isfinite(val):
                return base_index + idx, ("NaN" if math.isnan(val) else "Inf")
        return None

    if dtype == "F16":
        values = struct.unpack(f"<{count}e", chunk)
        if math.isfinite(sum(values)):
            return None
        for idx, val in enumerate(values):
            if not math.isfinite(val):
                return base_index + idx, ("NaN" if math.isnan(val) else "Inf")
        return None

    if dtype == "F64":
        values = array.array("d")
        values.frombytes(chunk)
        if sys.byteorder != "little":
            values.byteswap()
        if math.isfinite(sum(values)):
            return None
        for idx, val in enumerate(values):
            if not math.isfinite(val):
                return base_index + idx, ("NaN" if math.isnan(val) else "Inf")
        return None

    if dtype == "BF16":
        raw_bits = array.array("H")
        raw_bits.frombytes(chunk)
        if sys.byteorder != "little":
            raw_bits.byteswap()
        for idx, bits in enumerate(raw_bits):
            if (bits & 0x7F80) == 0x7F80:
                kind = "NaN" if (bits & 0x007F) != 0 else "Inf"
                return base_index + idx, kind
        return None

    return None


def _scan_float_payload(
    stream: Any,
    file_offset: int,
    byte_length: int,
    dtype: str,
    chunk_bytes: int = VALUE_CHECK_CHUNK_BYTES,
) -> tuple[int, str] | None:
    if byte_length <= 0 or dtype not in FLOAT_DTYPES:
        return None
    elem_size = DTYPE_SIZES[dtype]
    # Keep F16 unpack chunks modest to bound peak memory while remaining fast.
    if dtype == "F16":
        chunk_bytes = min(chunk_bytes, 128 * 1024)
    step = max(elem_size, (chunk_bytes // elem_size) * elem_size)

    stream.seek(file_offset)
    remaining = byte_length
    elem_index = 0
    while remaining > 0:
        to_read = step if remaining > step else remaining
        chunk = stream.read(to_read)
        if len(chunk) != to_read:
            return elem_index, "truncated"
        bad = _find_non_finite_in_chunk(chunk, dtype, elem_index)
        if bad is not None:
            return bad
        elem_index += to_read // elem_size
        remaining -= to_read
    return None


def validate_safetensors(
    path: Path,
    component: str,
    report: dict[str, Any],
    entry: dict[str, Any],
    *,
    check_values: bool = False,
) -> None:
    filename = path.name if not entry.get("shared") else "bert.safetensors"
    if not path.is_file():
        _err(report, filename, "missing required file")
        return
    entry["exists"] = True
    entry["path"] = str(path)
    size = path.stat().st_size
    entry["size"] = size
    if size < 8:
        _err(report, filename, f"file too small ({size} bytes)")
        return

    with path.open("rb") as stream:
        header_len_raw = stream.read(8)
        if len(header_len_raw) != 8:
            _err(report, filename, "truncated header length")
            return
        header_len = struct.unpack("<Q", header_len_raw)[0]
        entry["header_length"] = header_len
        if header_len == 0:
            _err(report, filename, "header length is 0")
            return
        if header_len > 64 * 1024 * 1024:
            _err(report, filename, f"header length {header_len} is unreasonably large")
            return
        if header_len > size - 8:
            _err(report, filename, f"header length {header_len} exceeds file size {size}")
            return
        raw_header = stream.read(header_len)
    if len(raw_header) != header_len:
        _err(report, filename, "truncated header JSON")
        return

    try:
        header = json.loads(raw_header.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - malformed container
        _err(report, filename, f"header JSON invalid: {exc}")
        return
    if not isinstance(header, dict):
        _err(report, filename, "header must be a JSON object")
        return

    metadata = header.get("__metadata__")
    if metadata is None:
        metadata = {}
    elif not isinstance(metadata, dict):
        _err(report, filename, "__metadata__ must be an object")
        metadata = {}
    entry["metadata"] = metadata
    schema = metadata.get("schema")
    actual_component = metadata.get("component")
    entry["schema"] = schema
    entry["component"] = actual_component

    spec = COMPONENT_SPECS[component]
    allowed_components = spec["components"]
    if actual_component not in allowed_components:
        _err(
            report,
            filename,
            f"unexpected __metadata__.component {actual_component!r} (expected {sorted(allowed_components)})",
        )
    schema_spec = spec["schemas"].get(schema) if isinstance(schema, str) else None
    if schema_spec is None:
        expected_schemas = ", ".join(sorted(spec["schemas"]))
        _err(report, filename, f"unexpected __metadata__.schema {schema!r} (expected one of: {expected_schemas})")
        # Keep validating the rest with the closest schema spec to surface all problems.
        if component == "gpt_step" and len([k for k in header if k != "__metadata__"]) == 389:
            schema_spec = spec["schemas"]["astratts-gpt-step-inference-v1"]
        else:
            schema_spec = next(iter(spec["schemas"].values()))

    data_len = size - 8 - header_len
    tensor_items = [(name, info) for name, info in header.items() if name != "__metadata__"]
    count = len(tensor_items)
    entry["tensor_count"] = count
    report["tensor_counts"][filename] = count

    tensors: dict[str, dict[str, Any]] = {}
    intervals: list[tuple[int, int, str]] = []
    for name, info in tensor_items:
        if not isinstance(info, dict):
            _err(report, filename, f"tensor {name!r}: entry must be an object")
            continue
        dtype = info.get("dtype")
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        if not isinstance(dtype, str) or dtype not in DTYPE_SIZES:
            _err(report, filename, f"tensor {name}: unsupported dtype {dtype!r}")
            continue
        if not isinstance(shape, list) or any((not _is_int(dim) or dim < 0) for dim in shape):
            _err(report, filename, f"tensor {name}: invalid shape {shape!r}")
            continue
        if (
            not isinstance(offsets, (list, tuple))
            or len(offsets) != 2
            or not _is_int(offsets[0])
            or not _is_int(offsets[1])
        ):
            _err(report, filename, f"tensor {name}: invalid data_offsets {offsets!r}")
            continue
        start, end = offsets
        if start < 0 or end < start:
            _err(report, filename, f"tensor {name}: invalid data_offsets [{start}, {end}]")
            continue

        tensors[name] = {"dtype": dtype, "shape": shape, "offsets": [start, end]}
        expected_bytes = math.prod(shape) * DTYPE_SIZES[dtype]
        if end - start != expected_bytes:
            _err(
                report,
                filename,
                f"tensor {name}: data_offsets span {end - start} bytes but shape {shape} {dtype} needs {expected_bytes}",
            )
            continue
        if end > data_len:
            _err(report, filename, f"tensor {name}: data_offsets end {end} exceeds data buffer size {data_len}")
            continue
        if end > start:
            intervals.append((start, end, name))

    dtypes = sorted({tensor["dtype"] for tensor in tensors.values()})
    entry["dtypes"] = dtypes
    allowed_dtypes = schema_spec["dtypes"]
    unexpected_dtypes = [dtype for dtype in dtypes if dtype not in allowed_dtypes]
    if unexpected_dtypes:
        examples = [name for name, tensor in tensors.items() if tensor["dtype"] in unexpected_dtypes][:3]
        _err(
            report,
            filename,
            f"unexpected dtype(s) {unexpected_dtypes} (allowed {sorted(allowed_dtypes)}); e.g. {examples}",
        )

    expected_count = schema_spec["tensor_count"]
    if count != expected_count:
        _err(report, filename, f"expected {expected_count} tensors, found {count}")

    for key_name, (expected_shape, expected_dtype) in schema_spec["key_tensors"].items():
        tensor = tensors.get(key_name)
        if tensor is None:
            _err(report, filename, f"missing required tensor {key_name}")
            continue
        if expected_shape != tensor["shape"]:
            _err(report, filename, f"tensor {key_name}: expected shape {expected_shape}, got {tensor['shape']}")
        if expected_dtype and tensor["dtype"] != expected_dtype:
            _err(report, filename, f"tensor {key_name}: expected dtype {expected_dtype}, got {tensor['dtype']}")

    if schema_spec.get("quantized"):
        _validate_quantized_gpt_step(tensors, report, filename)

    intervals.sort(key=lambda item: (item[0], item[1]))
    prev_end = 0
    gap_count = 0
    overlap_count = 0
    for start, end, name in intervals:
        if start < prev_end:
            if overlap_count < 5:
                _err(report, filename, f"tensor {name}: data_offsets [{start}, {end}] overlap previous tensor data")
            overlap_count += 1
        elif start > prev_end:
            if gap_count < 3:
                _warn(report, filename, f"gap in tensor data between bytes {prev_end} and {start}")
            gap_count += 1
        if end > prev_end:
            prev_end = end
    if intervals:
        if intervals[0][0] != 0:
            _warn(report, filename, f"tensor data does not start at offset 0 (first offset {intervals[0][0]})")
        if prev_end != data_len:
            _warn(report, filename, f"tensor data covers {prev_end} of {data_len} bytes")

    if check_values and tensors:
        data_base = 8 + header_len
        scannable = [
            (tensor["offsets"][0], tensor["offsets"][1], name, tensor["dtype"])
            for name, tensor in tensors.items()
            if tensor["dtype"] in FLOAT_DTYPES
            and tensor["offsets"][1] > tensor["offsets"][0]
            and tensor["offsets"][1] <= data_len
            and (tensor["offsets"][1] - tensor["offsets"][0])
            == math.prod(tensor["shape"]) * DTYPE_SIZES[tensor["dtype"]]
        ]
        scannable.sort(key=lambda item: item[0])
        non_finite_tensors: list[str] = []
        with path.open("rb") as stream:
            for start, end, name, dtype in scannable:
                bad = _scan_float_payload(stream, data_base + start, end - start, dtype)
                if bad is not None:
                    elem_idx, kind = bad
                    non_finite_tensors.append(name)
                    if len(non_finite_tensors) <= 10:
                        _err(
                            report,
                            filename,
                            f"tensor {name}: contains non-finite value ({kind} at element {elem_idx})",
                        )
        entry["values_checked"] = True
        if non_finite_tensors:
            entry["non_finite_tensors"] = non_finite_tensors


def _validate_quantized_gpt_step(tensors: dict[str, dict[str, Any]], report: dict[str, Any], filename: str) -> None:
    expected_weights: list[str] = []
    for layer in range(24):
        for projection in ("in_proj", "out_proj", "linear1", "linear2"):
            expected_weights.append(f"layers.{layer}.{projection}.weight")
    expected_weights.append("predict.weight")
    expected_set = set(expected_weights)

    for name, tensor in tensors.items():
        if tensor["dtype"] != "I8":
            continue
        if name not in expected_set:
            _err(report, filename, f"unexpected I8 tensor {name}")
        if not name.endswith(".weight"):
            _err(report, filename, f"I8 tensor {name} does not end with .weight")
            continue
        scale_name = name[: -len(".weight")] + ".scale"
        scale = tensors.get(scale_name)
        if scale is None:
            _err(report, filename, f"missing quantization scale tensor {scale_name}")
        elif scale["dtype"] != "F32":
            _err(report, filename, f"tensor {scale_name}: expected dtype F32, got {scale['dtype']}")

    for weight_name in expected_weights:
        tensor = tensors.get(weight_name)
        if tensor is None:
            _err(report, filename, f"missing quantized weight tensor {weight_name}")
            continue
        if tensor["dtype"] != "I8":
            _err(report, filename, f"tensor {weight_name}: expected dtype I8, got {tensor['dtype']}")
        scale_name = weight_name[: -len(".weight")] + ".scale"
        scale = tensors.get(scale_name)
        if scale is None:
            _err(report, filename, f"missing quantization scale tensor {scale_name}")
        elif scale["dtype"] != "F32":
            _err(report, filename, f"tensor {scale_name}: expected dtype F32, got {scale['dtype']}")


def validate_sv_emb(
    path: Path,
    report: dict[str, Any],
    entry: dict[str, Any],
    *,
    check_values: bool = False,
) -> None:
    if not path.is_file():
        _err(report, "sv_emb.npy", "missing required file")
        return
    entry["exists"] = True
    entry["path"] = str(path)
    size = path.stat().st_size
    entry["size"] = size
    try:
        with path.open("rb") as stream:
            magic = stream.read(6)
            if magic != b"\x93NUMPY":
                _err(report, "sv_emb.npy", f"invalid magic {magic!r}")
                return
            version_raw = stream.read(2)
            if len(version_raw) != 2:
                _err(report, "sv_emb.npy", "truncated version")
                return
            major, minor = version_raw[0], version_raw[1]
            if major == 1:
                header_len_raw = stream.read(2)
                if len(header_len_raw) != 2:
                    _err(report, "sv_emb.npy", "truncated header length")
                    return
                header_len = struct.unpack("<H", header_len_raw)[0]
            elif major in (2, 3):
                header_len_raw = stream.read(4)
                if len(header_len_raw) != 4:
                    _err(report, "sv_emb.npy", "truncated header length")
                    return
                header_len = struct.unpack("<I", header_len_raw)[0]
            else:
                _err(report, "sv_emb.npy", f"unsupported npy version {major}.{minor}")
                return
            header_offset = stream.tell()
            if header_len == 0 or header_offset + header_len > size:
                _err(report, "sv_emb.npy", f"invalid header length {header_len} for file size {size}")
                return
            raw_header = stream.read(header_len)
    except OSError as exc:
        _err(report, "sv_emb.npy", f"cannot read file: {exc}")
        return

    try:
        header = ast.literal_eval(raw_header.decode("latin1").strip())
    except Exception as exc:  # noqa: BLE001 - malformed header
        _err(report, "sv_emb.npy", f"invalid npy header: {exc}")
        return
    if not isinstance(header, dict):
        _err(report, "sv_emb.npy", "npy header must be a dict")
        return

    descr = header.get("descr")
    shape = header.get("shape")
    fortran_order = header.get("fortran_order")
    entry["dtype"] = descr
    entry["shape"] = list(shape) if isinstance(shape, tuple) else shape
    if descr not in ("<f4", "=f4", "|f4"):
        _err(report, "sv_emb.npy", f"expected float32 dtype '<f4', got {descr!r}")
    if not isinstance(shape, tuple) or any((not _is_int(dim) or dim < 0) for dim in shape):
        _err(report, "sv_emb.npy", f"invalid shape {shape!r}")
        return
    if not isinstance(fortran_order, bool):
        _err(report, "sv_emb.npy", f"invalid fortran_order {fortran_order!r}")
    elif fortran_order:
        _warn(report, "sv_emb.npy", "fortran_order is True (expected C-order float32 vector)")
    elements = math.prod(shape) if shape else 1
    entry["elements"] = elements
    if elements != SV_EMB_ELEMENTS:
        _err(report, "sv_emb.npy", f"expected {SV_EMB_ELEMENTS} float32 elements, got {elements} (shape {shape})")
    expected_size = header_offset + header_len + elements * 4
    if size != expected_size:
        _err(report, "sv_emb.npy", f"file size {size} does not match expected {expected_size} bytes")
        return

    if check_values and not entry.get("errors"):
        with path.open("rb") as stream:
            bad = _scan_float_payload(stream, header_offset + header_len, elements * 4, "F32")
        entry["values_checked"] = True
        if bad is not None:
            elem_idx, kind = bad
            _err(report, "sv_emb.npy", f"contains non-finite value ({kind} at element {elem_idx})")


def _validate_v2_provenance(
    config: Any,
    model_dir: Path,
    report: dict[str, Any],
    *,
    strict: bool = False,
) -> None:
    """Validate V2ProPlus checkpoint, injected tensor, and sv_emb.npy provenance."""
    if not isinstance(config, dict):
        return
    if "provenance" not in config or config["provenance"] is None:
        msg = (
            "missing V2ProPlus 'provenance' block "
            "(verified checkpoint hashes, injected tensor counts, and sv_emb provenance)"
        )
        if strict:
            _err(report, "config.json", msg)
        else:
            _warn(report, "config.json", msg)
        return
    prov = config["provenance"]
    if not isinstance(prov, dict):
        _err(report, "config.json", f"provenance must be an object, got {type(prov).__name__}")
        return

    report["provenance"] = {"verified": False}

    # 1. Checkpoint SHA-256 hashes
    checkpoints = prov.get("checkpoints")
    ckpt_hashes: dict[str, str] = {}
    if not isinstance(checkpoints, dict):
        _err(report, "config.json", "provenance.checkpoints must be an object containing 'gpt' and 'sovits'")
    else:
        for ckpt_kind in ("gpt", "sovits"):
            info = checkpoints.get(ckpt_kind)
            sha = info.get("sha256") if isinstance(info, dict) else None
            if not _is_sha256_hex(sha):
                _err(
                    report,
                    "config.json",
                    f"provenance.checkpoints.{ckpt_kind}.sha256 must be a 64-char hex SHA-256 digest, got {sha!r}",
                )
            else:
                ckpt_hashes[ckpt_kind] = sha.lower()

    # 2. Injected tensor counts
    injected = prov.get("injected_tensors")
    expected_matched: dict[str, int] = {}
    if not isinstance(injected, dict):
        _err(report, "config.json", "provenance.injected_tensors must be an object")
    else:
        for comp, spec in V2_PROVENANCE_COMPONENTS.items():
            stats = injected.get(comp)
            if not isinstance(stats, dict):
                _err(report, "config.json", f"provenance.injected_tensors.{comp} is missing")
                continue
            matched = stats.get("matched")
            total = stats.get("total")
            anon = stats.get("anonymous_matched")
            if not _is_int(matched) or not _is_int(total) or total <= 0 or matched != total:
                _err(
                    report,
                    "config.json",
                    f"provenance.injected_tensors.{comp}: expected matched == total > 0, got matched={matched!r}, total={total!r}",
                )
            else:
                expected_matched[comp] = matched
            min_anon = spec["min_anonymous"]
            if not _is_int(anon) or anon < min_anon:
                _err(
                    report,
                    "config.json",
                    f"provenance.injected_tensors.{comp}.anonymous_matched must be >= {min_anon}, got {anon!r}",
                )

    # 3. sv_emb.npy provenance
    sv_prov = prov.get("sv_emb")
    sv_sha_expected: str | None = None
    if not isinstance(sv_prov, dict):
        _err(report, "config.json", "provenance.sv_emb is missing")
    else:
        sv_source = sv_prov.get("source")
        if sv_source not in VALID_SV_EMB_SOURCES:
            _err(
                report,
                "config.json",
                f"provenance.sv_emb.source must be one of {sorted(VALID_SV_EMB_SOURCES)}, got {sv_source!r}",
            )
        elif sv_source == "template_fallback":
            _warn(report, "sv_emb.npy", "provenance indicates explicit template_fallback speaker embedding")
        elif sv_source == "ref_audio":
            feat_pipeline = sv_prov.get("feature_pipeline")
            if feat_pipeline != EXPECTED_SV_EMB_FEATURE_PIPELINE:
                if feat_pipeline is None:
                    _warn(
                        report,
                        "sv_emb.npy",
                        f"provenance.sv_emb is missing 'feature_pipeline' (expected {EXPECTED_SV_EMB_FEATURE_PIPELINE!r}); "
                        "sv_emb.npy may have been generated with legacy non-Kaldi FBank/resampling — "
                        "reconvert with updated v2_converter.py --ref_audio",
                    )
                else:
                    _warn(
                        report,
                        "sv_emb.npy",
                        f"provenance.sv_emb.feature_pipeline is {feat_pipeline!r} "
                        f"(expected {EXPECTED_SV_EMB_FEATURE_PIPELINE!r}); "
                        "reconvert with updated v2_converter.py --ref_audio",
                    )
        sv_sha = sv_prov.get("sha256")
        if not _is_sha256_hex(sv_sha):
            _err(
                report,
                "config.json",
                f"provenance.sv_emb.sha256 must be a 64-char hex SHA-256 digest, got {sv_sha!r}",
            )
        else:
            sv_sha_expected = sv_sha.lower()
            sv_path = model_dir / "sv_emb.npy"
            if sv_path.is_file():
                actual_sv_sha = _sha256_file(sv_path).lower()
                if actual_sv_sha != sv_sha_expected:
                    _err(
                        report,
                        "sv_emb.npy",
                        f"SHA-256 mismatch vs config.json provenance: expected {sv_sha_expected[:12]}..., got {actual_sv_sha[:12]}...",
                    )

    # 4. Cross-check safetensors __metadata__ provenance
    for comp, spec in V2_PROVENANCE_COMPONENTS.items():
        filename = f"{comp}.safetensors"
        entry = report["files"].get(filename)
        if not entry or not entry.get("exists"):
            continue
        metadata = entry.get("metadata") or {}
        ckpt_kind = spec["checkpoint"]
        meta_ckpt_sha = metadata.get("checkpoint_sha256")
        if not _is_sha256_hex(meta_ckpt_sha):
            _err(report, filename, "missing or invalid __metadata__.checkpoint_sha256 provenance")
        elif ckpt_kind in ckpt_hashes and meta_ckpt_sha.lower() != ckpt_hashes[ckpt_kind]:
            _err(
                report,
                filename,
                f"__metadata__.checkpoint_sha256 ({meta_ckpt_sha[:12]}...) does not match config.json provenance ({ckpt_hashes[ckpt_kind][:12]}...)",
            )

        meta_injected = metadata.get("injected_tensors")
        if not isinstance(meta_injected, str) or not meta_injected.isdigit() or int(meta_injected) <= 0:
            _err(report, filename, "missing or invalid __metadata__.injected_tensors provenance")
        elif comp in expected_matched and int(meta_injected) != expected_matched[comp]:
            _err(
                report,
                filename,
                f"__metadata__.injected_tensors ({meta_injected}) does not match config.json provenance ({expected_matched[comp]})",
            )

        meta_sv_sha = metadata.get("sv_emb_sha256")
        if meta_sv_sha is not None:
            if not _is_sha256_hex(meta_sv_sha):
                _err(report, filename, f"invalid __metadata__.sv_emb_sha256: {meta_sv_sha!r}")
            elif sv_sha_expected and meta_sv_sha.lower() != sv_sha_expected:
                _err(
                    report,
                    filename,
                    f"__metadata__.sv_emb_sha256 ({meta_sv_sha[:12]}...) does not match config.json provenance ({sv_sha_expected[:12]}...)",
                )

    report["provenance"]["verified"] = len(report["errors"]) == 0


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_sources_impl(
    report: dict[str, Any],
    model_dir: Path,
    shared_bert_path: Path | None,
    source_overrides: dict[str, Path] | None = None,
    *,
    warn_missing: bool = True,
) -> None:
    cache: dict[Path, str] = {}
    for filename, entry in report["files"].items():
        if entry.get("kind") != "safetensors" or not entry.get("exists"):
            continue
        if entry.get("errors"):
            report["sources"][filename] = {"status": "skipped-invalid"}
            continue
        component = filename[: -len(".safetensors")] if filename.endswith(".safetensors") else filename
        metadata = entry.get("metadata") or {}
        source_sha = metadata.get("source_sha256")
        if not isinstance(source_sha, str) or not source_sha.strip():
            if warn_missing:
                _warn(report, filename, "--check-sources: metadata has no source_sha256; skipped")
                report["sources"][filename] = {"status": "no-metadata"}
            continue

        names = SOURCE_FILES.get(component, ())
        if component == "vocoder":
            vocoder_format = metadata.get("format")
            if vocoder_format == "pt":
                names = ("vocoder.pth", "vocoder.pt")
            elif vocoder_format == "onnx":
                names = ("vocoder_48k.onnx",)
        candidates: list[Path] = []
        if source_overrides:
            override = source_overrides.get(component)
            if override is None:
                override = source_overrides.get(filename)
            if override is not None:
                candidates.append(Path(override).expanduser())
        if component == "bert" and entry.get("shared") and shared_bert_path is not None:
            for name in ("roberta.onnx", "bert.onnx"):
                candidates.append(shared_bert_path.parent / name)
            for name in names:
                candidates.append(model_dir / name)
        else:
            for name in names:
                candidates.append(model_dir / name)
            if component == "bert" and shared_bert_path is not None:
                for name in ("roberta.onnx", "bert.onnx"):
                    candidates.append(shared_bert_path.parent / name)

        seen: set[str] = set()
        source_path: Path | None = None
        for candidate in candidates:
            key = str(candidate)
            if key in seen:
                continue
            seen.add(key)
            if candidate.is_file():
                source_path = candidate.resolve()
                break
        if source_path is None:
            if warn_missing:
                _warn(
                    report,
                    filename,
                    f"--check-sources: source file not found ({', '.join(names) or 'unknown'}); skipped",
                )
            report["sources"][filename] = {"status": "missing", "expected": list(names)}
            continue

        actual = cache.get(source_path)
        if actual is None:
            actual = _sha256_file(source_path)
            cache[source_path] = actual
        expected = source_sha.strip().lower()
        if actual.lower() != expected:
            _err(
                report,
                filename,
                f"--check-sources: source_sha256 mismatch for {source_path.name}: metadata {expected[:12]}... != actual {actual[:12]}...",
            )
            report["sources"][filename] = {
                "status": "mismatch",
                "source": str(source_path),
                "expected": expected,
                "actual": actual,
            }
        else:
            report["sources"][filename] = {
                "status": "verified",
                "source": str(source_path),
                "sha256": actual,
            }


def verify_model_dir(
    model_dir: str | Path,
    fmt: str = "auto",
    shared_bert: str | Path | None = None,
    check_sources: bool | None = None,
    check_values: bool = False,
    strict: bool = False,
    source_overrides: dict[str, Path] | None = None,
    allow_unverified_export: bool = False,
) -> dict[str, Any]:
    """Verify ``model_dir`` and return a structured report (never raises for invalid dirs)."""
    model_path = Path(model_dir).expanduser()
    report: dict[str, Any] = {
        "model_dir": str(model_path),
        "format": None,
        "format_source": None,
        "valid": False,
        "files": {},
        "tensor_counts": {},
        "errors": [],
        "warnings": [],
        "sources": {},
    }
    if not model_path.exists() or not model_path.is_dir():
        _err(report, None, f"model directory not found: {model_path}")
        report["format"] = fmt if fmt in ("v2", "v5") else "unknown"
        return report

    config_path = model_path / "config.json"
    config_data: Any = None
    config_load_error: str | None = None
    if config_path.is_file():
        try:
            config_data = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - reported as validation error
            config_load_error = str(exc)

    explicit_shared = Path(shared_bert).expanduser() if shared_bert is not None else None
    shared_bert_path: Path | None = None
    if explicit_shared is not None:
        if explicit_shared.is_file():
            shared_bert_path = explicit_shared.resolve()
        else:
            _err(report, None, f"shared BERT file not found: {explicit_shared}")
    if shared_bert_path is None:
        shared_bert_path = find_shared_bert(model_path)

    try:
        resolved_format, format_source = detect_format(model_path, config_data, fmt)
    except ValueError as exc:
        _err(report, None, str(exc))
        report["format"] = "unknown"
        return report
    report["format"] = resolved_format
    report["format_source"] = format_source

    _new_entry(report, "config.json", "config")
    validate_config(
        config_path,
        config_data,
        config_load_error,
        resolved_format,
        report,
        strict=strict,
        allow_unverified_export=allow_unverified_export,
    )

    components = V2_COMPONENTS if resolved_format == "v2" else V5_COMPONENTS
    for component in components:
        filename = f"{component}.safetensors"
        entry = _new_entry(report, filename, "safetensors")
        model_file = model_path / filename
        if component == "bert" and not model_file.is_file():
            if shared_bert_path is not None and shared_bert_path.is_file():
                entry["shared"] = True
                _warn(
                    report,
                    filename,
                    f"not in model directory; validating shared BERT at {shared_bert_path}",
                )
                validate_safetensors(shared_bert_path, component, report, entry, check_values=check_values)
            else:
                entry["path"] = str(model_file)
                _err(
                    report,
                    filename,
                    "missing required file (shared BERT not found; pass --shared-bert)",
                )
        else:
            entry["path"] = str(model_file)
            validate_safetensors(model_file, component, report, entry, check_values=check_values)

    if resolved_format == "v5" and (model_path / "sovits.safetensors").is_file():
        _warn(report, None, "sovits.safetensors is present in a V5 model directory (unused by the V5 runtime)")

    sv_entry = _new_entry(report, "sv_emb.npy", "npy")
    sv_path = model_path / "sv_emb.npy"
    if not sv_path.is_file():
        if resolved_format == "v2":
            _err(report, "sv_emb.npy", "missing required file")
        else:
            sv_entry["optional"] = True
            _warn(report, "sv_emb.npy", "not present (optional for V5)")
    else:
        validate_sv_emb(sv_path, report, sv_entry, check_values=check_values)

    if resolved_format == "v2":
        _validate_v2_provenance(config_data, model_path, report, strict=strict)

    if check_sources is not False:
        _check_sources_impl(
            report,
            model_path,
            shared_bert_path,
            source_overrides=source_overrides,
            warn_missing=bool(check_sources),
        )

    report["valid"] = len(report["errors"]) == 0
    return report


def format_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"Model directory: {report.get('model_dir')}")
    lines.append(f"Format: {report.get('format')} ({report.get('format_source')})")
    for filename, entry in report.get("files", {}).items():
        kind = entry.get("kind")
        if not entry.get("exists"):
            if entry.get("optional"):
                lines.append(f"  SKIP {filename}: not present (optional)")
            else:
                lines.append(f"  MISS {filename}: missing")
            continue
        status = "FAIL" if entry.get("errors") else "OK  "
        if kind == "config":
            details = [f"version={entry.get('version')}", f"sampling_rate={entry.get('sampling_rate')}"]
            if entry.get("sample_steps") is not None:
                details.append(f"sample_steps={entry.get('sample_steps')}")
            if entry.get("cfg_rate") is not None:
                details.append(f"cfg_rate={entry.get('cfg_rate')}")
            if entry.get("precision") is not None:
                details.append(f"precision={entry.get('precision')}")
            lines.append(f"  {status} config.json: " + ", ".join(details))
        elif kind == "safetensors":
            dtypes = "/".join(entry.get("dtypes") or []) or "?"
            shared = f" [shared: {entry.get('path')}]" if entry.get("shared") else ""
            lines.append(
                f"  {status} {filename}: {entry.get('tensor_count', 0)} tensors, {dtypes}, "
                f"{entry.get('size', 0):,} bytes, schema={entry.get('schema')}{shared}"
            )
        elif kind == "npy":
            shape = entry.get("shape")
            lines.append(
                f"  {status} sv_emb.npy: shape={shape}, dtype={entry.get('dtype')}, elements={entry.get('elements')}"
            )
    for filename, info in (report.get("sources") or {}).items():
        if info.get("status") == "verified":
            lines.append(f"  OK   source_sha256 {filename} <- {info.get('source')}")
    for warning in report.get("warnings", []):
        lines.append(f"WARN: {warning}")
    for error in report.get("errors", []):
        lines.append(f"ERROR: {error}")
    status = "VALID" if report.get("valid") else "INVALID"
    lines.append(
        f"Result: {status} ({len(report.get('errors', []))} errors, {len(report.get('warnings', []))} warnings)"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("model_dir", type=Path, help="native model directory to verify")
    parser.add_argument("--format", choices=["auto", "v2", "v5"], default="auto")
    parser.add_argument("--json", action="store_true", help="emit the verification report as JSON")
    sources_group = parser.add_mutually_exclusive_group()
    sources_group.add_argument(
        "--check-sources",
        dest="check_sources",
        action="store_const",
        const=True,
        help="verify __metadata__.source_sha256 against available source ONNX/checkpoint files and warn when missing",
    )
    sources_group.add_argument(
        "--skip-check-sources",
        dest="check_sources",
        action="store_const",
        const=False,
        help="skip verifying __metadata__.source_sha256 against co-located ONNX/checkpoint files",
    )
    parser.set_defaults(check_sources=None)
    parser.add_argument(
        "--check-values",
        action="store_true",
        help="stream F32/F16 tensor payloads and sv_emb.npy in bounded chunks to reject NaN/Inf values",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="treat missing V5 export_options.numeric_check or missing V2 provenance metadata as an error instead of a warning",
    )
    parser.add_argument(
        "--shared-bert",
        type=Path,
        default=None,
        help="shared bert.safetensors path (default: auto-detect resources/shared/v1_extra/bert/bert.safetensors)",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress the human summary; print errors only")
    args = parser.parse_args(argv)

    report = verify_model_dir(
        args.model_dir,
        fmt=args.format,
        shared_bert=args.shared_bert,
        check_sources=args.check_sources,
        check_values=args.check_values,
        strict=args.strict,
    )
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    elif not args.quiet:
        print(format_report(report))
    elif not report["valid"]:
        for error in report["errors"]:
            print(f"ERROR: {error}", file=sys.stderr)
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
