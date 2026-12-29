"""Convert a converted AstraTTS V2/V5 model directory to native safetensors.

This is the single native conversion orchestrator used by ``v2_converter.py`` and
the Web converter.  It consumes the ONNX graphs produced by the existing
converters and writes the ``*.safetensors`` files that the no-ORT V2 engine
loads at runtime.

Supported model families
------------------------
* ``v2`` / v2ProPlus: ``ssl``, ``bert``, ``gpt_encoder``, ``gpt_step``,
  ``vq_encoder``, ``sovits`` (+ ``sv_emb.npy`` copied from templates if needed).
* ``v5`` (v5turbo / v5dev): the common graphs above plus ``v5_frontend``,
  ``cfm_cond``, ``cfm_step``, ``v5_encp`` and ``vocoder`` (built from
  ``vocoder.pth`` / ``vocoder.pt`` or ``vocoder_48k.onnx``).

Usage::

    python native_safetensors.py --model-dir resources/models_v2/v5turbo \
        --templates resources/models_v2/default --vocoder path/to/vocoder.pth

    python native_safetensors.py --model-dir resources/models_v2/default --format v2
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

CONVERTER_DIR = Path(__file__).resolve().parent
REPO_ROOT = CONVERTER_DIR.parents[1]

# Embedded Windows Python ignores the script directory (python311._pth); make
# sibling converter modules importable when invoked directly.
if str(CONVERTER_DIR) not in sys.path:
    sys.path.insert(0, str(CONVERTER_DIR))

SCRIPTS = {
    "bert": "bert_safetensors.py",
    "ssl": "ssl_safetensors.py",
    "gpt_encoder": "gpt_encoder_safetensors.py",
    "gpt_step": "gpt_step_safetensors.py",
    "vq_encoder": "vq_encoder_safetensors.py",
    "sovits": "sovits_safetensors.py",
    "v5_frontend": "v5_frontend_safetensors.py",
    "cfm_cond": "cfm_cond_safetensors.py",
    "cfm_step": "cfm_step_safetensors.py",
    "v5_encp": "v5_encp_safetensors.py",
    "vocoder": "v5_vocoder_safetensors.py",
}

COMMON = ("ssl", "bert", "gpt_encoder", "gpt_step", "vq_encoder")
V2_PARTS = COMMON + ("sovits",)
V5_PARTS = COMMON + ("v5_frontend", "cfm_cond", "cfm_step", "v5_encp", "vocoder")

ONNX_SOURCE = {
    "bert": "bert.onnx",
    "ssl": "ssl.onnx",
    "gpt_encoder": "gpt_encoder.onnx",
    "gpt_step": "gpt_step.onnx",
    "vq_encoder": "vq_encoder.onnx",
    "sovits": "sovits.onnx",
    "v5_frontend": "v5_frontend.onnx",
    "cfm_cond": "cfm_cond.onnx",
    "cfm_step": "cfm_step.onnx",
    "v5_encp": "v5_encp.onnx",
    "vocoder": "vocoder_48k.onnx",
}


def detect_format(model_dir: Path, templates: Path | None, explicit: str | None) -> str:
    if explicit and explicit != "auto":
        if explicit not in ("v2", "v5"):
            raise ValueError(f"unknown format: {explicit}")
        return explicit

    if (model_dir / "sovits.onnx").is_file() and not (model_dir / "cfm_step.onnx").is_file():
        return "v2"
    if any((model_dir / name).is_file() for name in
           ("cfm_step.onnx", "cfm_cond.onnx", "v5_encp.onnx", "vocoder_48k.onnx")):
        return "v5"
    # Fall back to config.json export metadata if present.
    config_path = model_dir / "config.json"
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(config, dict):
                model = config.get("model")
                model_version = (
                    model.get("version")
                    if isinstance(model, dict) and isinstance(model.get("version"), str)
                    else None
                )
                version = str(
                    model_version
                    or config.get("version")
                    or config.get("model_version")
                    or ""
                ).strip().lower()
                if "v5" in version:
                    return "v5"
                if "v2" in version:
                    return "v2"
                export_opts = config.get("export_options")
                if isinstance(export_opts, dict) and export_opts.get("model_version"):
                    return "v5"
        except Exception:
            pass
    if templates is not None and (templates / "sovits.onnx").is_file() and not (model_dir / "cfm_step.onnx").is_file():
        # A directory with only shared ONNX files is ambiguous; require explicit --format.
        pass
    raise ValueError(
        f"cannot detect model format in {model_dir}: expected sovits.onnx (v2) or "
        "cfm_step.onnx/v5_encp.onnx (v5); pass --format v2|v5 explicitly"
    )


def resolve_source(part: str, model_dir: Path, templates: Path | None, vocoder: Path | None) -> Path:
    if part == "vocoder":
        candidates = []
        if vocoder is not None:
            candidates.append(vocoder)
        candidates.extend([model_dir / "vocoder.pth", model_dir / "vocoder.pt"])
        if templates is not None:
            candidates.extend([templates / "vocoder.pth", templates / "vocoder.pt"])
        onnx_name = ONNX_SOURCE["vocoder"]
        candidates.append(model_dir / onnx_name)
        if templates is not None:
            candidates.append(templates / onnx_name)
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(
            f"v5 vocoder conversion needs vocoder.pth, vocoder.pt, or {onnx_name}; "
            f"pass --vocoder <path> or place one in {model_dir}"
            + (f" or {templates}" if templates is not None else "")
        )

    name = ONNX_SOURCE[part]
    candidates = [model_dir / name]
    if templates is not None:
        candidates.append(templates / name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"{part}: source {name} not found in {model_dir}"
        + (f" or {templates}" if templates is not None else "")
    )


PROVENANCE_PARTS = {"gpt_encoder", "gpt_step", "vq_encoder", "sovits"}


def convert_part(
    part: str,
    source: Path,
    output: Path,
    provenance_json: Path | None = None,
    *,
    allow_unsafe_pickle: bool = False,
) -> None:
    script = CONVERTER_DIR / SCRIPTS[part]
    if not script.is_file():
        raise FileNotFoundError(f"converter script missing: {script}")
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(script),
        "--source", str(source),
        "--output", str(output),
        "--force",
    ]
    if provenance_json is not None and part in PROVENANCE_PARTS:
        cmd.extend(["--provenance-json", str(provenance_json)])
    if allow_unsafe_pickle and part == "vocoder":
        cmd.append("--allow-unsafe-pickle")
    print(f"[native] {part}: {source.name} -> {output.name}", flush=True)
    env = os.environ.copy()
    # Embedded Windows Python uses python311._pth (isolated path), so make the
    # converter directory importable for sibling modules such as the compat shim.
    existing_py_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(CONVERTER_DIR) + (os.pathsep + existing_py_path if existing_py_path else "")
    proc = subprocess.run(cmd, cwd=str(CONVERTER_DIR), env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"{part} conversion failed (exit {proc.returncode}): {script.name}")
    if not output.is_file() or output.stat().st_size <= 0:
        raise RuntimeError(f"{part} conversion produced no output: {output}")


def ensure_sv_emb(
    model_dir: Path,
    templates: Path | None,
    *,
    allow_template_fallback: bool = False,
    fmt: str = "v2",
) -> Path | None:
    dst = model_dir / "sv_emb.npy"
    if dst.is_file() and dst.stat().st_size > 0:
        return dst
    if fmt == "v5":
        if templates is not None and (templates / "sv_emb.npy").is_file():
            src = templates / "sv_emb.npy"
            print(f"[native] copying optional v5 sv_emb.npy from {src}", flush=True)
            shutil.copy2(src, dst)
            return dst
        return None
    if allow_template_fallback and templates is not None:
        src = templates / "sv_emb.npy"
        if src.is_file():
            print(f"[native] WARNING: copying template sv_emb.npy fallback from {src}", flush=True)
            shutil.copy2(src, dst)
            return dst
    raise FileNotFoundError(
        f"missing speaker embedding {dst}; silent template fallback is disabled. "
        "Provide --ref_audio or --sv_emb during conversion, or pass --allow-template-sv-emb explicitly."
    )


def convert_model(
    model_dir: Path,
    templates: Path | None = None,
    fmt: str = "auto",
    vocoder: Path | None = None,
    only: list[str] | None = None,
    verify: bool = True,
    allow_template_sv_emb: bool = False,
    allow_unsafe_pickle: bool = False,
    allow_unverified_export: bool = False,
    strict: bool | None = None,
) -> list[Path]:
    model_dir = model_dir.resolve()
    templates = templates.resolve() if templates is not None else None
    if not model_dir.is_dir():
        raise FileNotFoundError(f"model directory not found: {model_dir}")

    resolved = detect_format(model_dir, templates, fmt)
    parts = list(V5_PARTS if resolved == "v5" else V2_PARTS)
    if only:
        unknown = [p for p in only if p not in SCRIPTS]
        if unknown:
            raise ValueError(f"unknown converter parts: {unknown}")
        parts = [p for p in parts if p in only]

    provenance_json: Path | None = None
    if resolved == "v2":
        cfg_path = model_dir / "config.json"
        if cfg_path.is_file():
            try:
                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(cfg_data, dict) and isinstance(cfg_data.get("provenance"), dict):
                    provenance_json = cfg_path
            except Exception:
                pass

    outputs: list[Path] = []
    resolved_sources: dict[str, Path] = {}
    for part in parts:
        source = resolve_source(part, model_dir, templates, vocoder)
        resolved_sources[part] = source
        output = model_dir / f"{part}.safetensors"
        if provenance_json is not None and part in PROVENANCE_PARTS:
            convert_part(part, source, output, provenance_json=provenance_json)
        elif allow_unsafe_pickle and part == "vocoder":
            convert_part(part, source, output, allow_unsafe_pickle=True)
        else:
            convert_part(part, source, output)
        outputs.append(output)

    # Every native V2 model needs sv_emb.npy; refuse silent template fallback unless opted in.
    if not only:
        ensure_sv_emb(
            model_dir,
            templates,
            allow_template_fallback=allow_template_sv_emb,
            fmt=resolved,
        )

    if only:
        if verify:
            print("[native] partial conversion (--only): skipping full model directory verification", flush=True)
    elif verify:
        from verify_model_dir import format_report, verify_model_dir as verify_directory

        effective_strict = (
            strict
            if strict is not None
            else (True if resolved == "v5" else provenance_json is not None)
        )
        report = verify_directory(
            model_dir,
            fmt=resolved,
            check_sources=True,
            check_values=True,
            strict=effective_strict,
            source_overrides=resolved_sources,
            allow_unverified_export=allow_unverified_export,
        )
        print(format_report(report), flush=True)
        if not report["valid"]:
            raise RuntimeError("model directory verification failed: " + "; ".join(report["errors"][:5]))

    print(
        f"[native] done ({resolved}): {len(outputs)} safetensors -> {model_dir}",
        flush=True,
    )
    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path, help="converted model directory")
    parser.add_argument("--templates", type=Path, default=None,
                        help="shared base model directory (default: resources/models_v2/default)")
    parser.add_argument("--format", choices=["auto", "v2", "v5"], default="auto")
    parser.add_argument("--vocoder", type=Path, default=None,
                        help="v5 vocoder checkpoint or vocoder_48k.onnx (optional if present in model-dir/templates)")
    parser.add_argument("--only", default=None,
                        help="comma-separated subset: " + ",".join(SCRIPTS))
    parser.add_argument("--skip-verify", action="store_true",
                        help="skip post-conversion model directory verification")
    strict_group = parser.add_mutually_exclusive_group()
    strict_group.add_argument(
        "--strict",
        dest="strict",
        action="store_const",
        const=True,
        default=argparse.SUPPRESS,
        help="enforce strict post-conversion verification (default for v5, and for v2 with provenance)",
    )
    strict_group.add_argument(
        "--no-strict",
        dest="strict",
        action="store_const",
        const=False,
        default=argparse.SUPPRESS,
        help="relax strict post-conversion verification (downgrade missing v5 parity or v2 provenance to warnings)",
    )
    parser.set_defaults(strict=None)
    parser.add_argument("--allow-template-sv-emb", action="store_true",
                        help="explicitly allow copying template sv_emb.npy when missing")
    parser.add_argument("--allow-unsafe-pickle", action="store_true",
                        help="CLI-only opt-in: allow weights_only=False fallback for trusted legacy checkpoints")
    args = parser.parse_args(argv)

    templates = args.templates
    if templates is None:
        default_templates = REPO_ROOT / "resources" / "models_v2" / "default"
        if default_templates.is_dir():
            templates = default_templates

    only = [p.strip() for p in args.only.split(",") if p.strip()] if args.only else None
    try:
        convert_model(
            model_dir=args.model_dir,
            templates=templates,
            fmt=args.format,
            vocoder=args.vocoder,
            only=only,
            verify=not args.skip_verify,
            allow_template_sv_emb=args.allow_template_sv_emb,
            allow_unsafe_pickle=args.allow_unsafe_pickle,
            strict=args.strict,
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI surface
        print(f"[native] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
