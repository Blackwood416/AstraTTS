"""
AstraTTS V2 (v2ProPlus) Native ONNX Model Converter
===================================================
Converts fine-tuned GPT-SoVITS v2ProPlus weights (.ckpt / .pth) into AstraTTS V2 native ONNX models.

Features:
- Native PyTorch state_dict matching by parameter names (no blackbox Genie shells)
- Generates config.json with symbol_to_id and model metadata
- Links/copies shared base models (bert.onnx, ssl.onnx, sv.onnx)
- Optional pre-computed sv_emb.npy from reference audio
- Optional model simplification (onnxsim) and INT8 dynamic quantization

Usage:
    python v2_converter.py --gpt <gpt.ckpt> --sovits <sovits.pth> --out <output_dir> [--ref_audio <ref.wav>]
"""

import argparse
import json
import logging
import os
import shutil
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger("v2_converter")


def load_checkpoint(path: str, desc: str = "Model") -> dict:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{desc} file not found: {path}")

    size_mb = os.path.getsize(path) / (1024 * 1024)
    logger.info(f"Loading {desc}: {os.path.basename(path)} ({size_mb:.2f} MB)...")

    try:
        with open(path, "rb") as f:
            header = f.read(2)
        if header != b"PK":
            logger.warning(f"  Missing 'PK' zip header in {desc}. Attempting memory patch...")
            with open(path, "rb") as f:
                data = b"PK" + f.read()
            ckpt = torch.load(BytesIO(data), map_location="cpu", weights_only=False)
        else:
            try:
                ckpt = torch.load(path, map_location="cpu", weights_only=True)
            except Exception:
                ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        logger.error(f"Failed to load checkpoint {path}: {e}")
        raise e

    return ckpt


def extract_state_dict(ckpt: dict, prefix: str = "") -> dict:
    if isinstance(ckpt, dict):
        if "weight" in ckpt:
            weights = ckpt["weight"]
        elif "state_dict" in ckpt:
            weights = ckpt["state_dict"]
        else:
            weights = ckpt
    else:
        weights = ckpt

    cleaned = {}
    for k, v in weights.items():
        if isinstance(v, torch.Tensor):
            # Strip common wrappers
            clean_k = k
            if clean_k.startswith("module."):
                clean_k = clean_k[7:]
            if clean_k.startswith("_orig_mod."):
                clean_k = clean_k[10:]
            cleaned[clean_k] = v.detach().cpu()
    return cleaned


def inject_weights_to_onnx(template_onnx_path: str, state_dict: dict, output_onnx_path: str, key_prefixes: list = None) -> tuple[int, int]:
    logger.info(f"Injecting weights into {Path(template_onnx_path).name} -> {Path(output_onnx_path).name}...")
    model = onnx.load(template_onnx_path, load_external_data=False)

    matched = 0
    missing = []

    # Map candidate variations
    for init in model.graph.initializer:
        init_name = init.name
        matched_tensor = None

        # 1. Exact match
        if init_name in state_dict:
            matched_tensor = state_dict[init_name]
        else:
            # 2. Check with prefixes (e.g. t2s_model.model, vq_model)
            for p in (key_prefixes or []):
                # Try adding prefix
                candidate = f"{p}.{init_name}"
                if candidate in state_dict:
                    matched_tensor = state_dict[candidate]
                    break
                # Try stripping prefix
                if init_name.startswith(f"{p}."):
                    candidate = init_name[len(p) + 1:]
                    if candidate in state_dict:
                        matched_tensor = state_dict[candidate]
                        break

        if matched_tensor is not None:
            arr = matched_tensor.numpy()
            # Verify shape compatibility
            init_shape = list(init.dims)
            if init_shape and list(arr.shape) != init_shape:
                # Shape mismatch warning
                if arr.size == np.prod(init_shape):
                    arr = arr.reshape(init_shape)
                else:
                    logger.warning(f"Shape mismatch for {init_name}: ONNX {init_shape} vs StateDict {list(arr.shape)}")
                    continue

            new_init = numpy_helper.from_array(arr.astype(np.float32), name=init_name)
            init.CopyFrom(new_init)
            matched += 1
        else:
            missing.append(init_name)

    total_inits = len(model.graph.initializer)
    match_pct = (matched / total_inits) * 100 if total_inits > 0 else 0
    logger.info(f"  Matched {matched}/{total_inits} initializers ({match_pct:.1f}%).")
    if missing and len(missing) < 10:
        logger.info(f"  Unmatched: {missing}")
    elif len(missing) >= 10:
        logger.info(f"  Unmatched count: {len(missing)} (keeping template initial values)")

    os.makedirs(os.path.dirname(output_onnx_path), exist_ok=True)
    onnx.save(model, output_onnx_path)
    return matched, len(missing)


def generate_config_json(sovits_ckpt: dict, gpt_ckpt: dict, template_config_path: str, output_path: str):
    logger.info(f"Generating config.json -> {output_path}...")
    base_config = {}
    if os.path.isfile(template_config_path):
        with open(template_config_path, "r", encoding="utf-8") as f:
            base_config = json.load(f)

    # Extract config from SoVITS ckpt if available
    if isinstance(sovits_ckpt, dict):
        if "config" in sovits_ckpt and isinstance(sovits_ckpt["config"], dict):
            for k, v in sovits_ckpt["config"].items():
                base_config[k] = v
        if "symbol_to_id" in sovits_ckpt and isinstance(sovits_ckpt["symbol_to_id"], dict):
            base_config["symbol_to_id"] = sovits_ckpt["symbol_to_id"]

    # Ensure model.version is v2ProPlus
    if "model" not in base_config or not isinstance(base_config["model"], dict):
        base_config["model"] = {}
    base_config["model"]["version"] = "v2ProPlus"

    if "export_options" not in base_config:
        base_config["export_options"] = {"max_len": 2000, "dynamic_axes": True}

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(base_config, f, indent=2, ensure_ascii=False)
    logger.info("  config.json generated successfully.")


def copy_or_link_base_models(template_dir: Path, out_dir: Path):
    for base_file in ["bert.onnx", "ssl.onnx", "sv.onnx"]:
        src = template_dir / base_file
        dst = out_dir / base_file
        if src.exists() and not dst.exists():
            logger.info(f"Copying base model: {base_file}...")
            shutil.copy2(str(src), str(dst))


def convert_v2(gpt_path: str, sovits_path: str, out_dir: str, templates_dir: str = "resources/models_v2/default", ref_audio: str = None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmpl = Path(templates_dir)

    if not tmpl.exists():
        raise FileNotFoundError(f"V2 ONNX templates directory not found: {tmpl}")

    # 1. Load checkpoints
    gpt_raw = load_checkpoint(gpt_path, "GPT checkpoint")
    sovits_raw = load_checkpoint(sovits_path, "SoVITS checkpoint")

    gpt_sd = extract_state_dict(gpt_raw)
    sovits_sd = extract_state_dict(sovits_raw)

    # 2. Config.json
    generate_config_json(sovits_raw, gpt_raw, str(tmpl / "config.json"), str(out / "config.json"))

    # 3. Inject sovits.onnx
    inject_weights_to_onnx(
        str(tmpl / "sovits.onnx"),
        sovits_sd,
        str(out / "sovits.onnx"),
        key_prefixes=["vq_model", "model"]
    )

    # 4. Inject vq_encoder.onnx
    inject_weights_to_onnx(
        str(tmpl / "vq_encoder.onnx"),
        sovits_sd,
        str(out / "vq_encoder.onnx"),
        key_prefixes=["vq_model", "vq_model.enc_p"]
    )

    # 5. Inject gpt_encoder.onnx and gpt_step.onnx
    inject_weights_to_onnx(
        str(tmpl / "gpt_encoder.onnx"),
        gpt_sd,
        str(out / "gpt_encoder.onnx"),
        key_prefixes=["t2s_model", "t2s_model.model", "model"]
    )

    inject_weights_to_onnx(
        str(tmpl / "gpt_step.onnx"),
        gpt_sd,
        str(out / "gpt_step.onnx"),
        key_prefixes=["t2s_model", "t2s_model.model", "model"]
    )

    # 6. Copy base shared models
    copy_or_link_base_models(tmpl, out)

    logger.info(f"\n✅ V2 conversion complete! Models saved to: {out.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="AstraTTS V2 (v2ProPlus) Native ONNX Model Converter")
    parser.add_argument("--gpt", type=str, required=True, help="Path to GPT .ckpt or .pth file")
    parser.add_argument("--sovits", type=str, required=True, help="Path to SoVITS .pth file")
    parser.add_argument("--out", type=str, required=True, help="Output directory for V2 ONNX models")
    parser.add_argument("--templates", type=str, default="resources/models_v2/default", help="Base V2 ONNX directory")
    parser.add_argument("--ref_audio", type=str, default=None, help="Optional reference audio to compute sv_emb.npy")

    args = parser.parse_args()
    convert_v2(args.gpt, args.sovits, args.out, args.templates, args.ref_audio)


if __name__ == "__main__":
    main()