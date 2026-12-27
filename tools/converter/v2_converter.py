"""
AstraTTS V2 引擎 ONNX 模型转换器
================================
将微调好的 GPT-SoVITS 权重转换为 AstraTTS V2 引擎可直接加载的原生 ONNX 模型包。

支持两个模型族：

1. **v2 / v2Pro / v2ProPlus**（原生注入路径）
   直接按参数名把权重注入到 ``resources/models_v2/default`` 的模板图里。

2. **v5turbo / v5dev**（真实导出路径，实现在 ``v5_export.py``）
   v5 使用条件流匹配 (CFM) + DiT 主干 + 独立 48 kHz 声码器，结构上与 v2 完全不同，
   因此不能用模板注入，必须从上游 ``SynthesizerTrnV3`` / ``Generator`` 实例化后重新导出：

   ======================  =====================================  ===============================
   文件                     输入                                     输出
   ======================  =====================================  ===============================
   ``v5_frontend.onnx``    ``wav [1,N]`` @32kHz                   ``refer_spec [1,1025,T]``, ``refer_mel [1,100,T]``
   ``vq_encoder.onnx``     ``ssl_content [1,768,T]``                ``codes [1,1,T/2]``
   ``v5_encp.onnx``        prompt/target semantic+phones, spec   ``fea_ref``, ``fea_todo``, ``ge``
   ``cfm_step.onnx``       ``x``, ``prompt_x``, ``t``, ``condition``  ``velocity``
   ``vocoder_48k.onnx``    ``mel [1,100,T]``                        ``audio [1,1,480*T]``
   ======================  =====================================  ===============================

   导出器会强制要求状态字典与模块结构完全匹配（missing/unexpected 必须为 0），
   并用 ONNX Runtime 与 PyTorch 做逐元素数值对齐；未通过即失败。

用法::

    # v2 / v2ProPlus
    python v2_converter.py --gpt <gpt.ckpt> --sovits <sovits.pth> --out <dir>

    # v5turbo / v5dev（需要 --vocoder；版本通常必须显式声明）
    python v2_converter.py --sovits s2Gv5turbo.pth --vocoder vocoder.pth \
        --out resources/models_v2/v5turbo --model_version v5turbo
"""

import argparse
import json
import logging
import os
import shutil
import sys
from io import BytesIO
from pathlib import Path

# Embedded Windows Python ignores the script directory (python311._pth), so make
# sibling converter modules importable when invoked by the Web converter runtime.
_CONVERTER_DIR = str(Path(__file__).resolve().parent)
if _CONVERTER_DIR not in sys.path:
    sys.path.insert(0, _CONVERTER_DIR)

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


_NON_WEIGHT_ONNX_DTYPES = frozenset({
    onnx.TensorProto.INT8,
    onnx.TensorProto.UINT8,
    onnx.TensorProto.INT16,
    onnx.TensorProto.UINT16,
    onnx.TensorProto.INT32,
    onnx.TensorProto.UINT32,
    onnx.TensorProto.INT64,
    onnx.TensorProto.UINT64,
    onnx.TensorProto.BOOL,
})


def _is_allowed_unmatched_initializer(init, allowed_names: set[str]) -> bool:
    name = init.name
    if name in allowed_names:
        return True
    if name.endswith(("_quantized", "_zero_point")):
        return False
    return getattr(init, "data_type", None) in _NON_WEIGHT_ONNX_DTYPES


def inject_weights_to_onnx(
    template_onnx_path: str,
    state_dict: dict,
    output_onnx_path: str,
    key_prefixes: list = None,
    allowed_unmatched: list | set | tuple | None = None,
) -> tuple[int, int]:
    logger.info(f"Injecting weights into {Path(template_onnx_path).name} -> {Path(output_onnx_path).name}...")
    model = onnx.load(template_onnx_path, load_external_data=False)

    allowed_names = set(allowed_unmatched or ())
    matched = 0
    allowed_missing = []
    unexpected_missing = []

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
                if arr.size == np.prod(init_shape):
                    arr = arr.reshape(init_shape)
                else:
                    raise ValueError(
                        f"Shape mismatch for {init_name}: ONNX {init_shape} vs StateDict {list(arr.shape)}"
                    )

            arr_f32 = arr.astype(np.float32)
            if not np.isfinite(arr_f32).all():
                raise ValueError(f"Non-finite values in weight tensor {init_name}")

            new_init = numpy_helper.from_array(arr_f32, name=init_name)
            init.CopyFrom(new_init)
            matched += 1
        elif _is_allowed_unmatched_initializer(init, allowed_names):
            allowed_missing.append(init_name)
        else:
            unexpected_missing.append(init_name)

    if unexpected_missing:
        raise ValueError(
            f"Unexpected unmatched initializers in {Path(template_onnx_path).name} "
            f"({len(unexpected_missing)}): {unexpected_missing[:10]}"
        )

    total_inits = len(model.graph.initializer)
    match_pct = (matched / total_inits) * 100 if total_inits > 0 else 0
    logger.info(f"  Matched {matched}/{total_inits} initializers ({match_pct:.1f}%).")
    if allowed_missing:
        logger.info(f"  Allowed non-weight constants kept from template ({len(allowed_missing)}): {allowed_missing[:10]}")

    out_dir = os.path.dirname(output_onnx_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    onnx.save(model, output_onnx_path)
    return matched, len(allowed_missing)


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


def _resolve_templates(explicit: str | None) -> str | None:
    """解析共享基础模型目录。

    相对路径按“当前目录”和“仓库根目录”依次尝试（Web 调起时 CWD 是 tools/converter，
    直接用 ``resources/models_v2/default`` 会解析失败，而 v5 一旦拿不到模板会**静默**
    不拷 GPT/BERT/HuBERT，产出一个跑不起来的模型目录，所以必须显式报错。
    """
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    else:
        candidates.append(Path("resources/models_v2/default"))
        candidates.append(Path(__file__).resolve().parents[2] / "resources" / "models_v2" / "default")

    for cand in candidates:
        if cand.is_dir():
            return str(cand.resolve())
    return None


def main():
    parser = argparse.ArgumentParser(description="AstraTTS V2 引擎 ONNX 模型转换器 (v2ProPlus / v5turbo / v5dev)")
    parser.add_argument("--sovits", type=str, required=True, help="SoVITS .pth 路径（v5 传 s2Gv5turbo.pth）")
    parser.add_argument("--gpt", type=str, default=None, help="GPT .ckpt 路径（v5 可省略，会复用模板目录中的共享 GPT）")
    parser.add_argument("--vocoder", type=str, default=None, help="v5 48kHz 声码器 .pth（v5 必填）")
    parser.add_argument("--out", type=str, required=True, help="输出目录")
    parser.add_argument("--templates", type=str, default=None,
                        help="模板 / 共享基础模型目录（默认自动探测 resources/models_v2/default）")
    parser.add_argument("--ref_audio", type=str, default=None, help="可选：用于计算 sv_emb.npy 的参考音频")
    parser.add_argument("--model_version", type=str, default=None, choices=["v5turbo", "v5dev"],
                        help="显式声明 v5 变体（v5 checkpoint 一般不声明 model.version）")
    parser.add_argument("--upstream", type=str, default=None,
                        help="GPT-SoVITS 上游 checkout 路径（默认自动探测 %%TEMP%%/GPT-SoVITS-upstream）")
    parser.add_argument("--no_verify", action="store_true", help="跳过 ONNX Runtime / PyTorch 数值对齐检查")
    parser.add_argument("--precision", type=str, default=None, choices=["fp32", "fp16-weights"],
                        help="v5 导出精度（默认 fp16-weights：权重存 fp16、计算仍为 fp32，体积约减半）")
    parser.add_argument("--no_native", action="store_true",
                        help="只生成 ONNX，不自动调用 native_safetensors.py 生成 V2 引擎所需的 .safetensors")
    parser.add_argument("--skip-verify", action="store_true",
                        help="跳过 native_safetensors 生成后的模型目录校验")

    args = parser.parse_args()

    is_v5 = args.model_version is not None
    preloaded = None
    if not is_v5 and args.vocoder:
        # 已显式给出声码器，说明调用方就是按 v5 来的：直接声明为 v5，
        # 避免探测阶段因环境缺依赖（x_transformers 等）而误判成 v2。
        is_v5 = True
    if not is_v5:
        # 未显式声明时，按 checkpoint 结构探测 v5（顺带避免后面重复加载一次大文件）
        try:
            from v5_export import detect_version, load_checkpoint

            preloaded = load_checkpoint(args.sovits)
            detect_version(preloaded, None)
            is_v5 = True
            logger.info("检测到 v5 SoVITS 结构，进入真实导出路径")
        except Exception as exc:  # noqa: BLE001 - 非 v5 checkpoint 属正常分支
            logger.debug("非 v5 checkpoint: %s", exc)
            is_v5 = False

    templates = _resolve_templates(args.templates)
    if templates is None:
        parser.error(
            "找不到共享基础模型目录（--templates）。v2/v5 都需要其中的 "
            "bert/ssl/gpt_encoder/gpt_step 等子图，否则产出的模型目录无法加载。"
        )

    if is_v5:
        if not args.vocoder:
            parser.error("v5 模型转换必须提供 --vocoder（48 kHz 声码器权重）")
        from v5_export import export_v5

        if preloaded is None:
            from v5_export import load_checkpoint

            preloaded = load_checkpoint(args.sovits)

        export_v5(
            sovits_path=args.sovits,
            vocoder_path=args.vocoder,
            out_dir=args.out,
            model_version=args.model_version,
            templates_dir=templates,
            upstream_dir=args.upstream,
            verify=not args.no_verify,
            ckpt=preloaded,
            precision=args.precision or "fp16-weights",
        )
        if not args.no_native:
            from native_safetensors import convert_model as convert_native

            convert_native(
                model_dir=Path(args.out),
                templates=Path(templates),
                fmt="v5",
                vocoder=Path(args.vocoder),
                verify=not args.skip_verify,
            )
        return

    if not args.gpt:
        parser.error("v2 模型转换必须提供 --gpt（v5 请用 --vocoder 或 --model_version 声明）")
    convert_v2(args.gpt, args.sovits, args.out, templates, args.ref_audio)
    if not args.no_native:
        from native_safetensors import convert_model as convert_native

        convert_native(
            model_dir=Path(args.out),
            templates=Path(templates),
            fmt="v2",
            verify=not args.skip_verify,
        )


if __name__ == "__main__":
    main()