"""
已废弃：请使用 ``tools/converter/v2_converter.py``。
==================================================

本文件过去包含一套 **玩具级的 V5 转换器**：它用随机初始化的小型 ``CFMStepModel`` /
``Vocoder48kModel`` / ``SoVITSV5Model`` 伪造 ONNX 图，把权重按名字塞进这些假网络，
再把导出的模型当作 "V5 模型" 输出。这些产物（历史上位于
``resources/models_v2/test_v5/``）与真实的 GPT-SoVITS v5 毫不相干：

* ``cfm_step.onnx`` 约为 737 KB —— 真实 v5 DiT 主干是 3.36 亿参数、1300 MB 级别；
* ``vocoder_48k.onnx`` 约为 350 KB —— 真实 48 kHz ``Generator`` 约 1400 万参数；
* ``sovits.onnx`` 约为 1.26 MB —— 真实的参考/目标 ``decode_encp`` 链路约 4500 万参数。

真实的 V5 现在由 ``v5_export.py`` 从上游 ``SynthesizerTrnV3`` +
``Generator`` 实例化后导出，并强制要求状态字典完全匹配、ORT/PyTorch 数值对齐通过。
统一入口是 ``v2_converter.py``：:

    python tools/converter/v2_converter.py \
        --sovits  test_models/gsv-v5-pretrained/s2Gv5turbo.pth \
        --vocoder test_models/gsv-v5-pretrained/vocoder.pth \
        --out     resources/models_v2/v5turbo \
        --model_version v5turbo

本模块仅为避免旧脚本硬崩而保留一层转发，**不再提供任何伪造模型的入口**。
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_CONVERTER_DIR = str(Path(__file__).resolve().parent)
if _CONVERTER_DIR not in sys.path:
    sys.path.insert(0, _CONVERTER_DIR)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("v5_converter")

_DEPRECATION = (
    "tools/converter/v5_converter.py 已废弃：玩具实现已删除。"
    "请改用 tools/converter/v2_converter.py（--sovits/--vocoder/--model_version）。"
)


def convert_v5(sovits_path: str, vocoder_path: str, out_dir: str, model_version: str | None = None,
               templates_dir: str | None = None, upstream_dir: str | None = None,
               verify: bool = True, precision: str = "fp16-weights") -> dict:
    """转发到真实导出器 :func:`v5_export.export_v5`。"""
    log.warning(_DEPRECATION)
    from v5_export import export_v5

    return export_v5(
        sovits_path=sovits_path,
        vocoder_path=vocoder_path,
        out_dir=out_dir,
        model_version=model_version,
        templates_dir=templates_dir,
        upstream_dir=upstream_dir,
        verify=verify,
        precision=precision,
    )


def create_test_v5_model(out_dir: str):  # pragma: no cover - 明确拒绝
    raise RuntimeError(
        "create_test_v5_model() 已被移除：它只会生成随机初始化的小网络，"
        "不能作为 V5 模型的验收证据。请使用 v2_converter.py 导出真实权重。"
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="[已废弃] 请使用 v2_converter.py；本入口仅转发到 v5_export.export_v5"
    )
    ap.add_argument("--sovits", required=True)
    ap.add_argument("--vocoder", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_version", default=None, choices=["v5turbo", "v5dev"])
    ap.add_argument("--templates", default=None)
    ap.add_argument("--upstream", default=None)
    ap.add_argument("--no_verify", action="store_true")
    args = ap.parse_args(argv)

    convert_v5(args.sovits, args.vocoder, args.out, args.model_version,
               args.templates, args.upstream, not args.no_verify)
    return 0


if __name__ == "__main__":
    sys.exit(main())
