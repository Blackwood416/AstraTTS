"""
ONNX 动态 INT8 量化工具（v5 子图）
=================================
用 onnxruntime 的 <code>quantize_dynamic</code> 把 MatMul/Gemm 权重压成 int8，
激活值在运行时按张量动态量化（无需校准数据）。

    python tools/quantize_onnx_dynamic.py --src <in dir> --dst <out dir> ^
        --graphs cfm_step v5_encp --op-types MatMul Gemm

注意：
* 动态量化对 **注意力/MatMul 为主的 Transformer** 收益最大；
* Conv 为主的声码器往往收益小、误差大，默认不量化；
* 量化后的图仍然是 float32 输入输出，引擎侧无需改动；
* 量化一定要在 **fp32 权重** 上做（fp16-weights 版本要先反量化），
  所以推荐流程是：导出 fp32 → 量化 → （可选）对未量化的权重做 fp16 收缩。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ONNX 动态 INT8 量化")
    ap.add_argument("--src", required=True, help="源目录（含 <graph>.onnx）")
    ap.add_argument("--dst", required=True, help="输出目录")
    ap.add_argument("--graphs", nargs="+", default=["cfm_step"],
                    help="要量化的子图名（不含 .onnx），默认 cfm_step")
    ap.add_argument("--op-types", nargs="+", default=["MatMul", "Gemm"],
                    help="参与量化的算子类型，默认 MatMul Gemm")
    ap.add_argument("--per-channel", action="store_true", default=True,
                    help="MatMul 按输出通道量化（默认开启）")
    ap.add_argument("--no-per-channel", dest="per_channel", action="store_false")
    args = ap.parse_args(argv)

    from onnxruntime.quantization import QuantType, quantize_dynamic

    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    for graph in args.graphs:
        src_path = src / f"{graph}.onnx"
        if not src_path.exists():
            print(f"[skip] {src_path} 不存在")
            continue
        dst_path = dst / f"{graph}.onnx"
        before = src_path.stat().st_size / 1048576
        quantize_dynamic(
            model_input=str(src_path),
            model_output=str(dst_path),
            op_types_to_quantize=args.op_types,
            per_channel=args.per_channel,
            reduce_range=False,
            weight_type=QuantType.QInt8,
        )
        after = dst_path.stat().st_size / 1048576
        print(f"[int8] {graph}: {before:.1f} MB -> {after:.1f} MB "
              f"(op_types={','.join(args.op_types)}, per_channel={args.per_channel})")

    # 其余文件（config.json / 共享子图）直接复制，便于直接当模型目录用
    for f in src.iterdir():
        if f.suffix == ".onnx" and f.stem in args.graphs:
            continue
        if f.is_file():
            shutil.copy2(f, dst / f.name)

    print(f"完成: {dst.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
