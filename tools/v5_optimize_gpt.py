"""把导出的 v5 模型目录里 gpt_step 优化成“自回归最快”的形态（一条命令串三个后处理）。

三步都是纯图改写，不动权重数值以外的任何东西：

1. **KV cache 缩容**（`shrink_gpt_kv.py`）：导出时按 max_len（常见 2000）固定了 cache，
   缩到实际需要的 512 帧后每步的 cache 读写量降到 1/4；
2. **动态 INT8 量化**（`quantize_onnx_dynamic.py`）：145 个 MatMul 的权重 fp32 → int8，
   306 MB → 84 MB，单步的内存带宽压力砍掉大半（本机 23.7 → 19.4 ms/step）；
3. **slot 版图**（`gpt_step_slot.py`）：图只回每层 1 个新帧，整份 cache 交给引擎自己打补丁。
   原图每步要把 K/V 各 24 MB 写一遍（占单步 ~70%），改完后引擎用 IoBinding 零拷贝喂 cache
   （本机 19.4 → 13.5 ms/step，含 session.intra_op.allow_spinning=1）。

用法::

    python tools/v5_optimize_gpt.py --models test_models/_v5_final --out test_models/_v5_opt \
        --cache-len 512

不动原目录，`--out` 里的其余文件（cfm/vocoder/encp…）原样复制。
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS = Path(__file__).resolve().parent


def run(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}")
    r = subprocess.run(cmd, cwd=str(TOOLS.parent))
    if r.returncode != 0:
        raise SystemExit(f"步骤失败（exit {r.returncode}）: {' '.join(cmd)}")


def out_dir(path: Path) -> str:
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="v5 gpt_step 后处理（缩容 + int8 + slot）")
    ap.add_argument("--models", required=True, help="导出的模型目录（含 gpt_step.onnx）")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--cache-len", type=int, default=512, help="KV cache 缩容目标（默认 512）")
    ap.add_argument("--topk-steps", type=int, default=30, help="改写验证时回放的步数")
    ap.add_argument("--skip-quantize", action="store_true", help="不做 int8（保精度调研用）")
    ap.add_argument("--skip-slot", action="store_true", help="不做 slot 改写（对照用）")
    ap.add_argument("--no-shrink", action="store_true", help="不缩容 cache")
    args = ap.parse_args(argv)

    src = Path(args.models)
    if not (src / "gpt_step.onnx").is_file():
        raise SystemExit(f"找不到 {src / 'gpt_step.onnx'}")
    out = Path(args.out)
    py = sys.executable

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cur = src

        if not args.no_shrink and args.cache_len > 0:
            step1 = tmp / "1-shrink"
            run([py, "tools/shrink_gpt_kv.py", "--models", str(cur), "--out", out_dir(step1),
                 "--cache-len", str(args.cache_len), "--steps", str(args.topk_steps)])
            cur = step1

        if not args.skip_quantize:
            step2 = tmp / "2-int8"
            run([py, "tools/quantize_onnx_dynamic.py", "--src", str(cur), "--dst", out_dir(step2),
                 "--graphs", "gpt_step", "--op-types", "MatMul"])
            cur = step2

        if not args.skip_slot:
            step3 = tmp / "3-slot"
            run([py, "tools/gpt_step_slot.py", "--models", str(cur), "--out", out_dir(step3),
                 "--cache-len", str(args.cache_len), "--steps", str(args.topk_steps)])
            cur = step3

        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(cur, out)

    gpt = out / "gpt_step.onnx"
    print(f"\n完成: {out}")
    print(f"  gpt_step.onnx: {gpt.stat().st_size / 1048576:.1f} MB"
          f"（原始 {(src / 'gpt_step.onnx').stat().st_size / 1048576:.1f} MB）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
