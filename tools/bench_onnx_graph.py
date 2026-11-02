"""
v5 子图 ONNX 基准 / 数值对比工具
================================
用于快速比较不同精度与图优化级别下的延迟，以及量化带来的数值损失。

    # 基准（默认对比目录里的所有 *.onnx 同名变体）
    python tools/bench_onnx_graph.py --graph cfm_step --models <dirA> [--models <dirB> ...]

    # 指定帧数（默认按 4 秒句子的 212 帧）
    python tools/bench_onnx_graph.py --graph cfm_step --frames 212 640

数值对比以“第一个目录”为基线，逐元素给 maxabs / rel。
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

MEL = 100
FEA = 512


def build_inputs(graph: str, frames: int, spec_frames: int, rng: np.random.Generator):
    """按各子图契约生成确定性输入。"""
    if graph == "cfm_step":
        x = rng.standard_normal((1, MEL, frames)).astype(np.float32) * 0.875
        prompt = rng.standard_normal((1, MEL, frames)).astype(np.float32) * 0.4
        prompt[:, :, frames // 2:] = 0
        t = np.array([0.5], np.float32)
        cond = rng.standard_normal((1, frames, FEA)).astype(np.float32)
        static = rng.standard_normal((1, frames, 1024)).astype(np.float32)
        return {"x": x, "prompt_x": prompt, "t": t, "condition": cond,
                "static": static, "negative_static": static,
                "mask": np.ones((1, frames), np.float32)}, "velocity"

    if graph == "vocoder_48k":
        mel = rng.standard_normal((1, MEL, frames)).astype(np.float32)
        return {"mel": mel}, "audio"

    if graph == "v5_encp":
        p_sem = rng.integers(0, 1024, size=(1, 1, 105), dtype=np.int64)
        p_ph = rng.integers(0, 700, size=(1, 18), dtype=np.int64)
        t_sem = rng.integers(0, 1024, size=(1, 1, frames), dtype=np.int64)
        t_ph = rng.integers(0, 700, size=(1, max(1, frames // 2)), dtype=np.int64)
        spec = rng.standard_normal((1, 1025, spec_frames)).astype(np.float32)
        return ({"prompt_semantic": p_sem, "prompt_phones": p_ph,
                 "target_semantic": t_sem, "target_phones": t_ph,
                 "refer_spec": spec}, "fea_todo")

    raise SystemExit(f"未知子图: {graph}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="v5 子图 ONNX 基准")
    ap.add_argument("--graph", required=True,
                    choices=["cfm_step", "vocoder_48k", "v5_encp"])
    ap.add_argument("--models", action="append", required=True,
                    help="包含 <graph>.onnx 的目录，可重复传入以做对比")
    ap.add_argument("--frames", type=int, nargs="+", default=[212])
    ap.add_argument("--spec_frames", type=int, default=420)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--opt", type=int, nargs="+", default=[1],
                    help="ORT GraphOptimizationLevel：0/1/2，可传多个")
    ap.add_argument("--threads", type=int, default=0,
                    help="intra_op 线程数，0 表示交给 ORT 默认")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)

    import onnxruntime as ort

    print(f"onnxruntime {ort.__version__}, providers={ort.get_available_providers()}")

    for opt_level in args.opt:
        print(f"\n=== GraphOptimizationLevel={opt_level} "
              f"threads={args.threads or 'default'} ===")
        for frames in args.frames:
            rng = np.random.default_rng(args.seed)
            feed, out_name = build_inputs(args.graph, frames, args.spec_frames, rng)

            baseline = None
            for models_dir in args.models:
                path = Path(models_dir) / f"{args.graph}.onnx"
                if not path.exists():
                    print(f"  [skip] {path} 不存在")
                    continue

                so = ort.SessionOptions()
                so.graph_optimization_level = {
                    0: ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
                    1: ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
                    2: ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
                }[opt_level]
                so.log_severity_level = 3
                if args.threads:
                    so.intra_op_num_threads = args.threads
                sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
                # 只保留该图真实声明的输入（带/不带 mask 的 cfm_step 都能跑）
                declared = {i.name for i in sess.get_inputs()}
                feed = {k: v for k, v in feed.items() if k in declared}

                for _ in range(args.warmup):
                    out = sess.run([out_name], feed)[0]
                times = []
                for _ in range(args.iters):
                    t0 = time.perf_counter()
                    out = sess.run([out_name], feed)[0]
                    times.append((time.perf_counter() - t0) * 1000)
                med = statistics.median(times)

                size_mb = path.stat().st_size / 1048576
                tag = f"{Path(models_dir).name:<28} {size_mb:8.1f} MB {med:8.1f} ms"
                if baseline is None:
                    baseline = out
                    print(f"  frames={frames:<4} {tag}  (baseline)")
                else:
                    d = float(np.abs(out - baseline).max())
                    ref = max(float(np.abs(baseline).max()), 1e-9)
                    print(f"  frames={frames:<4} {tag}  maxabs={d:.3e} rel={d / ref:.3e}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
