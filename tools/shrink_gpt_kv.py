"""
缩容 GPT KV Cache（gpt_step.onnx）
=================================
上游导出的 gpt_step 把 KV Cache 写死成 [24,1,2000,512]（每份 ~98 MB），
而每步都会把整份 cache 读入、整份写出（k_cache_new），因此自回归循环是
**纯内存带宽瓶颈**：实测每步 ~43 ms，其中绝大部分是搬运这 392 MB。

本工具把该静态维度 N 改写成可配置的 cache_len（同时改 graph 的输入/输出声明），
并把 config.json 的 export_options.max_len 一起改掉，引擎据此裁剪 encoder 输出。

    # 先验证数值等价，再写入新目录
    python tools/shrink_gpt_kv.py --models resources/models_v2/v5turbo \
        --out test_models/_v5_kv512 --cache-len 512 --verify
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

CACHE_AXIS = 2  # k_cache: [layers, batch, seq, dim]


def find_static_len(model) -> int:
    for inp in model.graph.input:
        if inp.name == "k_cache":
            return inp.type.tensor_type.shape.dim[CACHE_AXIS].dim_value
    raise SystemExit("没找到 k_cache 输入")


def rewrite(model, new_len: int) -> int:
    """把 input/output 声明里 k_cache/v_cache 的第 2 维改成 new_len。"""
    changed = 0
    for t in list(model.graph.input) + list(model.graph.output):
        if t.name not in ("k_cache", "v_cache", "k_cache_new", "v_cache_new"):
            continue
        dim = t.type.tensor_type.shape.dim[CACHE_AXIS]
        if dim.dim_value != new_len:
            dim.ClearField("dim_value")
            dim.ClearField("dim_param")
            dim.dim_value = new_len
            changed += 1
    return changed


def verify(src_path: Path, dst_path: Path, steps: int, prompt_len: int, seed: int) -> bool:
    """让两张图各自跑 steps 步并把输出回灌，逐步比较（只用前 prompt_len+steps 个槽位）。"""
    import numpy as np
    import onnxruntime as ort

    def shape_of(path):
        m = ort.InferenceSession(str(path), ort.SessionOptions(), providers=["CPUExecutionProvider"])
        for i in m.get_inputs():
            if i.name == "k_cache":
                return i.shape
        raise SystemExit("no k_cache")

    shape_src, shape_dst = shape_of(src_path), shape_of(dst_path)
    n_src, n_dst = shape_src[CACHE_AXIS], shape_dst[CACHE_AXIS]
    print(f"  验证：src_cap={n_src}, dst_cap={n_dst}, steps={steps}, prompt_len={prompt_len}")
    assert n_dst >= prompt_len + steps, "cache_len 太小"

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    s_src = ort.InferenceSession(str(src_path), so, providers=["CPUExecutionProvider"])
    s_dst = ort.InferenceSession(str(dst_path), so, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(seed)
    base_k = rng.standard_normal((24, 1, 64, 512)).astype(np.float32)

    def init_cache(cap):
        arr = np.zeros((24, 1, cap, 512), np.float32)
        arr[:, :, :64] = base_k
        return arr

    k_src, v_src = init_cache(n_src), init_cache(n_src)
    k_dst, v_dst = init_cache(n_dst), init_cache(n_dst)

    x_len = np.array([64], np.int64)
    y_len = np.array([prompt_len], np.int64)
    worst = 0.0
    for step in range(steps):
        feed_common = {"x_len": x_len, "y_len": y_len,
                       "idx": np.array([step], np.int64)}
        o_src = s_src.run(None, {"samples": np.array([[step % 1024]], np.int64),
                                 "k_cache": k_src, "v_cache": v_src, **feed_common})
        o_dst = s_dst.run(None, {"samples": np.array([[step % 1024]], np.int64),
                                 "k_cache": k_dst, "v_cache": v_dst, **feed_common})
        names_src = [x.name for x in s_src.get_outputs()]
        names_dst = [x.name for x in s_dst.get_outputs()]
        for nm in ("topk_values", "topk_indices"):
            a = o_src[names_src.index(nm)]
            b = o_dst[names_dst.index(nm)]
            worst = max(worst, float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()))
        # 回灌（注意 dst 是更小的 cache）
        k_src, v_src = o_src[names_src.index("k_cache_new")], o_src[names_src.index("v_cache_new")]
        k_dst, v_dst = o_dst[names_dst.index("k_cache_new")], o_dst[names_dst.index("v_cache_new")]
        # 已写入区域也要比较
        used = 64 + step + 1
        worst = max(worst, float(np.abs(k_src[:, :, :used] - k_dst[:, :, :used]).max()))

    print(f"  验证：topk / cache 已写入区域 maxabs = {worst:.3e}")
    return worst < 1e-5


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="缩容 gpt_step 的 KV Cache")
    ap.add_argument("--models", required=True, help="源模型目录（含 gpt_step.onnx）")
    ap.add_argument("--out", required=True, help="输出模型目录")
    ap.add_argument("--cache-len", type=int, default=512)
    ap.add_argument("--steps", type=int, default=200, help="验证时回灌的步数")
    ap.add_argument("--prompt-len", type=int, default=105)
    ap.add_argument("--verify", action="store_true", default=True)
    ap.add_argument("--no-verify", dest="verify", action="store_false")
    args = ap.parse_args(argv)

    import onnx

    src, out = Path(args.models), Path(args.out)
    src_step = src / "gpt_step.onnx"
    if not src_step.exists():
        raise SystemExit(f"找不到 {src_step}")

    model = onnx.load(str(src_step))
    old = find_static_len(model)
    if old == args.cache_len:
        print(f"cache_len 已经是 {old}，无需修改")
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_step, out / "gpt_step.onnx")
    else:
        n = rewrite(model, args.cache_len)
        out.mkdir(parents=True, exist_ok=True)
        dst_step = out / "gpt_step.onnx"
        onnx.save(model, str(dst_step))
        print(f"gpt_step.onnx: cache {old} -> {args.cache_len} "
              f"({n} 处声明, {src_step.stat().st_size/1048576:.1f} -> "
              f"{dst_step.stat().st_size/1048576:.1f} MB)")

        if args.verify and not verify(src_step, dst_step, args.steps, args.prompt_len, 11):
            print("❌ 数值验证未通过，放弃")
            return 1

    # 复制其余文件 + 改 max_len
    for f in src.iterdir():
        if f.name == "gpt_step.onnx":
            continue
        if f.is_file():
            shutil.copy2(f, out / f.name)

    cfg_path = out / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        eo = cfg.setdefault("export_options", {})
        prev = eo.get("max_len")
        eo["max_len"] = args.cache_len
        eo["kv_cache_len"] = args.cache_len
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"config.json: export_options.max_len {prev} -> {args.cache_len}")

    print(f"完成: {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
