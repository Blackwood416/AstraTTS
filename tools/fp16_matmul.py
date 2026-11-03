"""把 fp16-weights 图里的 MatMul 改成 **fp16 计算**（DirectML 专用）。

背景：默认导出是“权重 fp16 + 计算 fp32”——每层 MatMul 前会把权重 Cast 成 fp32
（省显存带宽，但 GPU 仍用 fp32 算）。A770 这类卡 fp16 矩阵算力是 fp32 的 2 倍，
而 cfm 单步耗时随帧数线性增长（640 帧 117 ms / 1280 帧 249 ms），所以把 MatMul
换成 fp16 能直接换时间。

整图 `convert_float_to_float16` 走不通（`Range` 这类无 fp16 kernel 的算子会被插上
输入 Cast，与生产者的 Cast 类型不自洽，ORT 直接拒绝加载），所以这里只动 MatMul：

    A ──Cast(fp32→fp16)──┐
    w(fp16, 原初值) ──────┴─ MatMul ──Cast(fp16→fp32)── Y

其余算子（LayerNorm/Softmax/卷积/Range…）保持 fp32。用 `--graph` 指定图名，默认
`cfm_step_masked`；输出写到 `--out` 目录（其余文件复制）。

用法::

    python tools/fp16_matmul.py --models test_models/_v5_opt --out test_models/_v5_opt16 ^
        --graph cfm_step_masked

验证：脚本会用同一组随机输入跑原图与改写图，报告 velocity 的相对误差（fp16 GEMM
的累计误差通常在 1e-2 量级）；引擎侧还要再跑 ASR 内容验收。

**实测结论（2026-11-03，A770 + ORT-DML 1.24.4）：不加分。**
640 帧 cfm 单步 117.4 ms → 112.8 ms（−4%），说明这张图不是 GEMM 算力瓶颈，
而是每步上千个小 kernel 的调度/访存开销。工具留着仅供参考，**默认流程不启用**。
另注意：CPU 上跑这个验证会得到 rel=0（ORT CPU 内部 Cast 回 fp32），不能当精度依据。
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

FP16 = TensorProto.FLOAT16
FP32 = TensorProto.FLOAT


def rewrite(src: Path, dst: Path) -> int:
    model = onnx.load(str(src))
    g = model.graph
    prod = {o: n for n in g.node for o in n.output}
    init = {i.name: i for i in g.initializer}
    consumers: dict[str, list] = {}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)

    # 1) 找 “fp16 初值 → Cast(to=fp32)” 的权重节点
    weight_cast: dict[str, tuple[str, object]] = {}   # cast_out -> (fp16 init name, cast node)
    for n in g.node:
        if n.op_type != "Cast":
            continue
        to = next((a.i for a in n.attribute if a.name == "to"), None)
        if to != FP32:
            continue
        wname = n.input[0]
        if wname in init and init[wname].data_type == FP16:
            weight_cast[n.output[0]] = (wname, n)

    new_nodes = []
    removed: set[str] = set()
    replaced: dict[str, str] = {}
    count = 0

    # 先把要改写的 MatMul 标出来（按图顺序就地插节点，否则图不再是拓扑序）
    matmul_plan: dict[str, tuple[str, str, str]] = {}   # matmul node name -> (a, w16, out32)
    cast_users: dict[str, int] = {}
    for n in g.node:
        if n.op_type != "MatMul" or len(n.input) != 2:
            continue
        a, b = n.input
        if b not in weight_cast:
            continue
        w16, cast_node = weight_cast[b]
        a16 = f"/fp16cast_{n.name}_a"
        y16 = f"/fp16mm_{n.name}"
        y32 = f"/fp16mm32_{n.name}"
        matmul_plan[n.name] = (a, w16, y32)
        replaced[n.output[0]] = y32
        cast_users[cast_node.name] = cast_users.get(cast_node.name, 0) + 1
        count += 1

    if count == 0:
        raise SystemExit("没有找到可改写的 MatMul（权重不是 fp16 + Cast 形态？）")

    for n in g.node:
        if n.op_type == "Cast" and n.name in cast_users:
            # 权重 Cast 只服务被改写的 MatMul 时才能删
            out_name = n.output[0]
            users = [u for u in consumers.get(out_name, []) if u.op_type == "MatMul"]
            if len(users) == cast_users[n.name]:
                removed.add(n.name)
                continue
        plan = matmul_plan.get(n.name)
        if plan is not None:
            a, w16, y32 = plan
            a16 = f"/fp16cast_{n.name}_a"
            y16 = f"/fp16mm_{n.name}"
            if a in replaced:
                a = replaced[a]
            new_nodes.append(helper.make_node("Cast", [a], [a16], name=a16, to=FP16))
            new_nodes.append(helper.make_node("MatMul", [a16, w16], [y16], name=y16))
            new_nodes.append(helper.make_node("Cast", [y16], [y32], name=y32, to=FP32))
            continue
        nn = onnx.NodeProto()
        nn.CopyFrom(n)
        for i, name in enumerate(nn.input):
            if name in replaced:
                nn.input[i] = replaced[name]
        new_nodes.append(nn)

    # 图输出的名字同样要换（velocity 可能是 MatMul 输出本身）
    outs = []
    for o in g.output:
        if o.name in replaced:
            oo = onnx.ValueInfoProto()
            oo.CopyFrom(o)
            oo.name = replaced[o.name]
            outs.append(oo)
        else:
            outs.append(o)

    # 清理不再被使用的初值
    used = {i for n in new_nodes for i in n.input}
    inits = [i for i in g.initializer if i.name in used]

    new_graph = helper.make_graph(
        new_nodes, g.name + "_fp16mm", list(g.input), outs, initializer=inits)
    new_model = helper.make_model(new_graph, producer_name="astra-fp16-matmul",
                                 opset_imports=list(model.opset_import))
    new_model.ir_version = model.ir_version
    if model.functions:
        new_model.functions.extend(model.functions)
    onnx.checker.check_model(new_model)
    onnx.save(new_model, str(dst))
    print(f"改写 MatMul: {count} 个，{src.stat().st_size/1048576:.1f} -> "
          f"{dst.stat().st_size/1048576:.1f} MB")
    return count


def verify(src: Path, dst: Path, frames: int, seed: int = 5) -> float:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = min(8, os.cpu_count() or 8)
    a = ort.InferenceSession(str(src), so, ["CPUExecutionProvider"])
    b = ort.InferenceSession(str(dst), so, ["CPUExecutionProvider"])

    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((1, 100, frames)) * 0.2).astype(np.float32)
    static = (rng.standard_normal((1, frames, 1024)) * 0.2).astype(np.float32)
    t = np.array([0.5], np.float32)
    mask = np.ones((1, frames), np.float32)

    feed = {"x": x, "t": t, "static": static, "mask": mask}
    feed = {k: v for k, v in feed.items() if k in {i.name for i in a.get_inputs()}}
    ra = a.run(None, feed)[0]
    rb = b.run(None, feed)[0]
    denom = float(np.abs(ra).mean()) or 1.0
    rel = float(np.abs(ra - rb).max() / denom)
    print(f"  velocity 偏差: rel={rel:.3e} (frames={frames})")
    return rel


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="把 MatMul 改成 fp16 计算（DML 专用）")
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--graph", default="cfm_step_masked")
    ap.add_argument("--frames", type=int, default=640, help="验证用的帧数")
    ap.add_argument("--max-rel", type=float, default=3e-2, help="超过该相对误差则拒绝产出")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args(argv)

    src_dir, out = Path(args.models), Path(args.out)
    src = src_dir / f"{args.graph}.onnx"
    if not src.is_file():
        raise SystemExit(f"找不到 {src}")

    out.mkdir(parents=True, exist_ok=True)
    for f in src_dir.iterdir():
        if f.is_file() and f.name != src.name:
            shutil.copy2(f, out / f.name)

    dst = out / f"{args.graph}_fp16.onnx"
    rewrite(src, dst)
    if not args.no_verify:
        rel = verify(src, dst, args.frames)
        if rel > args.max_rel:
            raise SystemExit(f"精度不够（rel={rel:.3e} > {args.max_rel}），拒绝产出")
    print(f"完成: {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
