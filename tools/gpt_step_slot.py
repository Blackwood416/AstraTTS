"""把 gpt_step.onnx 改写成"只输出新帧"（slot 版），让引擎自持 KV cache。

原图每步都把整份 cache 重写一遍：
    Split(24) → Squeeze → ScatterElements(updates=新帧) → Unsqueeze → Concat(24)
512 帧时 K/V 各 24 MB，每步读写一遍纯属浪费。slot 版把 24 层的 updates 直接
concat 成 k_new / v_new（[24,1,512]），由引擎按 idx 写进自己的 cache。

用法:
    python tools/gpt_step_slot.py --models resources/models_v2/v5mask \
        --out resources/models_v2/v5slot --cache-len 512 --steps 30
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper


def build_slot_model(src: Path, dst: Path) -> tuple[list[str], list[str]]:
    model = onnx.load(str(src), load_external_data=False)
    graph = model.graph
    producer = {o: n for n in graph.node for o in n.output}

    updates: list[list[str]] = []
    removed: set[str] = set()
    for out_name in ("k_cache_new", "v_cache_new"):
        concat = producer[out_name]
        assert concat.op_type == "Concat", f"{out_name} 不是 Concat: {concat.op_type}"
        removed.add(concat.name)
        ups = []
        for inp in concat.input:
            un = producer[inp]
            assert un.op_type == "Unsqueeze", f"{inp} 不是 Unsqueeze: {un.op_type}"
            removed.add(un.name)
            sc = producer[un.input[0]]
            assert sc.op_type == "ScatterElements", f"{un.input[0]} 不是 ScatterElements: {sc.op_type}"
            ups.append(sc.input[2])          # updates = 新帧
        updates.append(ups)

    layers = len(updates[0])
    if len(updates[1]) != layers:
        raise SystemExit(f"K/V 层数不一致: {len(updates[0])} vs {len(updates[1])}")

    # 新输出：把每层的 updates（[1,1,512]）沿第 0 轴拼成 [layers,1,512]
    new_nodes = []
    new_outputs = []
    for tag, ups in zip(("k_new", "v_new"), updates):
        new_nodes.append(helper.make_node("Concat", list(ups), [tag], name=f"/{tag}_concat", axis=0))
        new_outputs.append(tag)

    # 写回位置不是调用方传入的 idx，而是图内算出来的 x_len + y_len + idx：
    # 直接把 ScatterElements 的 indices 张量拉出来当输出，由引擎读它决定写哪一行。
    first_scatter = next(n for n in graph.node if n.op_type == "ScatterElements")
    new_nodes.append(helper.make_node("Identity", [first_scatter.input[1]], ["write_idx"], name="/write_idx"))
    new_outputs.append("write_idx")

    kept = [n for n in graph.node if n.name not in removed]

    # 死代码消除：只保留能推到输出的节点（避免 ORT 关优化时白算）
    wanted = {"topk_values", "topk_indices", *new_outputs}
    live: set[str] = set()
    stack = list(wanted)
    while stack:
        t = stack.pop()
        n = producer.get(t)
        if n is None or n.name not in {x.name for x in kept}:
            continue
        if n.name in live:
            continue
        live.add(n.name)
        stack.extend(n.input)
    pruned = [n for n in kept if n.name in live]

    used_inputs = {i for n in pruned + new_nodes for i in n.input}
    kept_inputs = [i for i in graph.input if i.name in used_inputs]
    for need in ("samples", "k_cache", "v_cache", "x_len", "y_len", "idx"):
        if need not in {i.name for i in kept_inputs}:
            g = next(i for i in graph.input if i.name == need)
            kept_inputs.append(copy.deepcopy(g))

    # 新图的输出类型：沿用新帧的形状 [layers,1,512] float32；write_idx 用图内原形状
    new_out_vals = [
        helper.make_tensor_value_info(tag, TensorProto.FLOAT, [layers, 1, 512])
        for tag in new_outputs if tag != "write_idx"
    ] + [helper.make_tensor_value_info("write_idx", TensorProto.INT64, [1, 1, 512])]
    old_out_vals = [o for o in graph.output if o.name in ("topk_values", "topk_indices")]

    new_graph = helper.make_graph(
        pruned + new_nodes,
        graph.name + "_slot",
        kept_inputs,
        old_out_vals + new_out_vals,
        initializer=list(graph.initializer),
    )
    new_model = helper.make_model(
        new_graph,
        producer_name="astra-gpt-slot",
        opset_imports=list(model.opset_import),
    )
    new_model.ir_version = model.ir_version
    if model.functions:
        new_model.functions.extend(model.functions)
    onnx.checker.check_model(new_model)
    onnx.save(new_model, str(dst))
    return updates[0], updates[1]


def verify(src: Path, dst: Path, steps: int, seed: int = 1234) -> None:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    ref = ort.InferenceSession(str(src), so, ["CPUExecutionProvider"])
    slot = ort.InferenceSession(str(dst), so, ["CPUExecutionProvider"])

    def init():
        rng = np.random.default_rng(seed)
        k = rng.standard_normal((24, 1, 512, 512)).astype(np.float32) * 0.1
        v = rng.standard_normal((24, 1, 512, 512)).astype(np.float32) * 0.1
        return k, v, rng

    k0, v0, rng = init()
    samples = rng.integers(0, 1024, size=(1, 1)).astype(np.int64)
    x_len = np.array([12], np.int64)
    y_len = np.array([40], np.int64)

    k_ref, v_ref = k0.copy(), v0.copy()
    k_slot, v_slot = k0.copy(), v0.copy()
    worst_val = worst_idx = worst_cache = 0.0
    for step in range(steps):
        idx = np.array([step], np.int64)
        feed = {"samples": samples, "k_cache": k_ref, "v_cache": v_ref,
                "x_len": x_len, "y_len": y_len, "idx": idx}
        tv, ti, k_ref, v_ref = ref.run(None, feed)

        sfeed = {"samples": samples, "k_cache": k_slot, "v_cache": v_slot,
                 "x_len": x_len, "y_len": y_len, "idx": idx}
        sv, si, kn, vn, widx = slot.run(None, sfeed)
        # 引擎侧写回：位置 x_len + y_len + idx（图内自己算的），逐层 [1,1,512]
        w = int(np.ravel(widx)[0])
        k_slot[:, 0, w, :] = kn[:, 0, :]
        v_slot[:, 0, w, :] = vn[:, 0, :]

        worst_val = max(worst_val, float(np.abs(tv - sv).max()))
        worst_idx = max(worst_idx, float(np.abs(ti.astype(np.int64) - si.astype(np.int64)).max()))
        worst_cache = max(worst_cache,
                          float(np.abs(k_ref - k_slot).max()), float(np.abs(v_ref - v_slot).max()))
        samples = ti[:, -1:].astype(np.int64)
        y_len = y_len + 1

    print(f"  验证 {steps} 步: topk_values maxabs={worst_val:.3e}  "
          f"topk_indices maxdiff={worst_idx:.0f}  cache maxabs={worst_cache:.3e}")
    if worst_val > 1e-5 or worst_idx > 0 or worst_cache > 1e-5:
        raise SystemExit("slot 版与原图不一致，拒绝产出")


def main() -> int:
    ap = argparse.ArgumentParser(description="生成只写新帧的 gpt_step slot 版")
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache-len", type=int, default=0, help="非 0 时同时把 cache 缩容到该长度")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    models, out = Path(args.models), Path(args.out)
    src = models / "gpt_step.onnx"
    if not src.is_file():
        raise SystemExit(f"找不到 {src}")
    out.mkdir(parents=True, exist_ok=True)
    for f in models.iterdir():
        if f.is_file() and f.name != "gpt_step.onnx":
            shutil.copy2(f, out / f.name)

    dst = out / "gpt_step.onnx"
    k_ups, v_ups = build_slot_model(src, dst)
    print(f"gpt_step slot 版: 每层 1 个新帧张量（{len(k_ups)} 层 K / {len(v_ups)} 层 V），"
          f"{src.stat().st_size / 1048576:.1f} -> {dst.stat().st_size / 1048576:.1f} MB")

    cfg_path = out / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg.setdefault("export_options", {})["gpt_cache_mode"] = "slot"
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.no_verify:
        verify(src, dst, args.steps)
    print(f"完成: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
