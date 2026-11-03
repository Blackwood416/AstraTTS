"""把 cfm_step_masked 图里每层被拆散的 attention（scale / QK^T / mask / Softmax / IsNaN /
P@V）替换成一个 `com.microsoft.MultiHeadAttention` 节点。

为什么：DML 上这张图是“关键路径延迟 + 激活值往返”主导（见 docs/PERFORMANCE_V2.md §6.9）：
每个 block 5.2 ms，其中 attention 这条链有 10~15 个串联算子、每个 20~117 µs。
DML 原生支持 MultiHeadAttention，一个 kernel 就能吃掉整条链（含 key-padding mask）。

用法::

    python tools/onnx_fuse_mha.py --src test_models/_v5_opt/cfm_step_masked.onnx \
        --dst test_models/_v5_mha/cfm_step_masked_mha.onnx

默认在 CPU 上对比原图与新图的 velocity（全 1 mask + 带 padding 的 mask 两种），
偏差超过 1e-4 就拒绝产出。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper


def _perm(node):
    for a in node.attribute:
        if a.name == "perm":
            return list(a.ints)
    return None


def _is_k_transpose(node) -> bool:
    """k^T：交换最后两维（[1,H,T,D] -> [1,H,D,T]）。"""
    p = _perm(node)
    return p is not None and len(p) == 4 and p == [0, 1, 3, 2]


def _unwrap_scale(node, prod, perm_wanted):
    """从 `Mul(Transpose(perm)(x), s)` 里抽出 (x, s, transpose_node)；没有 Mul 时 s=None。"""
    scale = None
    cur = node
    if cur is not None and cur.op_type == "Mul":
        tr = None
        other = None
        for i in cur.input:
            p = prod.get(i)
            if p is not None and p.op_type == "Transpose":
                tr = p
            else:
                other = i
        if tr is None:
            return None
        cur = tr
        scale = other
    if cur is None or cur.op_type != "Transpose":
        return None
    if _perm(cur) != perm_wanted:
        return None
    return cur.input[0], scale, cur


def prune_unreachable(model) -> None:
    """只保留能推到图输出的节点（去掉融合后残留的死链与无用初值）。"""
    g = model.graph
    prod = {o: n for n in g.node for o in n.output}
    live: set[str] = set()
    stack = [o.name for o in g.output]
    while stack:
        t = stack.pop()
        n = prod.get(t)
        if n is None or n.name in live:
            continue
        live.add(n.name)
        stack.extend(n.input)
    kept = [n for n in g.node if n.name in live]
    used = {i for n in kept for i in n.input}
    inits = [i for i in g.initializer if i.name in used]
    g.ClearField("node")
    g.node.extend(kept)
    g.ClearField("initializer")
    g.initializer.extend(inits)


def fuse_attention(model, num_heads: int, head_dim: int, hidden: int, mask_invert: bool = False,
                   log=print) -> int:
    g = model.graph
    prod = {o: n for n in g.node for o in n.output}
    cons: dict[str, list] = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)

    softmaxes = [n for n in g.node if n.op_type == "Softmax"]
    if not softmaxes:
        raise SystemExit("图里没有 Softmax，无法定位 attention")

    groups: dict[str, list] = {}       # 锚点节点名 -> 在该位置插入的新节点
    drop: set[str] = set()
    rewired: dict[str, str] = {}
    fused = 0
    uniq_seq = [0]

    def uniq(base: str) -> str:
        uniq_seq[0] += 1
        return f"/mha_{uniq_seq[0]}_{base}"

    for sm in softmaxes:
        prev = prod.get(sm.input[0])
        qk = prev
        if prev is not None and prev.op_type == "Add":
            qk = None
            for cand in prev.input:
                p = prod.get(cand)
                if p is not None and p.op_type == "MatMul":
                    qk = p
                    break
            if qk is None:
                log(f"  [skip] {sm.name}: mask Add 两侧没有 MatMul")
                continue
            drop.add(prev.name)
        if qk is None or qk.op_type != "MatMul":
            log(f"  [skip] {sm.name}: 输入不是 MatMul")
            continue

        a, b = qk.input
        pa, pb = prod.get(a), prod.get(b)
        # 期望：A = Mul(Transpose([0,2,1,3])(q[T,H,D]), s1)；B = Mul(Transpose([0,2,3,1])(k[T,H,D]), s2)
        qa = _unwrap_scale(pa, prod, [0, 2, 1, 3])
        kb = _unwrap_scale(pb, prod, [0, 2, 3, 1])
        if qa is None or kb is None:
            log(f"  [skip] {sm.name}: QK^T 两侧不是 Mul(Transpose(...)) 形式")
            continue
        q_src, s1, tr_q = qa
        k_src, s2, tr_k = kb

        # Softmax -> [Where/IsNaN/Cast/Identity]* -> MatMul(P, V)
        cur = sm.output[0]
        pv = None
        v_src = None
        for _ in range(5):
            users = cons.get(cur, [])
            mms = [u for u in users if u.op_type == "MatMul"]
            if mms:
                pv = mms[0]
                vt = prod.get(pv.input[1])
                if vt is None or vt.op_type != "Transpose" or _perm(vt) != [0, 2, 1, 3]:
                    log(f"  [skip] {sm.name}: P@V 的 V 不是 Transpose([0,2,1,3])")
                    pv = None
                    break
                v_src = vt.input[0]
                for u in users:
                    if u.op_type in ("Where", "IsNaN", "Cast", "Identity"):
                        drop.add(u.name)
                break
            nxt = [u for u in users if u.op_type in ("Where", "IsNaN", "Cast", "Identity")]
            if not nxt:
                break
            cur = nxt[0].output[0]
            drop.add(nxt[0].name)
        if pv is None:
            log(f"  [skip] {sm.name}: 找不到 P@V 的 MatMul")
            continue

        attn_out = pv.output[0]

        def to_flat(src: str, tag: str, scale: str | None):
            """[1,T,H,D] -> [1,T,H*D]（scale 非空时先乘上去，与原本的缩放等价）。"""
            base = src
            if scale is not None:
                sc = uniq(f"sc_{tag}")
                ns = helper.make_node("Mul", [src, scale], [sc], name=sc + "_n")
            else:
                ns = None
                sc = src
            rs = uniq(f"rs_{tag}")
            nodes = ([ns] if ns is not None else []) + [
                helper.make_node("Reshape", [sc, "mha_shape_flat"], [rs], name=rs + "_n")]
            return nodes, rs

        ns_q, q3 = to_flat(q_src, "q", s1)
        ns_k, k3 = to_flat(k_src, "k", s2)
        ns_v, v3 = to_flat(v_src, "v", None)

        mha_out = uniq("mha_out")
        mha = helper.make_node(
            "MultiHeadAttention",
            [q3, k3, v3, "mha_bias_zero", "mha_key_pad_mask"],
            [mha_out],
            name=uniq("mha"),
            domain="com.microsoft",
            num_heads=num_heads,
            scale=1.0,
        )
        rs4, tr4 = uniq("rs4"), uniq("attn4")
        back = [
            helper.make_node("Reshape", [mha_out, "mha_shape_4d"], [rs4], name=rs4 + "_n"),
            helper.make_node("Transpose", [rs4], [tr4], name=tr4 + "_n", perm=[0, 2, 1, 3]),
        ]

        drop.add(sm.name)
        drop.add(qk.name)
        drop.add(pv.name)
        groups[qk.name] = ns_q + ns_k + ns_v + [mha] + back
        rewired[attn_out] = tr4
        fused += 1

    if fused == 0:
        raise SystemExit("没有融合任何 attention，检查图结构")

    out_nodes = []
    if not any(i.name == "mask" for i in g.input):
        raise SystemExit("图里没有 mask 输入，这是 maskless 图，不需要融合")
    out_nodes.append(helper.make_node("Cast", ["mask"], ["mha_mask_i32"], name="/mha_mask_cast", to=TensorProto.INT32))
    if mask_invert:
        out_nodes.append(helper.make_node("Sub", ["mha_one_i32", "mha_mask_i32"], ["mha_key_pad_mask"],
                                          name="/mha_pad_mask"))
    else:
        out_nodes.append(helper.make_node("Identity", ["mha_mask_i32"], ["mha_key_pad_mask"],
                                          name="/mha_pad_mask"))
    for n in g.node:
        if n.name in groups:
            out_nodes.extend(groups[n.name])
        if n.name in drop:
            continue
        nn = onnx.NodeProto()
        nn.CopyFrom(n)
        for i, name in enumerate(nn.input):
            if name in rewired:
                nn.input[i] = rewired[name]
        out_nodes.append(nn)

    g.ClearField("node")
    g.node.extend(out_nodes)

    t = helper.make_tensor
    if not any(o.domain == "com.microsoft" for o in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    g.initializer.append(t("mha_bias_zero", TensorProto.FLOAT, [3 * hidden],
                           np.zeros(3 * hidden, np.float32)))
    g.initializer.append(t("mha_shape_flat", TensorProto.INT64, [3],
                           np.array([1, 0, hidden], np.int64)))
    g.initializer.append(t("mha_shape_4d", TensorProto.INT64, [4],
                           np.array([1, 0, num_heads, head_dim], np.int64)))
    g.initializer.append(t("mha_one_i32", TensorProto.INT32, [1], np.array([1], np.int32)))

    prune_unreachable(model)
    log(f"  融合 {fused} 层 attention")
    return fused


def verify(src: Path, dst: Path, frames: int, hidden: int) -> None:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 8
    a = ort.InferenceSession(str(src), so, ["CPUExecutionProvider"])
    b = ort.InferenceSession(str(dst), so, ["CPUExecutionProvider"])

    rng = np.random.default_rng(17)
    x = (rng.standard_normal((1, 100, frames)) * 0.3).astype(np.float32)
    static = (rng.standard_normal((1, frames, 1024)) * 0.3).astype(np.float32)
    t = np.array([0.5], np.float32)
    ok = True
    for keep in (frames, frames - 37):
        mask = np.zeros((1, frames), np.float32)
        mask[0, :keep] = 1.0
        feed = {"x": x, "t": t, "static": static, "mask": mask}
        feed = {k: v for k, v in feed.items() if k in {i.name for i in a.get_inputs()}}
        ra = a.run(None, feed)[0][0][:, :keep]
        rb = b.run(None, feed)[0][0][:, :keep]
        rel = float(np.abs(ra - rb).max() / (np.abs(ra).mean() or 1.0))
        print(f"  mask keep={keep}/{frames}: velocity rel={rel:.3e}")
        ok = ok and rel < 1e-4
    if not ok:
        raise SystemExit("融合后数值偏差过大，拒绝产出")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="attention -> com.microsoft.MultiHeadAttention")
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--num-heads", type=int, default=16)  # cfm DiT: dim=1024, 16 heads
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--verify-frames", type=int, default=192)
    ap.add_argument("--mask-invert", action="store_true",
                    help="把 mask 取反后再给 key_padding_mask（实测本模型不需要：1 = 保留）")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args(argv)

    src, dst = Path(args.src), Path(args.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    model = onnx.load(str(src))
    before = len(model.graph.node)
    fuse_attention(model, args.num_heads, args.head_dim, args.hidden, mask_invert=args.mask_invert)
    onnx.checker.check_model(model)
    onnx.save(model, str(dst))
    print(f"完成: {dst}  节点 {before} -> {len(model.graph.node)}  "
          f"({src.stat().st_size/1048576:.1f} -> {dst.stat().st_size/1048576:.1f} MB)")
    if not args.no_verify:
        verify(src, dst, args.verify_frames, args.hidden)
    return 0


if __name__ == "__main__":
    sys.exit(main())
