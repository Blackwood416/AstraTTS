"""ONNX 图的公共子表达式消除（CSE）：把“算子 + 属性 + 输入完全相同”的节点合并成一个。

为什么需要它：v5 的 `cfm_step_masked.onnx` 有 **8360 个节点**，其中
Shape 511 / Gather 466 / Unsqueeze 869 / Cast 590 / Mul 713 —— 绝大多数是
**22 个 DiT block 各自重算一遍的形状算式、RoPE 的 sin/cos、attention mask 的广播**。
它们输入完全相同，本就是同一份值；torch 导出时按层各生成一份，ONNX Runtime 的
图优化并不会把它们合并（实测 DML 上仍有 45 个 Sin / 45 个 Cos）。

DML 上这类小 kernel 是纯开销（fp16 MatMul 只快 4%，说明瓶颈在 kernel 数量与调度），
所以把重复子图合并掉收益是实打实的。

用法::

    python tools/onnx_cse.py --src <in.onnx> --dst <out.onnx> [--report]

只做去重，不做任何数值改写，所以结果应当与输入**逐比特等价**
（脚本默认会用随机输入在 CPU 上跑一遍对比）。
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import onnx


# 有副作用的算子不合并（本模型里没有，防御性列出）
NON_DETERMINISTIC = {"RandomNormal", "RandomNormalLike", "RandomUniform", "RandomUniformLike",
                     "Multinomial", "Dropout"}


def _attrs_key(node) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    for a in sorted(node.attribute, key=lambda a: a.name):
        h.update(a.name.encode())
        h.update(a.SerializeToString())
    return h.digest()


def cse(model, report: bool = False):
    g = model.graph
    producer = {o: n for n in g.node for o in n.output}
    remap: dict[str, str] = {}
    keep = []
    merged = 0
    by_type: dict[str, int] = {}

    def canon(name: str) -> str:
        # 顺着 remap 链找到最终名字
        seen = set()
        while name in remap and name not in seen:
            seen.add(name)
            name = remap[name]
        return name

    seen: dict[tuple, list[str]] = {}
    for n in g.node:
        if n.op_type in NON_DETERMINISTIC:
            keep.append(n)
            continue
        inputs = tuple(canon(i) for i in n.input)
        key = (n.domain, n.op_type, _attrs_key(n), inputs)
        hit = seen.get(key)
        if hit is not None and len(hit[1]) == len(n.output):
            for dup, canonical in zip(n.output, hit[1]):
                remap[dup] = canonical
            merged += 1
            by_type[n.op_type] = by_type.get(n.op_type, 0) + 1
            continue

        nn = onnx.NodeProto()
        nn.CopyFrom(n)
        for i, name in enumerate(nn.input):
            nn.input[i] = canon(name)
        keep.append(nn)
        seen[key] = (n.op_type, list(nn.output))

    # 图输出改名
    outs = []
    for o in g.output:
        oo = onnx.ValueInfoProto()
        oo.CopyFrom(o)
        oo.name = canon(o.name)
        outs.append(oo)

    # 清理不再被引用的初值
    used = {i for n in keep for i in n.input}
    inits = [i for i in g.initializer if i.name in used]

    new_graph = onnx.helper.make_graph(keep, g.name + "_cse", list(g.input), outs, initializer=inits)
    new_model = onnx.helper.make_model(new_graph, producer_name="astra-cse",
                                       opset_imports=list(model.opset_import))
    new_model.ir_version = model.ir_version
    if model.functions:
        new_model.functions.extend(model.functions)

    if report:
        print(f"  合并 {merged} 个重复节点，{len(g.node)} -> {len(keep)}")
        for k, v in sorted(by_type.items(), key=lambda kv: -kv[1])[:12]:
            print(f"    {k:20s} -{v}")
    return new_model, merged


def verify(src: Path, dst: Path) -> None:
    """同样的输入下两图输出应完全一致（CPU 上验）。"""
    import numpy as np
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    a = ort.InferenceSession(str(src), so, ["CPUExecutionProvider"])
    b = ort.InferenceSession(str(dst), so, ["CPUExecutionProvider"])
    rng = np.random.default_rng(3)
    feed = {}
    for i in a.get_inputs():
        dims = [d if isinstance(d, int) and d > 0 else 2 for d in i.shape]
        if i.name == "mask":
            feed[i.name] = np.ones(dims, np.float32)
        elif i.name == "t":
            feed[i.name] = np.array([0.5], np.float32)
        else:
            feed[i.name] = (rng.standard_normal(dims) * 0.2).astype(np.float32)
    ra = a.run(None, feed)[0]
    rb = b.run(None, feed)[0]
    diff = float(np.abs(ra - rb).max())
    print(f"  数值对比 maxabs={diff:.3e}")
    if diff > 1e-5:
        raise SystemExit("CSE 后数值不一致，拒绝产出")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ONNX 公共子表达式消除")
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)

    src, dst = Path(args.src), Path(args.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    model = onnx.load(str(src))
    new_model, merged = cse(model, report=True if args.report else False)
    onnx.checker.check_model(new_model)
    onnx.save(new_model, str(dst))
    print(f"完成: {dst}  ({src.stat().st_size/1048576:.1f} -> "
          f"{dst.stat().st_size/1048576:.1f} MB, 合并 {merged} 节点)")
    if not args.no_verify:
        verify(src, dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
