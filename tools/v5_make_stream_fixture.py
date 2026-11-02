"""
生成 V5 流式合成数值对齐 fixture
================================
用 ``tools/v5_stream_ref.py``（与上游 ``stream_v5_windows`` 逐样本等价的实现）
跑一条确定性的流式轨迹，把 C# 侧需要的所有输入与被注入的 CFM 噪声落盘，
供 ``AstraTTS.Tests/V5StreamingParityTests.cs`` 复现。

落盘内容（每项 ``.f32`` / ``.i64`` 裸二进制 + ``manifest.json`` 描述形状）::

    prompt_semantic.i64   参考语义 token            [1, Tp]
    prompt_phones.i64     参考音素                  [Tp2]
    refer_spec.f32        参考线性谱                [1, 1025, Tr]
    refer_mel.f32         参考 mel                   [1, 100, Tm]
    target_phones.i64     目标音素                  [Tt]
    tokens.i64            语义 token 流             [N]
    push_lengths.i64      每次 Push 的累计 token 数  [P]
    noise_{i}.f32         第 i 次 CFM 调用的标准正态噪声（未乘温度）[100, mu_frames]
    expected_audio.f32    期望输出音频              [Samples]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v5_ort_util import cfm_feed  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "converter"))

MEL = 100
UP = 480


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="生成 V5 流式 fixture")
    ap.add_argument("--models", default="resources/models_v2/v5turbo")
    ap.add_argument("--out", default="test_models/v5_stream_fixture")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--cfg", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--stride", type=int, default=8)
    args = ap.parse_args(argv)

    import onnxruntime as ort

    import v5_stream_ref

    models = Path(args.models)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    so = ort.SessionOptions()
    so.log_severity_level = 3
    encp_sess = ort.InferenceSession(str(models / "v5_encp.onnx"), so, providers=["CPUExecutionProvider"])
    cfm_sess = ort.InferenceSession(str(models / "cfm_step.onnx"), so, providers=["CPUExecutionProvider"])
    voc_sess = ort.InferenceSession(str(models / "vocoder_48k.onnx"), so, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(args.seed)

    # ---- 参考状态（确定性）----
    prompt_semantic = rng.integers(0, 1024, size=40, dtype=np.int64)
    prompt_phones = rng.integers(0, 700, size=18, dtype=np.int64)
    refer_spec = (rng.standard_normal((1, 1025, 160)) * 0.5 + 1).astype(np.float32)
    refer_mel = (rng.standard_normal((1, MEL, 160)) * 0.4).astype(np.float32)
    target_phones = rng.integers(0, 700, size=22, dtype=np.int64)
    tokens = rng.integers(0, 1024, size=args.tokens, dtype=np.int64)

    # ---- 参考特征 ----
    fea_ref, _ge = encp_sess.run(None, {
        "prompt_semantic": prompt_semantic.reshape(1, 1, -1),
        "prompt_phones": prompt_phones.reshape(1, -1),
        "target_semantic": prompt_semantic.reshape(1, 1, -1),
        "target_phones": prompt_phones.reshape(1, -1),
        "refer_spec": refer_spec,
    })[:2]

    noises = []
    windows = []

    def noise_source(frames):
        n = rng.standard_normal((MEL, frames)).astype(np.float32)
        noises.append(n)
        return n

    def encp(t):
        return encp_sess.run(None, {
            "prompt_semantic": prompt_semantic.reshape(1, 1, -1),
            "prompt_phones": prompt_phones.reshape(1, -1),
            "target_semantic": np.asarray(t, np.int64).reshape(1, 1, -1),
            "target_phones": target_phones.reshape(1, -1),
            "refer_spec": refer_spec,
        })[1]

    def cfm(mu, prompt, noise):
        P, T = prompt.shape[-1], mu.shape[1]
        x = (noise * 0.875).astype(np.float32)
        x[:, :P] = 0.0
        px = np.zeros((MEL, T), np.float32)
        px[:, :P] = prompt[0]
        zpx = np.zeros_like(px)
        step = 1.0 / args.steps
        for i in range(args.steps):
            t = np.array([i * step], np.float32)
            v = cfm_sess.run(None, cfm_feed(cfm_sess, x[None], px[None], t, mu))[0][0]
            if args.cfg > 1e-5:
                vn = cfm_sess.run(None, cfm_feed(cfm_sess, x[None], zpx[None], t, mu))[0][0]
                v = v + (v - vn) * args.cfg
            x = x + step * v
            x[:, :P] = 0.0
        out = x[None][..., P:]
        windows.append({"mu": mu[0].copy(), "prompt": prompt[0].copy(),
                        "mel": out[0].copy(), "frames": T, "prompt_frames": P})
        return out

    def voc(mel):
        # run_stream 传进来的是归一化 mel，声码器需要反归一化后的 log-mel
        denorm = (mel.astype(np.float32) + 1.0) * 0.5 * 14.0 - 12.0
        return voc_sess.run(None, {"mel": denorm})[0][0, 0]

    push_lengths = list(range(args.stride, args.tokens, args.stride)) + [args.tokens]
    params = dict(core=200, future=12, holdback=50, overlap=4, left_context=24)

    blocks, _schedule = v5_stream_ref.run_stream(
        encp=encp, noise_source=noise_source, cfm=cfm, voc=voc,
        reference_frames=500, ref_features=fea_ref, ref_mel=refer_mel,
        target_frames=tokens, push_lengths=push_lengths,
        steps=args.steps, cfg=args.cfg, **params)
    audio = np.concatenate(blocks).astype(np.float32)

    def w(name, arr, dtype):
        Path(out / name).write_bytes(np.ascontiguousarray(arr, dtype).tobytes())

    w("prompt_semantic.i64", prompt_semantic, np.int64)
    w("prompt_phones.i64", prompt_phones, np.int64)
    w("refer_spec.f32", refer_spec, np.float32)
    w("refer_mel.f32", refer_mel, np.float32)
    w("target_phones.i64", target_phones, np.int64)
    w("tokens.i64", tokens, np.int64)
    w("push_lengths.i64", np.asarray(push_lengths, np.int64), np.int64)
    w("expected_audio.f32", audio, np.float32)
    # 诊断用：参考特征与目标特征，便于定位 C# 侧第一处偏差
    w("fea_ref.f32", fea_ref, np.float32)
    w("fea_todo.f32", encp(tokens), np.float32)
    for i, n in enumerate(noises):
        w(f"noise_{i}.f32", n, np.float32)
    for i, win in enumerate(windows):
        w(f"mu_{i}.f32", win["mu"], np.float32)
        w(f"prompt_{i}.f32", win["prompt"], np.float32)
        w(f"mel_{i}.f32", win["mel"], np.float32)

    manifest = {
        "scenario": "stream_turbo",
        "seed": args.seed,
        "steps": args.steps,
        "cfg": args.cfg,
        "precision": json.loads((models / "config.json").read_text(encoding="utf-8"))
        .get("export_options", {}).get("precision", "fp32"),
        "window": params,
        "push_lengths": push_lengths,
        "block_lengths": [len(b) for b in blocks],
        "noise_files": [f"noise_{i}.f32" for i in range(len(noises))],
        "window_frames": [(int(w["frames"]), int(w["prompt_frames"])) for w in windows],
        "noise_frames": [int(n.shape[-1]) for n in noises],
        "samples": int(audio.size),
        "files": {
            "prompt_semantic": {"file": "prompt_semantic.i64", "shape": [1, len(prompt_semantic)]},
            "prompt_phones": {"file": "prompt_phones.i64", "shape": [len(prompt_phones)]},
            "refer_spec": {"file": "refer_spec.f32", "shape": [1, 1025, refer_spec.shape[-1]]},
            "refer_mel": {"file": "refer_mel.f32", "shape": [1, MEL, refer_mel.shape[-1]]},
            "target_phones": {"file": "target_phones.i64", "shape": [len(target_phones)]},
            "tokens": {"file": "tokens.i64", "shape": [int(tokens.size)]},
            "push_lengths": {"file": "push_lengths.i64", "shape": [len(push_lengths)]},
            "expected_audio": {"file": "expected_audio.f32", "shape": [int(audio.size)]},
            "fea_ref": {"file": "fea_ref.f32", "shape": list(fea_ref.shape)},
            "fea_todo": {"file": "fea_todo.f32", "shape": [1, 512, int(tokens.size) * 4]},
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"fixture 写入 {out.resolve()}")
    print(f"  块数 {len(blocks)} 分块样本 {[len(b) for b in blocks]}")
    print(f"  总样本 {audio.size} ({audio.size / 48000:.2f}s @48kHz), CFM 调用 {len(noises)} 次")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
