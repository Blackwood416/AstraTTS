"""
V5 分块 CFM 链路等价性验证
==========================
验证 "AstraTTS 侧的分块 + Euler ODE 循环"（C# 侧 RunV5Synthesis 所移植的算法，
此处用 Python + ONNX Runtime 复刻）与上游 PyTorch ``synthesize_v5_mel`` 完全等价。

做法：
1. 用真实 v5 权重实例化上游 SynthesizerTrnV3。
2. Monkeypatch ``torch.randn``，捕获参考实现内部每一次噪声采样。
3. 参考实现：直接调用上游 ``synthesize_v5_mel``。
4. 候选实现：本脚本按 AstraTTS 的分块算法重写，CFM 单步走导出的 ``cfm_step.onnx``，
   噪声使用步骤 2 捕获到的同一批张量。
5. 对比 mel 与最终 48 kHz 波形。

用法:
    python tools/verify_v5_pipeline.py --models resources/models_v2/v5turbo \
        --sovits test_models/gsv-v5-pretrained/s2Gv5turbo.pth
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools" / "converter"))
sys.path.insert(0, str(REPO_ROOT / "tools"))
from v5_ort_util import cfm_feed  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="V5 分块 CFM 链路等价性验证")
    ap.add_argument("--models", default="resources/models_v2/v5turbo")
    ap.add_argument("--sovits", default="test_models/gsv-v5-pretrained/s2Gv5turbo.pth")
    ap.add_argument("--vocoder", default="test_models/gsv-v5-pretrained/vocoder.pth")
    ap.add_argument("--upstream", default=None)
    args = ap.parse_args(argv)

    import v5_export as V

    V.bootstrap_upstream(args.upstream)
    ckpt = V.load_checkpoint(args.sovits)
    version = V.detect_version(ckpt, "v5turbo")
    vits, _hps = V.build_vits(ckpt, version)
    W = V._make_wrappers()
    torch = W["torch"]
    from module.models_v5 import synthesize_v5_mel

    torch.set_num_threads(8)
    torch.manual_seed(2024)

    import onnxruntime as ort

    def sess(name):
        so = ort.SessionOptions()
        so.log_severity_level = 3
        return ort.InferenceSession(str(Path(args.models) / name), so,
                                    providers=["CPUExecutionProvider"])

    cfm_sess = sess("cfm_step.onnx")
    voc_sess = sess("vocoder_48k.onnx")

    def cfm_step_ort(x, prompt_x, t, condition):
        return cfm_sess.run(None, cfm_feed(
            cfm_sess,
            x.astype(np.float32),
            prompt_x.astype(np.float32),
            np.array([t], dtype=np.float32),
            condition.astype(np.float32),
        ))[0]

    def cfm_inference_ort(condition, prompt, steps, cfg, noise):
        """CFMV5.inference() 的 ONNX 版本；noise 为已乘 temperature 的初始噪声。"""
        net_ch, frames = 100, condition.shape[1]
        prompt_len = prompt.shape[2]
        x = np.array(noise, dtype=np.float32).reshape(net_ch, frames) * V.V5_TEMPERATURE
        x[:, :prompt_len] = 0.0
        prompt_x = np.zeros((net_ch, frames), dtype=np.float32)
        prompt_x[:, :prompt_len] = prompt[0].astype(np.float32)
        zero_prompt = np.zeros_like(prompt_x)
        step = 1.0 / steps
        for i in range(steps):
            t = i * step
            v = cfm_step_ort(x[None], prompt_x[None], t, condition)
            v = v[0]
            if cfg > 1e-5:
                neg = cfm_step_ort(x[None], zero_prompt[None], t, condition)[0]
                v = v + cfg * (v - neg)
            x = x + step * v
            x[:, :prompt_len] = 0.0
        return x

    def synthesize_v5_mel_ort(fea_ref, fea_todo, mel_ref, steps, cfg, noises):
        """synthesize_v5_mel() 的逐行等价复刻（AstraTTS RunV5Synthesis 的算法）。"""
        ref_frames = min(mel_ref.shape[2], fea_ref.shape[2])
        mel_ref = mel_ref[:, :, :ref_frames][:, :, -500:]
        fea_ref = fea_ref[:, :, :ref_frames][:, :, -500:]
        ref_frames = mel_ref.shape[2]
        chunk_frames = min(1000 - ref_frames, 640)
        original_mel, original_features = mel_ref, fea_ref
        rolling_mel, rolling_features = mel_ref, fea_ref
        results = []
        cursor = 0
        index = 0
        for start in range(0, fea_todo.shape[2], chunk_frames):
            target = fea_todo[:, :, start:start + chunk_frames]
            if index == 0:
                prompt, features = original_mel.numpy(), original_features.numpy()
            else:
                tail = min(32, ref_frames, rolling_mel.shape[2], rolling_features.shape[2])
                prefix = ref_frames - tail
                prompt = torch.cat((original_mel[:, :, :prefix], rolling_mel[:, :, -tail:]), dim=-1).numpy()
                features = torch.cat((original_features[:, :, :prefix], rolling_features[:, :, -tail:]), dim=-1).numpy()
            mu = np.concatenate((features, target.numpy()), axis=-1).transpose(0, 2, 1)
            generated = cfm_inference_ort(mu, prompt, steps, cfg, noises[cursor])
            cursor += 1
            generated = generated[None, :, prompt.shape[2]:]
            results.append(torch.from_numpy(generated).float())
            rolling_mel = results[-1][:, :, -ref_frames:]
            rolling_features = target[:, :, -ref_frames:]
            index += 1
        return torch.cat(results, dim=-1), cursor

    # ---- 构造输入：参考 420 帧、目标 1500 帧，跨越 3 个 chunk ----
    ref_frames, todo_frames = 420, 1500
    torch.manual_seed(11)
    fea_ref = torch.randn(1, 512, ref_frames)
    fea_todo = torch.randn(1, 512, todo_frames)
    mel_ref = torch.randn(1, 100, ref_frames) * 0.5

    captured = []
    orig_randn = torch.randn

    def patched_randn(*a, **kw):
        out = orig_randn(*a, **kw)
        captured.append(out.clone())
        return out

    steps, cfg = 4, 0.0
    torch.randn = patched_randn
    try:
        torch.manual_seed(777)
        with torch.inference_mode():
            ref_mel = synthesize_v5_mel(vits, fea_ref, fea_todo, mel_ref, steps, cfg)
    finally:
        torch.randn = orig_randn

    print(f"上游 synthesize_v5_mel: mel{tuple(ref_mel.shape)}, 捕获噪声 {len(captured)} 次")

    cand_mel, used = synthesize_v5_mel_ort(fea_ref, fea_todo, mel_ref, steps, cfg,
                                          [t.numpy() for t in captured])
    assert used == len(captured), f"噪声消费数不一致: used={used}, captured={len(captured)}"

    if cand_mel.shape != ref_mel.shape:
        raise SystemExit(f"mel 形状不一致: upstream{tuple(ref_mel.shape)} vs ort{tuple(cand_mel.shape)}")
    d = (cand_mel - ref_mel).abs()
    denom = max(float(ref_mel.abs().max()), 1e-6)
    print(f"mel  maxabs={float(d.max()):.3e} rel={float(d.max())/denom:.3e}")
    if float(d.max()) / denom > 2e-3:
        raise SystemExit("mel 与上游不一致")

    # ---- 反归一化 + 声码器 ----
    def denorm(x):
        return (x + 1) / 2 * (2 - (-12)) + (-12)

    gen = V.build_vocoder(args.vocoder)
    with torch.inference_mode():
        ref_audio = gen(denorm(ref_mel))[0, 0].numpy()

    ort_audio = voc_sess.run(None, {"mel": denorm(cand_mel).numpy().astype(np.float32)})[0][0, 0]
    da = np.abs(ref_audio - ort_audio)
    print(f"波形 maxabs={float(da.max()):.3e} len={len(ort_audio)} "
          f"({len(ort_audio)/48000:.2f}s @48kHz)")
    if float(da.max()) > 2e-3:
        raise SystemExit("波形与上游不一致")

    print("\n✅ V5 分块 CFM / ODE / 声码器链路与上游 PyTorch 完全等价")
    return 0


def vits_cached_vocoder(_x):  # pragma: no cover - placeholder guard
    return None


if __name__ == "__main__":
    raise SystemExit(main())
