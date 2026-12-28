"""
V5 流式合成（stream_v5_windows）等价性验证
=========================================
分两层验证，把「算法是否正确」和「ONNX 数值差」拆开：

1. **算法层**：用 ``tools/v5_stream_ref.py``（也就是 C# 实现要移植的算法）驱动上游
   PyTorch 组件，并重放上游捕获的 CFM 噪声 → 应与上游逐样本完全一致。
2. **实现层**：同一份算法换成 ONNX Runtime 组件 → 只剩 ONNX/PyTorch 数值差
   （fp16 权重存储 + 浮点求和顺序），用 SNR 衡量。

参数默认值与上游 ``TTS_infer_pack/streaming.py`` / ``TTS.py`` 一致：
    streaming_chunk_seconds        = 2.0   → core  = 200 mel 帧
    streaming_lookahead_seconds    = 0.12  → future = 12 帧
    streaming_overlap_seconds      = 0.04  → fade  = 4 帧 (1920 样本 @48kHz)
    gpt_streaming_lookahead_seconds= 0.5   → holdback = 50 帧
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools" / "converter"))
sys.path.insert(0, str(REPO_ROOT / "tools"))
from v5_ort_util import V5CfmRunner  # noqa: E402

MEL = 100
UP = 480


class _Stop:
    def is_set(self):
        return False


def load_upstream_streaming(upstream_root):
    """直接按文件加载 streaming.py，绕过会拉入 ffmpeg/i18n 的包 __init__。"""
    if "tools.acceleration" not in sys.modules:
        _tools = types.ModuleType("tools")
        _accel = types.ModuleType("tools.acceleration")
        _accel.create_acceleration = lambda *a, **k: None
        _tools.acceleration = _accel
        sys.modules.setdefault("tools", _tools)
        sys.modules["tools.acceleration"] = _accel
    path = Path(upstream_root) / "GPT_SoVITS" / "TTS_infer_pack" / "streaming.py"
    spec = importlib.util.spec_from_file_location("gpt_sovits_streaming", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.stream_v5_windows


def should_round_reference_to_fp16(export_precision: str, reference_precision: str) -> bool:
    """Return True only when caller explicitly requests matching fp16-weights rounding."""
    return export_precision == "fp16-weights" and reference_precision == "match-export"


def read_model_config(models_dir: str | Path) -> dict:
    cfg_path = Path(models_dir) / "config.json"
    if not cfg_path.exists():
        return {}
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def resolve_model_version(
    ckpt: dict,
    models_dir: str | Path,
    cli_version: str | None = None,
    *,
    config: dict | None = None,
    detect_version=None,
) -> str:
    cfg = read_model_config(models_dir) if config is None else config
    config_version = (cfg.get("model") or {}).get("version") or None
    explicit_version = cli_version or config_version
    if detect_version is None:
        import v5_export as V
        detect_version = V.detect_version
    return detect_version(ckpt, explicit_version)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="V5 流式合成等价性验证")
    ap.add_argument("--models", default="resources/models_v2/v5turbo")
    ap.add_argument("--sovits", default="test_models/gsv-v5-pretrained/s2Gv5turbo.pth")
    ap.add_argument("--vocoder", default="test_models/gsv-v5-pretrained/vocoder.pth")
    ap.add_argument("--upstream", default=None)
    ap.add_argument(
        "--model-version", "--model_version",
        dest="model_version",
        default=None,
        choices=("v5dev", "v5turbo"),
        help="显式指定 V5 模型版本（默认从 config.json model.version 或 checkpoint 元数据自动识别）",
    )
    ap.add_argument("--target_tokens", type=int, default=260)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--cfg", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument(
        "--reference-precision", "--reference_precision",
        dest="reference_precision",
        default="fp32",
        choices=("fp32", "match-export"),
        help="PyTorch 参考侧权重精度：fp32（默认，保持原始 FP32 权重以测量真实量化漂移）"
             " 或 match-export（按 config.json 精度舍入，仅隔离流式算法差异）",
    )
    return ap


def main(argv=None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    import v5_export as V
    import v5_stream_ref

    V.bootstrap_upstream(args.upstream)
    stream_v5_windows = load_upstream_streaming(V.find_upstream(args.upstream))

    cfg = read_model_config(args.models)
    ckpt = V.load_checkpoint(args.sovits)
    version = resolve_model_version(
        ckpt, args.models, args.model_version, config=cfg, detect_version=V.detect_version
    )
    vits, _ = V.build_vits(ckpt, version)
    gen = V.build_vocoder(args.vocoder)
    W = V._make_wrappers()
    torch = W["torch"]
    torch.set_num_threads(8)

    precision = (cfg.get("export_options") or {}).get("precision") or "fp32"
    round_ref = should_round_reference_to_fp16(precision, args.reference_precision)
    if round_ref:
        V.round_modules_to_fp16(vits)
    ref_label = "fp16-rounded" if round_ref else "fp32"
    print(f"ONNX 精度: {precision}, PyTorch 参考精度: {ref_label}")

    def denorm(x):
        return (x + 1) / 2 * 14 - 12

    # ---------------- 参考状态 / 语义流 ----------------
    nprng = np.random.default_rng(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 1)
    prompt_tokens = torch.randint(0, 1024, (1, 1, 105), generator=rng, dtype=torch.long)
    prompt_phones = torch.randint(0, 700, (1, 18), generator=rng, dtype=torch.long)
    refer_spec = torch.from_numpy((nprng.standard_normal((1, 1025, 210)) * 0.5 + 1).astype(np.float32))
    refer_mel = torch.from_numpy((nprng.standard_normal((1, MEL, 421)) * 0.4).astype(np.float32))
    with torch.inference_mode():
        fea_ref, ge = vits.decode_encp(prompt_tokens, prompt_phones, refer_spec)
    reference = (prompt_phones[0].tolist(), None, prompt_tokens, refer_spec, fea_ref, ge, refer_mel)

    all_tokens = torch.randint(0, 1024, (args.target_tokens,), generator=rng, dtype=torch.long)
    push_lengths = list(range(8, args.target_tokens, 8)) + [args.target_tokens]

    def token_updates():
        for i, n in enumerate(push_lengths):
            yield all_tokens[:n], i == len(push_lengths) - 1

    req = {
        "streaming_chunk_seconds": 2.0,
        "streaming_lookahead_seconds": 0.12,
        "streaming_overlap_seconds": 0.04,
        "gpt_streaming_lookahead_seconds": 0.5,
        "speed_factor": 1.0,
        "sample_steps": args.steps,
        "cfg_rate": args.cfg,
    }

    # ---------------- 上游 ----------------
    captured, orig_randn = [], torch.randn

    def patched_randn(*a, **kw):
        out = orig_randn(*a, **kw)
        captured.append(out.clone())
        return out

    torch.randn = patched_randn
    try:
        with torch.inference_mode():
            upstream_pcm = [np.asarray(p).astype(np.int16) for p in stream_v5_windows(
                vits, gen, denorm, "cpu", token_updates(), prompt_phones[0].tolist(),
                reference, req, _Stop())]
    finally:
        torch.randn = orig_randn
    up_audio = np.concatenate(upstream_pcm)
    up_blocks = [len(p) for p in upstream_pcm]
    print(f"上游: {len(upstream_pcm)} 块, {len(up_audio)} 样本 ({len(up_audio)/48000:.2f}s), "
          f"捕获 CFM 噪声 {len(captured)} 次")

    # ---------------- 后端 ----------------
    import onnxruntime as ort

    def sess(name):
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        return ort.InferenceSession(str(Path(args.models) / name), so,
                                    providers=["CPUExecutionProvider"])

    cfm_so = ort.SessionOptions()
    cfm_so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    encp_sess = sess("v5_encp.onnx")
    cfm_runner = V5CfmRunner.from_model_dir(
        args.models, session_options=cfm_so, temperature=V.V5_TEMPERATURE, mel_channels=MEL)
    voc_sess = sess("vocoder_48k.onnx")
    pt, pp, spec_np = prompt_tokens.numpy(), prompt_phones.numpy(), refer_spec.numpy()
    replay = {"i": 0}

    def noise_replay(frames):
        n = captured[replay["i"]]
        replay["i"] += 1
        arr = n.numpy()
        if arr.shape != (1, MEL, frames):
            raise SystemExit(f"噪声形状不匹配: {arr.shape} vs (1,{MEL},{frames})")
        return arr[0]

    def torch_backend():
        def encp(tokens_np):
            with torch.inference_mode():
                fea, _g = vits.decode_encp(
                    torch.from_numpy(np.asarray(tokens_np, np.int64)).reshape(1, 1, -1),
                    prompt_phones, refer_spec, ge, 1.0)
            return fea.numpy()

        def cfm(mu, prompt, noise):
            torch.randn = lambda *a, **kw: torch.from_numpy(noise).unsqueeze(0).clone()
            try:
                with torch.inference_mode():
                    out = vits.cfm.inference(
                        torch.from_numpy(mu),
                        torch.full((1,), mu.shape[1], dtype=torch.long),
                        prompt if torch.is_tensor(prompt) else torch.from_numpy(prompt),
                        args.steps, V.V5_TEMPERATURE, args.cfg)
            finally:
                torch.randn = orig_randn
            return out[..., prompt.shape[-1]:].numpy()

        def voc(mel_np):
            with torch.inference_mode():
                return gen(denorm(torch.from_numpy(mel_np)))[0, 0].float().numpy()

        return encp, cfm, voc

    def ort_backend():
        def encp(tokens_np):
            outs = encp_sess.run(None, {
                "prompt_semantic": pt, "prompt_phones": pp,
                "target_semantic": np.asarray(tokens_np, np.int64).reshape(1, 1, -1),
                "target_phones": pp, "refer_spec": spec_np})
            return outs[1]

        def cfm(mu, prompt, noise):
            return cfm_runner.run(mu, prompt, steps=args.steps, cfg=args.cfg, noise=noise)

        def voc(mel_np):
            return voc_sess.run(None, {"mel": denorm(torch.from_numpy(mel_np)).numpy()})[0][0, 0]

        return encp, cfm, voc

    def run(backend_factory):
        encp, cfm, voc = backend_factory()
        return v5_stream_ref.run_stream(
            encp=encp, noise_source=noise_replay, cfm=cfm, voc=voc,
            reference_frames=500, ref_features=fea_ref.numpy(), ref_mel=refer_mel.numpy(),
            target_frames=all_tokens.numpy(), push_lengths=push_lengths,
            steps=args.steps, cfg=args.cfg,
            core=200, future=12, holdback=50, overlap=4, left_context=24)

    # 算法层
    replay["i"] = 0
    ref_blocks, _ = run(torch_backend)
    ref_n = replay["i"]
    ref_audio = np.concatenate([(np.clip(b, -1, 1) * 32767).astype(np.int16) for b in ref_blocks])
    ref_d = np.abs(ref_audio.astype(np.int32) - up_audio.astype(np.int32))
    print(f"算法层(PyTorch 组件重放噪声): 块数 {len(ref_blocks)}/{len(up_blocks)} "
          f"噪声 {ref_n}/{len(captured)}, maxdiff={ref_d.max()} int16, 不一致={int((ref_d > 0).sum())}")

    # 实现层
    replay["i"] = 0
    ort_blocks, _ = run(ort_backend)
    ort_audio = np.concatenate([(np.clip(b, -1, 1) * 32767).astype(np.int16) for b in ort_blocks])
    ort_d = np.abs(ort_audio.astype(np.int32) - up_audio.astype(np.int32))
    print(f"实现层(ONNX 组件):            块数 {len(ort_blocks)}/{len(up_blocks)} "
          f"噪声 {replay['i']}/{len(captured)}, maxdiff={ort_d.max()} int16")

    ok = True
    if [len(b) for b in ref_blocks] != up_blocks or [len(b) for b in ort_blocks] != up_blocks:
        print("❌ 分块边界与上游不一致")
        ok = False
    if ref_d.max() > 1:
        print(f"❌ 算法层与上游不一致 (maxdiff={ref_d.max()})")
        ok = False

    # 实现层只差浮点顺序/fp16 权重存储，波形几乎重合；这种近似同一波形的逐样本
    # maxdiff 会被最陡膝部放大，所以用 SNR + RMS 误差判定。
    sig_rms = float(np.sqrt(np.mean(up_audio.astype(np.float32) ** 2)) + 1e-12)
    err_rms = float(np.sqrt(np.mean(ort_d.astype(np.float32) ** 2)))
    snr = 20 * np.log10(sig_rms / max(err_rms, 1e-9))
    print(f"实现层总体: signal_rms={sig_rms:.1f} err_rms={err_rms:.2f} SNR={snr:.1f} dB")
    if snr < 45 or err_rms > 4:
        print(f"❌ ONNX 实现层误差超出容忍 (SNR={snr:.1f} dB, err_rms={err_rms:.2f})")
        ok = False

    if ok:
        print("\n✅ 流式算法与上游 stream_v5_windows 逐样本等价；"
              f"ONNX 实现层 SNR {snr:.0f} dB，仅为浮点/权重精度差")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
