"""
生成 V5 数值对齐 fixture
=========================
用已验证与上游 PyTorch 完全等价的 ONNX+ORT 链路产生一组确定性输入/输出，
供 AstraTTS.Tests 的 V5PipelineParityTests 逐元素比对 C# 实现。

覆盖的场景（每个场景独立噪声序列与期望波形）：

``turbo_4step_cfg0``   steps=4, cfg=0.0, 长目标（3 chunk，滚动尾部）
``dev_8step_cfg13``    steps=8, cfg=1.3, 中目标（2 chunk）—— 覆盖 CFG 负分支

产物（默认 test_models/v5_fixture/）：
  manifest.json
  <scenario>/<name>.i64|.f32   原始张量
  <scenario>/expected_audio.f32  RunV5Synthesis 期望输出（48 kHz）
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
sys.path.insert(0, str(REPO_ROOT / "tools" / "converter"))

V5_TEMPERATURE = 0.875
MEL_CH = 100
FEA_CH = 512
REF_FRAMES_MAX = 500
ROLLING_TAIL = 32
MAX_TARGET_CHUNK = 640
TOTAL_CHUNK = 1000

SCENARIOS = [
    {"name": "turbo_4step_cfg0", "steps": 4, "cfg": 0.0, "target_tokens": 400, "seed": 20240617},
    {"name": "dev_8step_cfg13", "steps": 8, "cfg": 1.3, "target_tokens": 330, "seed": 987654321},
]


def dump(dirpath: Path, name: str, arr: np.ndarray, tensors: dict):
    arr = np.ascontiguousarray(arr)
    assert arr.dtype in (np.int64, np.float32), arr.dtype
    suffix = "i64" if arr.dtype == np.int64 else "f32"
    arr.tofile(dirpath / f"{name}.{suffix}")
    tensors[name] = {"file": f"{name}.{suffix}", "shape": list(arr.shape), "dtype": suffix}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="生成 V5 数值对齐 fixture")
    ap.add_argument("--models", default="resources/models_v2/v5turbo")
    ap.add_argument("--out", default="test_models/v5_fixture")
    ap.add_argument("--prompt_tokens", type=int, default=105)
    ap.add_argument("--prompt_phones", type=int, default=18)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"version": "v5turbo", "output_sampling_rate": 48000, "scenarios": []}

    import onnxruntime as ort

    def sess(name):
        so = ort.SessionOptions()
        so.log_severity_level = 3
        return ort.InferenceSession(str(Path(args.models) / name), so,
                                    providers=["CPUExecutionProvider"])

    encp_sess = sess("v5_encp.onnx")
    cfm_sess = sess("cfm_step.onnx")
    voc_sess = sess("vocoder_48k.onnx")

    for spec in SCENARIOS:
        name = spec["name"]
        steps, cfg = int(spec["steps"]), float(spec["cfg"])
        sdir = out / name
        sdir.mkdir(parents=True, exist_ok=True)
        tensors: dict = {}

        rng = np.random.default_rng(spec["seed"])
        prompt_semantic = rng.integers(0, 1024, size=(1, 1, args.prompt_tokens), dtype=np.int64)
        prompt_phones = rng.integers(0, 720, size=(1, args.prompt_phones), dtype=np.int64)
        target_semantic = rng.integers(0, 1024, size=(1, 1, spec["target_tokens"]), dtype=np.int64)
        target_phones = rng.integers(0, 720, size=(1, spec["target_tokens"] * 2), dtype=np.int64)
        refer_spec = (rng.standard_normal((1, 1025, 210)) * 0.5 + 1.0).astype(np.float32)
        refer_mel = (rng.standard_normal((1, MEL_CH, 421)) * 0.4).astype(np.float32)

        fea_ref, fea_todo, _ge = encp_sess.run(None, {
            "prompt_semantic": prompt_semantic,
            "prompt_phones": prompt_phones,
            "target_semantic": target_semantic,
            "target_phones": target_phones,
            "refer_spec": refer_spec,
        })
        fea_ref = np.asarray(fea_ref, dtype=np.float32)
        fea_todo = np.asarray(fea_todo, dtype=np.float32)

        # ---- 复刻 AstraTTS RunV5Synthesis 的分块 CFM 循环 ----
        ref_frames = min(refer_mel.shape[2], fea_ref.shape[2])
        orig_mel = refer_mel[:, :, :ref_frames][:, :, -REF_FRAMES_MAX:]
        orig_fea = fea_ref[:, :, :ref_frames][:, :, -REF_FRAMES_MAX:]
        ref_frames = orig_mel.shape[2]
        chunk = min(TOTAL_CHUNK - ref_frames, MAX_TARGET_CHUNK)

        rolling_mel, rolling_fea = orig_mel, orig_fea
        results = []
        noises = []
        index = 0
        for start in range(0, fea_todo.shape[2], chunk):
            target = fea_todo[:, :, start:start + chunk]
            if index == 0:
                prompt, features = orig_mel, orig_fea
            else:
                tail = min(ROLLING_TAIL, ref_frames, rolling_mel.shape[2], rolling_fea.shape[2])
                prefix = ref_frames - tail
                prompt = np.concatenate((orig_mel[:, :, :prefix], rolling_mel[:, :, -tail:]), axis=-1)
                features = np.concatenate((orig_fea[:, :, :prefix], rolling_fea[:, :, -tail:]), axis=-1)

            mu = np.concatenate((features, target), axis=-1).transpose(0, 2, 1)  # [1, T, 512]
            frames = mu.shape[1]
            prompt_len = prompt.shape[2]

            noise = rng.standard_normal((1, MEL_CH, frames)).astype(np.float32)
            noises.append(noise)

            x = noise[0] * V5_TEMPERATURE
            x[:, :prompt_len] = 0.0
            prompt_x = np.zeros((MEL_CH, frames), dtype=np.float32)
            prompt_x[:, :prompt_len] = prompt[0]
            zero_prompt = np.zeros_like(prompt_x)

            step = 1.0 / steps
            for i in range(steps):
                t = i * step
                v = cfm_sess.run(None, cfm_feed(
                    cfm_sess, x[None], prompt_x[None],
                    np.array([t], dtype=np.float32), mu,
                ))[0][0]
                if cfg > 1e-5:
                    neg = cfm_sess.run(None, cfm_feed(
                        cfm_sess, x[None], zero_prompt[None],
                        np.array([t], dtype=np.float32), mu,
                    ))[0][0]
                    v = v + cfg * (v - neg)
                x = x + step * v
                x[:, :prompt_len] = 0.0

            generated = x[None][:, :, prompt_len:]
            results.append(generated)
            rolling_mel = generated[:, :, -ref_frames:]
            rolling_fea = target[:, :, -ref_frames:]
            index += 1

        mel = np.concatenate(results, axis=-1)
        denorm = (mel + 1.0) * 0.5 * (2.0 - (-12.0)) + (-12.0)
        audio = voc_sess.run(None, {"mel": denorm.astype(np.float32)})[0]

        print(f"[{name}] chunks={len(results)} mel{mel.shape} audio{audio.shape} "
              f"cfm_calls={sum(1 for _ in noises) * steps * (2 if cfg > 1e-5 else 1)}")

        dump(sdir, "prompt_semantic", prompt_semantic.astype(np.int64), tensors)
        dump(sdir, "prompt_phones", prompt_phones.astype(np.int64), tensors)
        dump(sdir, "target_semantic", target_semantic.astype(np.int64), tensors)
        dump(sdir, "target_phones", target_phones.astype(np.int64), tensors)
        dump(sdir, "refer_spec", refer_spec, tensors)
        dump(sdir, "refer_mel", refer_mel, tensors)
        for i, n in enumerate(noises):
            dump(sdir, f"noise_{i}", n.astype(np.float32), tensors)
        dump(sdir, "expected_audio", np.asarray(audio, dtype=np.float32).reshape(-1), tensors)

        manifest["scenarios"].append({
            "name": name,
            "steps": steps,
            "cfg": cfg,
            "num_chunks": len(results),
            "dir": name,
            "tensors": tensors,
        })

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"fixture 写入 {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
