"""
V5 流式合成参考实现（后端无关）
===============================
逐行移植上游 ``GPT_SoVITS/TTS_infer_pack/streaming.py::stream_v5_windows``。

被三方共用，避免出现多套实现：
* ``tools/verify_v5_streaming.py``  —— 与上游 PyTorch 逐样本比对
* ``tools/v5_make_stream_fixture.py`` —— 生成 C# 侧数值对齐 fixture
* 以及将来任何 Python 侧回归脚本

后端通过四个回调注入，便于在 PyTorch / ONNX Runtime 之间切换：

    encp(n_tokens)                                   -> fea_todo [1, 512, T]
    noise_source(mu_frames)                          -> 标准正态 float32 [mel_ch, mu_frames]
    cfm(mu_frames_major[T,512], prompt[1,mel,Tpl], noise) -> mel [1, mel_ch, mu_frames - Tpl]
    voc(mel_normalized[mel_ch, T])                   -> 音频一维 float32

``noise_source`` 单独拿出来是为了让 C# 侧可以用注入噪声的方式复现同一条轨迹。
"""

from __future__ import annotations

import math

MEL_CHANNELS = 100
UPSAMPLE = 480


def run_stream(
    *,
    encp,
    noise_source,
    cfm,
    voc,
    reference_frames,
    ref_features,
    ref_mel,
    target_frames,
    push_lengths,
    steps,
    cfg,
    mel_ch=MEL_CHANNELS,
    upsample=UPSAMPLE,
    core=200,
    future=12,
    holdback=50,
    overlap=4,
    left_context=24,
    total_chunk_frames=1000,
    rolling_tail_frames=32,
):
    """跑一遍流式合成。

    :param push_lengths: 每次 ``Push`` 携带的 token 数（递增），最后一帧视为 finished。
    :param target_frames: 语义 token 序列（一维整型）。
    :returns: (blocks, schedule)；blocks 为 float32 numpy 数组列表（48 kHz），
              schedule 为每次 CFM 调用的描述字典列表。
    """
    import numpy as np

    core = max(1, int(core))
    future = int(future)
    holdback = max(0, int(holdback))
    fade_frames = min(int(overlap), core - 1)
    fade = fade_frames * upsample
    left_frames = max(int(left_context), fade_frames)

    ref_features = np.asarray(ref_features, np.float32)
    ref_mel = np.asarray(ref_mel, np.float32)
    count = min(int(reference_frames), ref_features.shape[-1], ref_mel.shape[-1])
    ref_features = ref_features[..., -count:]
    ref_mel = ref_mel[..., -count:]
    if count + core + future > total_chunk_frames:
        raise ValueError("参考帧 + 流式窗口超过 V5 上下文上限")

    alpha = np.linspace(0, 1, fade, dtype=np.float32) if fade else None
    history = ref_mel[..., :0]
    history_frames = 0
    history_limit = max(left_frames, rolling_tail_frames)
    pending = None
    cursor = 0
    previous = 0
    blocks = []
    schedule = []
    target_frames = np.asarray(target_frames, np.int64).reshape(-1)

    for index, push_len in enumerate(push_lengths):
        finished = index == len(push_lengths) - 1
        n = int(push_len)
        if n < previous:
            raise ValueError("语义流回退")
        previous = n

        needed = math.ceil((cursor + core + future + holdback) / 4)
        if not finished and n < needed:
            continue

        fea = np.asarray(encp(target_frames[:n]), np.float32)
        if fea.ndim == 2:
            fea = fea[None]
        total = fea.shape[-1]
        safe_end = total if finished else max(0, total - future - holdback)

        while cursor < total and (finished or cursor + core <= safe_end):
            end = min(cursor + core, total)
            if cursor == 0:
                prompt, features = ref_mel, ref_features
            else:
                tail = min(rolling_tail_frames, count, history_frames)
                prefix = count - tail
                prompt = np.concatenate((ref_mel[..., :prefix], history[..., -tail:]), -1)
                features = np.concatenate((ref_features[..., :prefix],
                                           fea[..., cursor - tail:cursor]), -1)

            seg_end = min(end + future, total)
            seg_frames = seg_end - cursor
            mu = np.concatenate((features, fea[..., cursor:seg_end]), -1).transpose(0, 2, 1)
            mu = np.ascontiguousarray(mu, np.float32)
            mu_frames = count + seg_frames

            noise = noise_source(mu_frames)
            generated = np.asarray(cfm(mu, prompt, noise), np.float32)

            left_frames_used = min(left_frames, history_frames)
            left = history[..., -left_frames_used:] if left_frames_used else history[..., :0]
            audio = np.asarray(voc(np.concatenate((left, generated), -1)), np.float32).reshape(-1)
            offset = left_frames_used * upsample
            want = (end - cursor) * upsample
            if offset + want > audio.size:
                raise ValueError("声码器返回的窗口不完整")
            current = audio[offset:offset + want]

            keep_pending = bool(fade) and (not finished or end != total)
            if pending is None:
                prefix_audio = current[:0]
            else:
                prefix_audio = pending * (1 - alpha) + audio[offset - fade:offset] * alpha

            if keep_pending and want > fade:
                block = np.concatenate((prefix_audio, current[:-fade]))
                pending = current[-fade:]
            else:
                block = np.concatenate((prefix_audio, current))
                pending = None

            accepted = generated[..., :end - cursor]
            history = np.concatenate((history, accepted), -1)[..., -history_limit:]
            history_frames = history.shape[-1]

            schedule.append({
                "cursor": cursor,
                "end": end,
                "prompt_frames": count,
                "mu_frames": mu_frames,
                "noise_frames": mu_frames,
            })
            cursor = end
            if not np.isfinite(block).all():
                raise ValueError("产生非有限音频")
            blocks.append(block)

        if finished:
            if cursor != total:
                raise ValueError(f"流式未冲刷完所有声学帧: cursor={cursor}, total={total}")
            if pending is not None:
                blocks.append(pending)
            return blocks, schedule

    raise ValueError("语义流没有最终结果")
