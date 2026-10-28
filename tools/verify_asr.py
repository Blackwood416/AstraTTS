"""
AstraTTS ASR 内容验收脚本
=========================
用 faster-whisper 转写生成的音频，并与输入文本做归一化后的字符错误率 (CER) 比较。
验收标准不是"有非空音频"或"有正确采样率"，而是语音内容确实与输入文本一致。

用法:
    python tools/verify_asr.py --audio test_outputs/v5_real_02.wav \
        --text "今天天气很不错，我们一起去公园散步吧。" [--model medium]

退出码: 0 = 通过 (CER <= --max_cer), 1 = 失败
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
import wave


def read_wav(path: str) -> tuple[float, int, int]:
    import soundfile as sf

    info = sf.info(path)
    return info.duration, info.samplerate, info.frames


# 只保留中日韩文字、拉丁字母和数字；去掉标点、空格与语气助词差异
_KEEP = re.compile(r"[^\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7afA-Za-z0-9]")
_CJK = re.compile(r"[^\u4e00-\u9fff]")
_LATIN = re.compile(r"[^A-Za-z]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = _KEEP.sub("", text)
    # Whisper 经常输出繁体，统一到简体后再比较 (手稿要求简繁归一化)
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import zhconv

        text = zhconv.convert(text, "zh-cn")
    except Exception:
        pass
    return text


def cjk_only(text: str) -> str:
    return _CJK.sub("", text)


def latin_only(text: str) -> str:
    return _LATIN.sub("", text)


def cer_of(ref: str, hyp: str) -> float:
    return edit_distance(ref, hyp) / max(len(ref), 1)


def edit_distance(ref: str, hyp: str) -> int:
    if not ref:
        return len(hyp)
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i]
        for j, hc in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1]


def transcribe(path: str, model_size: str, language: str | None) -> str:
    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, info = model.transcribe(
        path,
        language=language,
        beam_size=5,
        vad_filter=False,
        condition_on_previous_text=False,
    )
    text = "".join(seg.text for seg in segments)
    return text.strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="AstraTTS 生成音频 ASR 内容验收")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--text", required=True, help="期望的输入文本")
    ap.add_argument("--model", default="medium", help="faster-whisper 模型 (medium/small/...)")
    ap.add_argument("--language", default="zh")
    ap.add_argument("--max_cer", type=float, default=0.30)
    ap.add_argument("--accept", action="append", default=[],
                    help="可选的等价期望文本（例如 Whisper 会把“百分之五十”写成“50%”），可重复")
    ap.add_argument("--json_out", default=None)
    args = ap.parse_args(argv)

    duration, sr, n = read_wav(args.audio)
    hyp_raw = transcribe(args.audio, args.model, args.language)

    candidates = [args.text] + list(args.accept or [])
    best = None
    for cand in candidates:
        ref = normalize(cand)
        hyp = normalize(hyp_raw)
        cers = {"full": cer_of(ref, hyp)}
        # 分文种比较：避免 Whisper 把中文数字/英文缩写转写方式差异无限放大
        ref_cjk, hyp_cjk = cjk_only(ref), cjk_only(hyp)
        if ref_cjk:
            cers["cjk"] = cer_of(ref_cjk, hyp_cjk)
        ref_lat, hyp_lat = latin_only(ref), latin_only(hyp)
        if len(ref_lat) >= 4:
            cers["latin"] = cer_of(ref_lat, hyp_lat)
        score = min(cers.values()) if cers else 1.0
        entry = {"expected": cand, "normalized_expected": ref, "cers": cers, "score": score}
        if best is None or score < best["score"]:
            best = entry

    ref = best["normalized_expected"]
    hyp = normalize(hyp_raw)
    dist = edit_distance(ref, hyp)
    cer = best["score"]

    report = {
        "audio": args.audio,
        "sample_rate": sr,
        "samples": n,
        "duration_sec": round(duration, 3),
        "expected_text": args.text,
        "asr_text": hyp_raw,
        "normalized_expected": ref,
        "normalized_asr": hyp,
        "edit_distance": dist,
        "cer": round(cer, 4),
        "cer_detail": {k: round(v, 4) for k, v in best["cers"].items()},
        "matched_expected": best["expected"],
        "passed": cer <= args.max_cer,
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
