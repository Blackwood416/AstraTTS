"""
AstraTTS ASR 内容验收脚本
=========================
用 faster-whisper 转写生成的音频，并与输入文本做归一化后的字符错误率 (CER) 比较。
验收标准不是"有非空音频"或"有正确采样率"，而是语音内容确实与输入文本一致。

用法:
    python tools/verify_asr.py --audio test_outputs/v5_real_02.wav \
        --text "今天天气很不错，我们一起去公园散步吧。" [--model medium]

退出码: 0 = 通过 (gated CER <= --max_cer), 1 = 失败
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata


def read_wav(path: str) -> tuple[float, int, int]:
    import soundfile as sf

    info = sf.info(path)
    return info.duration, info.samplerate, info.frames


# 只保留中日韩文字、假名、拉丁字母和数字；去掉标点、空格与语气助词差异
_KEEP = re.compile(r"[^\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7afA-Za-z0-9]")
_CJK = re.compile(r"[^\u4e00-\u9fff]")
_LATIN = re.compile(r"[^A-Za-z]")
_KANA = re.compile(r"[^\u3040-\u30ff]")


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


def kana_only(text: str) -> str:
    return _KANA.sub("", text)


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


def compute_script_cers(ref: str, hyp: str) -> dict[str, float]:
    """分别计算 full / cjk / latin / kana 的 CER，仅对参考文本中存在的脚本计分。"""
    cers: dict[str, float] = {"full": cer_of(ref, hyp)}
    ref_cjk, hyp_cjk = cjk_only(ref), cjk_only(hyp)
    if ref_cjk:
        cers["cjk"] = cer_of(ref_cjk, hyp_cjk)
    ref_lat, hyp_lat = latin_only(ref), latin_only(hyp)
    if ref_lat:
        cers["latin"] = cer_of(ref_lat, hyp_lat)
    ref_kana, hyp_kana = kana_only(ref), kana_only(hyp)
    if ref_kana:
        cers["kana"] = cer_of(ref_kana, hyp_kana)
    return cers


def evaluate_candidates(candidates: list[str], hyp_raw: str) -> dict:
    """对期望文本候选列表评分。

    每个候选按 full CER 与所有激活脚本子集 CER 的最大值门禁（避免混合语种中
    一个无错脚本掩盖另一脚本的回归）；多个 --accept 等价候选之间取最优。
    """
    hyp = normalize(hyp_raw)
    best = None
    for cand in candidates:
        ref = normalize(cand)
        cers = compute_script_cers(ref, hyp)
        score = max(cers.values()) if cers else 1.0
        entry = {
            "expected": cand,
            "normalized_expected": ref,
            "normalized_asr": hyp,
            "cers": cers,
            "score": score,
        }
        if best is None or score < best["score"]:
            best = entry
    assert best is not None
    return best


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
    ap.add_argument("--audio", required=False, default=None)
    ap.add_argument("--text", required=True, help="期望的输入文本")
    ap.add_argument("--model", default="medium", help="faster-whisper 模型 (medium/small/...)")
    ap.add_argument("--language", default="zh")
    ap.add_argument("--max_cer", type=float, default=0.30)
    ap.add_argument("--accept", action="append", default=[],
                    help="可选的等价期望文本（例如 Whisper 会把“百分之五十”写成“50%”），可重复")
    ap.add_argument("--asr_text", default=None,
                    help="可选：直接提供转写文本（跳过 Whisper 推理，用于离线复核与单测）")
    ap.add_argument("--json_out", default=None)
    args = ap.parse_args(argv)

    if args.asr_text is not None:
        hyp_raw = args.asr_text
        if args.audio:
            duration, sr, n = read_wav(args.audio)
        else:
            duration, sr, n = 0.0, 0, 0
    else:
        if not args.audio:
            ap.error("--audio is required unless --asr_text is provided")
        duration, sr, n = read_wav(args.audio)
        hyp_raw = transcribe(args.audio, args.model, args.language)

    candidates = [args.text] + list(args.accept or [])
    best = evaluate_candidates(candidates, hyp_raw)

    ref = best["normalized_expected"]
    hyp = best["normalized_asr"]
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
