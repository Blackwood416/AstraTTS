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
from collections.abc import Sequence
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from eval_seed_tts import (  # noqa: E402
    normalize_arabic_numbers,
    normalize_en_numbers,
    normalize_ja_numbers,
)


def read_wav(path: str) -> tuple[float, int, int]:
    import soundfile as sf

    info = sf.info(path)
    return info.duration, info.samplerate, info.frames


# 只保留中日韩文字、假名、拉丁字母和数字；去掉标点、空格与语气助词差异
_KEEP = re.compile(r"[^\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7afA-Za-z0-9]")
_KEEP_EN = re.compile(r"[^a-z0-9'\s]")
_KEEP_WITH_SPACE = re.compile(r"[^\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7afA-Za-z0-9'\s]")
_CJK = re.compile(r"[^\u4e00-\u9fff]")
_LATIN = re.compile(r"[^A-Za-z]")
_LATIN_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
_KANA = re.compile(r"[^\u3040-\u30ff]")


def _apply_number_normalization(text: str, language: str) -> str:
    if language == "en":
        return normalize_en_numbers(text)
    if language == "ja":
        return normalize_ja_numbers(text)
    return normalize_arabic_numbers(text)


def _normalize_preserving_spaces(text: str, language: str = "zh", normalize_numbers: bool = False) -> str:
    text = unicodedata.normalize("NFKC", text)
    if normalize_numbers:
        text = _apply_number_normalization(text, language)
    text = text.lower()
    text = re.sub(r"[-–—]", " ", text)
    if language == "en":
        text = _KEEP_EN.sub(" ", text)
        return re.sub(r"\s+", " ", text).strip()

    if language == "zh":
        # Whisper 经常输出繁体，仅中文模式统一到简体后再比较（避免误改日语汉字）
        try:
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                import zhconv

            text = zhconv.convert(text, "zh-cn")
        except Exception:
            pass
    text = _KEEP_WITH_SPACE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize(text: str, language: str = "zh", normalize_numbers: bool = False) -> str:
    spaced = _normalize_preserving_spaces(text, language=language, normalize_numbers=normalize_numbers)
    if language == "en":
        return spaced
    return _KEEP.sub("", spaced)


def cjk_only(text: str) -> str:
    return _CJK.sub("", text)


def latin_only(text: str) -> str:
    return _LATIN.sub("", text)


def latin_words(text: str) -> list[str]:
    return _LATIN_WORD.findall(text.lower())


def kana_only(text: str) -> str:
    return _KANA.sub("", text)


def cer_of(ref: Sequence[str], hyp: Sequence[str]) -> float:
    return edit_distance(ref, hyp) / max(len(ref), 1)


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    if not ref:
        return len(hyp)
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i]
        for j, hc in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1]


def compute_script_cers(
    ref: str,
    hyp: str,
    language: str = "zh",
    ref_spaced: str | None = None,
    hyp_spaced: str | None = None,
) -> dict[str, float]:
    """分别计算 full / cjk / latin / kana 的误差率（英文与拉丁词段按词级 WER 计分）。"""
    if language == "en":
        ref_words = ref.split()
        hyp_words = hyp.split()
        cers: dict[str, float] = {"full": cer_of(ref_words, hyp_words)}
        ref_lat_words = latin_words(ref_spaced if ref_spaced is not None else ref)
        hyp_lat_words = latin_words(hyp_spaced if hyp_spaced is not None else hyp)
        if ref_lat_words:
            cers["latin"] = cer_of(ref_lat_words, hyp_lat_words)
        return cers

    cers = {"full": cer_of(ref, hyp)}
    ref_cjk, hyp_cjk = cjk_only(ref), cjk_only(hyp)
    if ref_cjk:
        cers["cjk"] = cer_of(ref_cjk, hyp_cjk)
    ref_lat_words = latin_words(ref_spaced if ref_spaced is not None else ref)
    hyp_lat_words = latin_words(hyp_spaced if hyp_spaced is not None else hyp)
    if ref_lat_words:
        cers["latin"] = cer_of(ref_lat_words, hyp_lat_words)
    ref_kana, hyp_kana = kana_only(ref), kana_only(hyp)
    if ref_kana:
        cers["kana"] = cer_of(ref_kana, hyp_kana)
    return cers


def evaluate_candidates(
    candidates: list[str],
    hyp_raw: str,
    language: str = "zh",
    normalize_numbers: bool = False,
) -> dict:
    """对期望文本候选列表评分。

    每个候选按 full 误差率与所有激活脚本子集误差率的最大值门禁（避免混合语种中
    一个无错脚本掩盖另一脚本的回归）；多个 --accept 等价候选之间取最优。
    """
    hyp_spaced = _normalize_preserving_spaces(hyp_raw, language=language, normalize_numbers=normalize_numbers)
    hyp = hyp_spaced if language == "en" else _KEEP.sub("", hyp_spaced)
    best = None
    for cand in candidates:
        ref_spaced = _normalize_preserving_spaces(cand, language=language, normalize_numbers=normalize_numbers)
        ref = ref_spaced if language == "en" else _KEEP.sub("", ref_spaced)
        cers = compute_script_cers(ref, hyp, language=language, ref_spaced=ref_spaced, hyp_spaced=hyp_spaced)
        score = max(cers.values()) if cers else 1.0
        entry = {
            "expected": cand,
            "normalized_expected": ref,
            "normalized_asr": hyp,
            "cers": cers,
            "score": score,
            "metric": "WER" if language == "en" else "CER",
            "edit_distance": edit_distance(ref.split(), hyp.split()) if language == "en" else edit_distance(ref, hyp),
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
    ap.add_argument("--normalize_numbers", action="store_true",
                    help="把阿拉伯数字/百分比统一成对应语言读法后再计分")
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
    best = evaluate_candidates(
        candidates,
        hyp_raw,
        language=args.language,
        normalize_numbers=args.normalize_numbers,
    )

    ref = best["normalized_expected"]
    hyp = best["normalized_asr"]
    dist = best["edit_distance"]
    cer = best["score"]

    report = {
        "audio": args.audio,
        "sample_rate": sr,
        "samples": n,
        "duration_sec": round(duration, 3),
        "language": args.language,
        "metric": best["metric"],
        "normalize_numbers": args.normalize_numbers,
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
