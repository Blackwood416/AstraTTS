"""
AstraTTS Seed-TTS-Eval 内容评测脚本
===================================
读取 seed_eval 生成的 manifest.jsonl（id/text/wav），用 faster-whisper 转写音频并按
Seed-TTS-Eval 的口径计算 CER（中文/日文）或 WER（英文），同时提供数字归一化与误差分类统计。

用法:
    python tools/eval_seed_tts.py --manifest test_outputs/seed_eval/v5_zh/manifest.jsonl \
        --language zh --model medium --json_out test_outputs/seed_eval/v5_zh/eval.json

说明:
- 官方 Seed-TTS-Eval 中文使用 Paraformer-zh、英文使用 Whisper-large-v3，且只做标点去除
  与繁简转换；本脚本使用本地 faster-whisper（默认 medium）作为可复现的替代 ASR。
- 目标文本中的阿拉伯数字/百分比在 `--normalize_numbers` 下会与 ASR 数字统一为对应语言读法，
  用于区分“G2P/朗读错误”与“ASR 数字写法差异”。
- 支持 `--language ja` 日语 CER 评测与误差归因统计（polyphone / numbers_and_dates /
  mixed_language / punctuation / acoustic_or_asr）。
"""

from __future__ import annotations

import argparse
import json
import re
import string
import sys
import unicodedata
from pathlib import Path

try:
    from zhon.hanzi import punctuation as _zh_punctuation
except Exception:  # pragma: no cover
    _zh_punctuation = "，。！？；：、（）【】《》“”‘’…—"

_JA_EXTRA_PUNCT = "「」『』・〜～【】〔〕〈〉《》　"
_PUNCT = set(_zh_punctuation + _JA_EXTRA_PUNCT + string.punctuation)
_PUNCT.discard("'")  # 与官方 run_wer.py 一致，保留英文撇号
_PUNCT.discard("ー")  # 保留日语片假名长音符 U+30FC

_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_KANA = re.compile(r"[\u3040-\u30ff]")
_RE_LATIN = re.compile(r"[A-Za-z]")
_RE_NUM_DATE = re.compile(
    r"(\d|[%％￥¥$€£℃℉]|"
    r"[零〇一二两三四五六七八九十百千万亿]+(?:年|月|日|号|点|分|秒|元|块|%|％|パーセント|円|時)|"
    r"百分之|千分之|"
    r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"percent|dollars?|euros?|pounds?|zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"twenty|thirty|forty|fifty|hundred|thousand|million|billion)\b)",
    re.IGNORECASE,
)
_RE_QUOTES_OR_SPECIAL_PUNCT = re.compile(r"[“”‘’\"'`《》「」『』【】()（）\[\]—…:：;；/\\\-]")

ERROR_CATEGORIES = (
    "polyphone",
    "numbers_and_dates",
    "mixed_language",
    "punctuation",
    "acoustic_or_asr",
)

_JA_DIGITS = "〇一二三四五六七八九"
_JA_SMALL_UNITS = ("", "十", "百", "千")
_JA_LARGE_UNITS = ("", "万", "億", "兆")


def remove_punctuation(text: str) -> str:
    return "".join(c for c in text if c not in _PUNCT)


def _int_to_ja_kanji(n: int) -> str:
    if n == 0:
        return "〇"
    if n < 0:
        return "マイナス" + _int_to_ja_kanji(-n)

    def _chunk_to_kanji(chunk: int) -> str:
        parts: list[str] = []
        for idx in range(3, -1, -1):
            d = (chunk // (10 ** idx)) % 10
            if d == 0:
                continue
            if d == 1 and idx > 0:
                parts.append(_JA_SMALL_UNITS[idx])
            else:
                parts.append(_JA_DIGITS[d] + _JA_SMALL_UNITS[idx])
        return "".join(parts)

    groups: list[str] = []
    unit_idx = 0
    while n > 0:
        chunk = n % 10000
        if chunk > 0:
            unit = _JA_LARGE_UNITS[unit_idx] if unit_idx < len(_JA_LARGE_UNITS) else ""
            groups.append(_chunk_to_kanji(chunk) + unit)
        n //= 10000
        unit_idx += 1
    return "".join(reversed(groups))


def _number_str_to_ja_kanji(raw: str) -> str:
    if "." in raw:
        int_part, frac_part = raw.split(".", 1)
        int_kanji = _int_to_ja_kanji(int(int_part)) if int_part else "〇"
        frac_kanji = "".join(_JA_DIGITS[int(ch)] for ch in frac_part if ch.isdigit())
        return f"{int_kanji}点{frac_kanji}"
    return _int_to_ja_kanji(int(raw))


def normalize_ja_numbers(text: str) -> str:
    """将日语文本中的阿拉伯数字与百分号归一化为统一的汉字数字 + パーセント 形式。"""
    def conv_pct(match: re.Match) -> str:
        return _number_str_to_ja_kanji(match.group(1)) + "パーセント"

    def conv_num(match: re.Match) -> str:
        return _number_str_to_ja_kanji(match.group(0))

    text = re.sub(r"(\d+(?:\.\d+)?)\s*[%％]", conv_pct, text)
    text = re.sub(r"\d+(?:\.\d+)?", conv_num, text)
    text = text.replace("%", "パーセント").replace("％", "パーセント")
    return text


def normalize_zh(text: str, normalize_numbers: bool) -> str:
    text = unicodedata.normalize("NFKC", text)
    try:
        import zhconv

        text = zhconv.convert(text, "zh-cn")
    except Exception:
        pass
    text = remove_punctuation(text)
    text = re.sub(r"\s+", "", text)
    if normalize_numbers:
        text = normalize_arabic_numbers(text)
    return text


def normalize_arabic_numbers(text: str) -> str:
    try:
        import cn2an
    except Exception:
        return text

    def conv(match: re.Match) -> str:
        raw = match.group(0)
        try:
            if raw.endswith("%") or raw.endswith("％"):
                return "百分之" + cn2an.an2cn(raw[:-1])
            return cn2an.an2cn(raw)
        except Exception:
            return raw

    text = re.sub(r"\d+(?:\.\d+)?[%％]", conv, text)
    text = re.sub(r"\d+(?:\.\d+)?", conv, text)
    return text


def normalize_en(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = remove_punctuation(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_ja(text: str, normalize_numbers: bool) -> str:
    text = unicodedata.normalize("NFKC", text)
    if normalize_numbers:
        text = normalize_ja_numbers(text)
    text = remove_punctuation(text)
    text = re.sub(r"\s+", "", text)
    text = text.lower()
    return text


def normalize_text(text: str, language: str, normalize_numbers: bool) -> tuple[str, list[str], str]:
    if language == "zh":
        norm = normalize_zh(text, normalize_numbers)
        return norm, list(norm), "CER"
    if language == "ja":
        norm = normalize_ja(text, normalize_numbers)
        return norm, list(norm), "CER"
    norm = normalize_en(text)
    return norm, norm.split(), "WER"


def edit_distance(a: list[str], b: list[str]) -> int:
    if not a:
        return len(b)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _has_mixed_scripts(text: str) -> bool:
    has_cjk = bool(_RE_CJK.search(text))
    has_kana = bool(_RE_KANA.search(text))
    has_latin = bool(_RE_LATIN.search(text))
    # CJK+Kana 是正常日语文本，不算跨语种混合；但含 Latin 与 CJK/Kana 即为混读
    return has_latin and (has_cjk or has_kana)


def classify_error_categories(
    ref_raw: str,
    hyp_raw: str,
    ref_norm: str,
    hyp_norm: str,
    language: str,
    distance: int,
) -> list[str]:
    """将非零误差样本归类到多音字/数字日期/混读/标点/声学或ASR差异。"""
    if distance == 0:
        return []

    categories: list[str] = []
    combined_raw = f"{ref_raw} {hyp_raw}"

    if _RE_NUM_DATE.search(ref_raw) or _RE_NUM_DATE.search(hyp_raw):
        categories.append("numbers_and_dates")

    if _has_mixed_scripts(ref_raw) or _has_mixed_scripts(hyp_raw):
        categories.append("mixed_language")

    if _RE_QUOTES_OR_SPECIAL_PUNCT.search(ref_raw):
        # 原文含引号/括号/特殊标点且出错时，记录标点相关风险
        ref_no_punct = remove_punctuation(unicodedata.normalize("NFKC", ref_raw))
        hyp_no_punct = remove_punctuation(unicodedata.normalize("NFKC", hyp_raw))
        if ref_no_punct != ref_raw or hyp_no_punct != hyp_raw:
            categories.append("punctuation")

    # 多音字 / 汉字读音差异：中/日文同长度（或近同长度）替换且差异集中在汉字或假名
    if language in ("zh", "ja") and abs(len(ref_norm) - len(hyp_norm)) <= 1:
        diff_chars = [
            (r, h) for r, h in zip(ref_norm, hyp_norm) if r != h
        ]
        if diff_chars and all(
            (_RE_CJK.match(r) or _RE_KANA.match(r)) and (_RE_CJK.match(h) or _RE_KANA.match(h))
            for r, h in diff_chars
        ):
            categories.append("polyphone")

    if not categories:
        categories.append("acoustic_or_asr")

    return categories


def evaluate_items(
    items: list[dict],
    hyps: list[str],
    language: str,
    normalize_numbers: bool,
) -> tuple[list[dict], dict[str, int]]:
    rows = []
    breakdown = {cat: 0 for cat in ERROR_CATEGORIES}
    for item, hyp_raw in zip(items, hyps):
        ref_raw = item["text"]
        ref, ref_units, metric = normalize_text(ref_raw, language, normalize_numbers)
        hyp, hyp_units, _ = normalize_text(hyp_raw, language, normalize_numbers)
        dist = edit_distance(ref_units, hyp_units)
        score = dist / max(len(ref_units), 1)
        categories = classify_error_categories(ref_raw, hyp_raw, ref, hyp, language, dist)
        for cat in categories:
            breakdown[cat] = breakdown.get(cat, 0) + 1
        rows.append({
            "id": item.get("id"),
            "wav": item.get("wav"),
            "ref_text": ref_raw,
            "hyp_text": hyp_raw,
            "ref_norm": ref,
            "hyp_norm": hyp,
            "distance": dist,
            "ref_units": len(ref_units),
            "score": round(score, 6),
            "metric": metric,
            "error_categories": categories,
        })
    return rows, breakdown


def transcribe_all(items: list[dict], model_size: str, language: str, device: str, compute_type: str) -> list[str]:
    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    out: list[str] = []
    for i, item in enumerate(items):
        segments, _ = model.transcribe(
            item["wav"],
            language=language,
            beam_size=5,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        out.append("".join(seg.text for seg in segments).strip())
        if (i + 1) % 10 == 0 or i + 1 == len(items):
            print(f"  ASR {i + 1}/{len(items)}", flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Seed-TTS-Eval style CER/WER evaluation for AstraTTS")
    ap.add_argument("--manifest", required=True, help="manifest.jsonl with id/text/wav")
    ap.add_argument("--language", choices=["zh", "en", "ja"], default="zh")
    ap.add_argument("--model", default="medium", help="faster-whisper model (tiny/base/small/medium/large-v3)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compute_type", default="int8")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--normalize_numbers", action="store_true",
                    help="把阿拉伯数字/百分比统一成对应语言读法后再计算 CER")
    ap.add_argument("--use_manifest_hyp", action="store_true",
                    help="直接使用 manifest 中已有的 hyp/asr_text 字段（跳过 Whisper 推理）")
    ap.add_argument("--json_out", default=None)
    ap.add_argument("--tsv_out", default=None)
    args = ap.parse_args(argv)

    items = [json.loads(line) for line in Path(args.manifest).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if args.limit > 0:
        items = items[: args.limit]
    if not items:
        print("manifest is empty", file=sys.stderr)
        return 2

    print(f"evaluating {len(items)} items language={args.language} model={args.model} "
          f"normalize_numbers={args.normalize_numbers}", flush=True)
    if args.use_manifest_hyp:
        hyps = [str(item.get("hyp", item.get("asr_text", ""))) for item in items]
    else:
        hyps = transcribe_all(items, args.model, args.language, args.device, args.compute_type)

    rows, error_breakdown = evaluate_items(items, hyps, args.language, args.normalize_numbers)

    scores = sorted(r["score"] for r in rows)
    n = len(scores)
    mean = sum(scores) / n
    median = scores[n // 2] if n % 2 == 1 else (scores[n // 2 - 1] + scores[n // 2]) / 2
    p90 = scores[min(n - 1, int(round(0.9 * (n - 1))))]
    total_dist = sum(r["distance"] for r in rows)
    total_units = sum(r["ref_units"] for r in rows)
    weighted = total_dist / max(total_units, 1)

    worst = sorted(rows, key=lambda r: r["score"], reverse=True)[:10]
    print(f"\n=== {args.language.upper()} {rows[0]['metric']} (n={n}) ===")
    print(f"mean={mean:.4f} median={median:.4f} p90={p90:.4f} weighted={weighted:.4f} "
          f"exact={(sum(1 for r in rows if r['distance'] == 0))}/{n}")
    print("error_breakdown: " + ", ".join(f"{k}={v}" for k, v in error_breakdown.items()))
    for r in worst[:5]:
        cats = ",".join(r["error_categories"]) if r["error_categories"] else "exact"
        print(f"  [{r['score']:.3f}] {r['id']} ({cats})")
        print(f"    ref: {r['ref_norm']}")
        print(f"    hyp: {r['hyp_norm']}")

    report = {
        "manifest": args.manifest,
        "language": args.language,
        "asr_model": "manifest" if args.use_manifest_hyp else args.model,
        "normalize_numbers": args.normalize_numbers,
        "count": n,
        "metric": rows[0]["metric"],
        "mean": round(mean, 6),
        "median": round(median, 6),
        "p90": round(p90, 6),
        "weighted": round(weighted, 6),
        "exact": sum(1 for r in rows if r["distance"] == 0),
        "total_distance": total_dist,
        "total_ref_units": total_units,
        "error_breakdown": error_breakdown,
        "worst": worst,
        "items": rows,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.tsv_out:
        lines = ["id\tscore\tdistance\tref_units\tcategories\tref_norm\thyp_norm"]
        for r in rows:
            cats = ",".join(r["error_categories"])
            lines.append(f"{r['id']}\t{r['score']}\t{r['distance']}\t{r['ref_units']}\t{cats}\t{r['ref_norm']}\t{r['hyp_norm']}")
        Path(args.tsv_out).write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
