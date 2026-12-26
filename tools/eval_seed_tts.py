"""
AstraTTS Seed-TTS-Eval 内容评测脚本
===================================
读取 seed_eval 生成的 manifest.jsonl（id/text/wav），用 faster-whisper 转写音频并按
Seed-TTS-Eval 的口径计算 CER（中文）或 WER（英文），同时给出可选的数字归一化口径。

用法:
    python tools/eval_seed_tts.py --manifest test_outputs/seed_eval/v5_zh/manifest.jsonl \
        --language zh --model medium --json_out test_outputs/seed_eval/v5_zh/eval.json

说明:
- 官方 Seed-TTS-Eval 中文使用 Paraformer-zh、英文使用 Whisper-large-v3，且只做标点去除
  与繁简转换；本脚本使用本地 faster-whisper（默认 medium）作为可复现的替代 ASR。
- 目标文本中的阿拉伯数字/百分比在 `--normalize_numbers` 下会与 ASR 数字统一为中文读法，
  用于区分“G2P/朗读错误”与“ASR 数字写法差异”。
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

_PUNCT = set(_zh_punctuation + string.punctuation)
_PUNCT.discard("'")  # 与官方 run_wer.py 一致，保留英文撇号


def remove_punctuation(text: str) -> str:
    return "".join(c for c in text if c not in _PUNCT)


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
            if raw.endswith("%"):
                return "百分之" + cn2an.an2cn(raw[:-1])
            if raw.endswith("％"):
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
    ap.add_argument("--language", choices=["zh", "en"], default="zh")
    ap.add_argument("--model", default="medium", help="faster-whisper model (tiny/base/small/medium/large-v3)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compute_type", default="int8")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--normalize_numbers", action="store_true",
                    help="把阿拉伯数字/百分比统一成中文读法后再计算 CER")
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
    hyps = transcribe_all(items, args.model, args.language, args.device, args.compute_type)

    rows = []
    for item, hyp_raw in zip(items, hyps):
        ref_raw = item["text"]
        if args.language == "zh":
            ref = normalize_zh(ref_raw, args.normalize_numbers)
            hyp = normalize_zh(hyp_raw, args.normalize_numbers)
            ref_units, hyp_units = list(ref), list(hyp)
            metric = "CER"
        else:
            ref = normalize_en(ref_raw)
            hyp = normalize_en(hyp_raw)
            ref_units, hyp_units = ref.split(), hyp.split()
            metric = "WER"
        dist = edit_distance(ref_units, hyp_units)
        score = dist / max(len(ref_units), 1)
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
        })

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
    for r in worst[:5]:
        print(f"  [{r['score']:.3f}] {r['id']}")
        print(f"    ref: {r['ref_norm']}")
        print(f"    hyp: {r['hyp_norm']}")

    report = {
        "manifest": args.manifest,
        "language": args.language,
        "asr_model": args.model,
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
        "worst": worst,
        "items": rows,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.tsv_out:
        lines = ["id\tscore\tdistance\tref_units\tref_norm\thyp_norm"]
        for r in rows:
            lines.append(f"{r['id']}\t{r['score']}\t{r['distance']}\t{r['ref_units']}\t{r['ref_norm']}\t{r['hyp_norm']}")
        Path(args.tsv_out).write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
