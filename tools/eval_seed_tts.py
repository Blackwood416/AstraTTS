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
import difflib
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
    r"\b(?:january|february|march|april|june|july|august|september|october|november|december|"
    r"percent|dollars?|euros?|pounds?|zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"twenty|thirty|forty|fifty|hundred|thousand|million|billion)\b|"
    r"\bmay\s+\d{1,4}(?:st|nd|rd|th)?\b|"
    r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?may\b)",
    re.IGNORECASE,
)
_RE_QUOTES_OR_SPECIAL_PUNCT = re.compile(r"[“”‘’\"'`《》「」『』【】()（）\[\]—…:：;；/\\\-]")

# 常见中文同音字组（ASR 同音替换不应误判为多音字错误）
_ZH_HOMOPHONE_GROUPS = (
    frozenset("他她它牠"),
    frozenset("公工功攻宫"),
    frozenset("在再"),
    frozenset("做作"),
    frozenset("已以"),
    frozenset("像象"),
    frozenset("坐座"),
    frozenset("需须"),
    frozenset("帐账"),
    frozenset("密秘"),
    frozenset("园原元员圆"),
    frozenset("明名鸣"),
    frozenset("历厉励"),
    frozenset("带代"),
    frozenset("详祥"),
    frozenset("竞竟"),
    frozenset("即既"),
)
_ZH_HOMOPHONE_MAP: dict[str, set[str]] = {}
for _grp in _ZH_HOMOPHONE_GROUPS:
    for _ch in _grp:
        _ZH_HOMOPHONE_MAP.setdefault(_ch, set()).update(_grp)

ERROR_CATEGORIES = (
    "polyphone",
    "numbers_and_dates",
    "mixed_language",
    "punctuation",
    "acoustic_or_asr",
)

_ZH_DIGITS = "零一二三四五六七八九"
_ZH_SMALL_UNITS = ("", "十", "百", "千")
_ZH_LARGE_UNITS = ("", "万", "亿", "兆")

_ZH_PHONE_MOBILE_RE = re.compile(r"(?<!\d)(?:\+?86[-\s]?)?1[3-9]\d{9}(?!\d)")
_ZH_PHONE_THREE_PART_RE = re.compile(
    r"(?<!\d)(?:([48]00)-(\d{3,4})-(\d{3,4})|(\d{3,4})-(\d{4})-(\d{4}))(?!\d)"
)
_ZH_PHONE_LANDLINE_RE = re.compile(r"(?<!\d)(0\d{2,3})-(\d{7,8})(?!\d|\.\d)(?!\s*[%％])")
_ZH_DATE_ISO_RE = re.compile(r"(?<![\d.])(\d{4})([-/])(\d{1,2})\2(\d{1,2})(?!\d|\.\d)")
_ZH_YEAR_RE = re.compile(r"(?<!\d)(\d{4})(\s*年)")
_ZH_CODE_CUE_RE = re.compile(
    r"(拨打|致电|热线|号码|验证码|校验码|动态码|取件码|专线|尾号|电话)"
    r"([:：是为\s]*)(\d{3,})(?!\d|\.\d|,\d{3}|\s*[%％])"
)
_ZH_LONG_DIGITS_RE = re.compile(r"(?<!\d)(?<!\d\.)(?<!\d,)(\d{7,})(?!\d|\.\d|,\d{3})")

_EN_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_EN_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_EN_SCALES = ("", "thousand", "million", "billion", "trillion")

_EN_MONTH_PATTERN = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan\.?|feb\.?|mar\.?|apr\.?|jun\.?|jul\.?|aug\.?|sep\.?|sept\.?|oct\.?|nov\.?|dec\.?)"
)
_EN_YEAR_VALUE = r"(?:1[1-9]\d{2}|20\d{2})"
_EN_YEAR_RANGE_RE = re.compile(
    rf"\b(from|between)\s+({_EN_YEAR_VALUE})\s*(to|and|[-–—])\s*({_EN_YEAR_VALUE})(?![A-Za-z0-9]|\.\d)",
    re.IGNORECASE,
)
_EN_YEAR_CONTEXT_RE = re.compile(
    rf"(\b(?:(?:in|from|since|until|till|before|after|by|during|circa|year)\s+|"
    rf"{_EN_MONTH_PATTERN}(?:\s+\d{{1,2}}(?:st|nd|rd|th)?,?)?\s+))"
    rf"({_EN_YEAR_VALUE})(?![A-Za-z0-9]|\.\d)",
    re.IGNORECASE,
)
_EN_ORDINAL_RE = re.compile(
    r"(?<![A-Za-z0-9.])(\d{1,3}(?:,\d{3})+|\d+)(st|nd|rd|th)(?![A-Za-z0-9])",
    re.IGNORECASE,
)

_JA_DIGITS = "〇一二三四五六七八九"
_JA_SMALL_UNITS = ("", "十", "百", "千")
_JA_LARGE_UNITS = ("", "万", "億", "兆")


def remove_punctuation(text: str) -> str:
    return "".join(c for c in text if c not in _PUNCT)


def _int_to_zh(n: int) -> str:
    if n == 0:
        return "零"
    if n < 0:
        return "负" + _int_to_zh(-n)

    def _chunk_to_zh(chunk: int, is_highest: bool) -> str:
        parts: list[str] = []
        need_zero = False
        for idx in range(3, -1, -1):
            d = (chunk // (10 ** idx)) % 10
            if d == 0:
                if parts:
                    need_zero = True
                continue
            if need_zero:
                parts.append("零")
                need_zero = False
            if d == 1 and idx == 1 and is_highest and not parts:
                parts.append("十")
            else:
                parts.append(_ZH_DIGITS[d] + _ZH_SMALL_UNITS[idx])
        return "".join(parts)

    chunks: list[int] = []
    while n > 0:
        chunks.append(n % 10000)
        n //= 10000

    parts: list[str] = []
    need_zero = False
    for i in range(len(chunks) - 1, -1, -1):
        chunk = chunks[i]
        if chunk == 0:
            if parts:
                need_zero = True
            continue
        if need_zero or (parts and chunk < 1000):
            parts.append("零")
        need_zero = False
        is_highest = i == len(chunks) - 1
        unit = _ZH_LARGE_UNITS[i] if i < len(_ZH_LARGE_UNITS) else ""
        parts.append(_chunk_to_zh(chunk, is_highest=is_highest) + unit)
    return "".join(parts)


def _digits_to_zh(raw: str) -> str:
    return "".join(_ZH_DIGITS[int(ch)] for ch in raw if ch.isdigit())


def _number_str_to_zh(raw: str) -> str:
    raw = raw.strip().replace(",", "")
    if raw.startswith("-"):
        return "负" + _number_str_to_zh(raw[1:])
    if "." in raw:
        int_part, frac_part = raw.split(".", 1)
        int_zh = _int_to_zh(int(int_part)) if int_part else "零"
        frac_zh = "".join(_ZH_DIGITS[int(ch)] for ch in frac_part if ch.isdigit())
        return f"{int_zh}点{frac_zh}"
    return _int_to_zh(int(raw))


def _int_to_en(n: int) -> str:
    if n == 0:
        return "zero"
    if n < 0:
        return "minus " + _int_to_en(-n)

    def _chunk_to_en(chunk: int) -> str:
        words: list[str] = []
        hundreds, rem = divmod(chunk, 100)
        if hundreds:
            words.append(f"{_EN_ONES[hundreds]} hundred")
        if rem:
            if rem < 20:
                words.append(_EN_ONES[rem])
            else:
                tens, ones = divmod(rem, 10)
                words.append(_EN_TENS[tens] if ones == 0 else f"{_EN_TENS[tens]} {_EN_ONES[ones]}")
        return " ".join(words)

    groups: list[str] = []
    scale_idx = 0
    while n > 0:
        n, chunk = divmod(n, 1000)
        if chunk:
            chunk_str = _chunk_to_en(chunk)
            scale = _EN_SCALES[scale_idx] if scale_idx < len(_EN_SCALES) else ""
            groups.append(f"{chunk_str} {scale}".strip())
        scale_idx += 1
    return " ".join(reversed(groups))


def _number_str_to_en(raw: str) -> str:
    raw = raw.strip().replace(",", "")
    if raw.startswith("-"):
        return "minus " + _number_str_to_en(raw[1:])
    if "." in raw:
        int_part, frac_part = raw.split(".", 1)
        int_en = _int_to_en(int(int_part)) if int_part else "zero"
        frac_en = " ".join(_EN_ONES[int(ch)] for ch in frac_part if ch.isdigit())
        return f"{int_en} point {frac_en}".strip()
    return _int_to_en(int(raw))


def _expected_en_ordinal_suffix(n: int) -> str:
    mod100 = n % 100
    if 11 <= mod100 <= 13:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def _int_to_en_ordinal(n: int) -> str:
    word = _int_to_en(n)
    if word.endswith("twelve"):
        return word[:-2] + "fth"
    if 11 <= n % 100 <= 13:
        return word + "th"
    mod10 = n % 10
    if mod10 == 1:
        return word[:-3] + "first" if word.endswith("one") else word + "st"
    if mod10 == 2:
        return word[:-3] + "second" if word.endswith("two") else word + "nd"
    if mod10 == 3:
        return word[:-5] + "third" if word.endswith("three") else word + "rd"
    if word.endswith("y"):
        return word[:-1] + "ieth"
    if word.endswith("eight"):
        return word + "h"
    if word.endswith("five"):
        return word[:-2] + "fth"
    if word.endswith("nine"):
        return word[:-1] + "th"
    return word + "th"


def _year_to_en(year: int) -> str:
    """将 4 位英文年份转为口语读法，与 EnglishTextNormalizer.cs:ConvertNumberPositive 一致。"""
    if year == 2000:
        return "two thousand"
    if 2000 < year < 2010:
        return f"two thousand and {_int_to_en(year % 100)}"
    if 1100 <= year < 2100 and year % 100 != 0:
        hi, rem = divmod(year, 100)
        prefix = _int_to_en(hi)
        suffix = _int_to_en(rem)
        return f"{prefix} oh {suffix}" if rem < 10 else f"{prefix} {suffix}"
    return _int_to_en(year)


def normalize_en_numbers(text: str) -> str:
    """将英文文本中的阿拉伯数字、序数词、年份与百分号归一化为英文读法。"""
    def conv_pct(match: re.Match) -> str:
        prefix = "minus " if match.group(1) else ""
        return f" {prefix}{_number_str_to_en(match.group(2))} percent "

    def conv_year_range(match: re.Match) -> str:
        cue, y1, sep, y2 = match.group(1), int(match.group(2)), match.group(3), int(match.group(4))
        return f"{cue} {_year_to_en(y1)} {sep} {_year_to_en(y2)} "

    def conv_year(match: re.Match) -> str:
        return f"{match.group(1)}{_year_to_en(int(match.group(2)))} "

    def conv_ordinal(match: re.Match) -> str:
        num = int(match.group(1).replace(",", ""))
        suffix = match.group(2).lower()
        if suffix != _expected_en_ordinal_suffix(num):
            return match.group(0)
        return f" {_int_to_en_ordinal(num)} "

    def conv_num(match: re.Match) -> str:
        prefix = "minus " if match.group(1) else ""
        return f" {prefix}{_number_str_to_en(match.group(2))} "

    text = re.sub(r"((?<![A-Za-z0-9])-)?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*[%％]", conv_pct, text)
    text = _EN_YEAR_RANGE_RE.sub(conv_year_range, text)
    text = _EN_YEAR_CONTEXT_RE.sub(conv_year, text)
    text = _EN_ORDINAL_RE.sub(conv_ordinal, text)
    text = re.sub(r"((?<![A-Za-z0-9])-)?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)", conv_num, text)
    text = text.replace("%", " percent ").replace("％", " percent ")
    return text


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
    raw = raw.strip().replace(",", "")
    if raw.startswith("-"):
        return "マイナス" + _number_str_to_ja_kanji(raw[1:])
    if "." in raw:
        int_part, frac_part = raw.split(".", 1)
        int_kanji = _int_to_ja_kanji(int(int_part)) if int_part else "〇"
        frac_kanji = "".join(_JA_DIGITS[int(ch)] for ch in frac_part if ch.isdigit())
        return f"{int_kanji}点{frac_kanji}"
    return _int_to_ja_kanji(int(raw))


def normalize_ja_numbers(text: str) -> str:
    """将日语文本中的阿拉伯数字与百分号归一化为统一的汉字数字 + パーセント 形式。"""
    def conv_pct(match: re.Match) -> str:
        prefix = "マイナス" if match.group(1) else ""
        return prefix + _number_str_to_ja_kanji(match.group(2)) + "パーセント"

    def conv_num(match: re.Match) -> str:
        prefix = "マイナス" if match.group(1) else ""
        return prefix + _number_str_to_ja_kanji(match.group(2))

    text = re.sub(r"((?<![A-Za-z0-9])-)?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*[%％]", conv_pct, text)
    text = re.sub(r"((?<![A-Za-z0-9])-)?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)", conv_num, text)
    text = text.replace("%", "パーセント").replace("％", "パーセント")
    return text


def normalize_zh(text: str, normalize_numbers: bool) -> str:
    text = unicodedata.normalize("NFKC", text)
    try:
        import zhconv

        text = zhconv.convert(text, "zh-cn")
    except Exception:
        pass
    if normalize_numbers:
        text = normalize_arabic_numbers(text)
    text = remove_punctuation(text)
    text = re.sub(r"\s+", "", text)
    return text


def normalize_arabic_numbers(text: str) -> str:
    cn2an_mod = None
    try:
        import cn2an as cn2an_mod  # type: ignore[no-redef]
    except Exception:
        cn2an_mod = None

    def to_zh_num(num_str: str) -> str:
        clean = num_str.replace(",", "")
        if cn2an_mod is not None:
            try:
                return cn2an_mod.an2cn(clean)
            except Exception:
                pass
        return _number_str_to_zh(clean)

    def conv_date(match: re.Match) -> str:
        month = int(match.group(3))
        day = int(match.group(4))
        if not (1 <= month <= 12 and 1 <= day <= 31):
            return match.group(0)
        return f"{_digits_to_zh(match.group(1))}年{to_zh_num(str(month))}月{to_zh_num(str(day))}日"

    def conv_year(match: re.Match) -> str:
        return f"{_digits_to_zh(match.group(1))}{match.group(2)}"

    def conv_code_cue(match: re.Match) -> str:
        return f"{match.group(1)}{match.group(2)}{_digits_to_zh(match.group(3))}"

    def conv_long_digits(match: re.Match) -> str:
        start = match.start()
        if start >= 1 and text[start - 1] == "-":
            prev = text[start - 2] if start >= 2 else ""
            if not (prev.isascii() and prev.isalnum()):
                return match.group(0)
        return _digits_to_zh(match.group(1))

    def conv_pct(match: re.Match) -> str:
        prefix = "负" if match.group(1) else ""
        try:
            return f"{prefix}百分之{to_zh_num(match.group(2))}"
        except Exception:
            return match.group(0)

    def conv_num(match: re.Match) -> str:
        prefix = "负" if match.group(1) else ""
        try:
            return f"{prefix}{to_zh_num(match.group(2))}"
        except Exception:
            return match.group(0)

    # 1. 显式电话号码与三段式/区号热线：逐位读，避免被日期或基数词规则拆散
    text = _ZH_PHONE_MOBILE_RE.sub(lambda m: _digits_to_zh(m.group(0)), text)
    text = _ZH_PHONE_THREE_PART_RE.sub(lambda m: _digits_to_zh(m.group(0)), text)
    text = _ZH_PHONE_LANDLINE_RE.sub(lambda m: _digits_to_zh(m.group(0)), text)

    # 2. 中文年份与 YYYY-MM-DD / YYYY/MM/DD 日期：年份逐位读，月/日按基数词
    text = _ZH_DATE_ISO_RE.sub(conv_date, text)
    text = _ZH_YEAR_RE.sub(conv_year, text)

    # 3. 显式呼号/编码提示词后的热线号与验证码：逐位读
    text = _ZH_CODE_CUE_RE.sub(conv_code_cue, text)

    # 4. 百分比（先于 7 位以上长数字规则）
    text = re.sub(r"((?<![A-Za-z0-9])-)?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*[%％]", conv_pct, text)

    # 5. 7 位及以上无分隔长数字（订单号/编号等）：逐位读（保留小数与千分位数字）
    text = _ZH_LONG_DIGITS_RE.sub(conv_long_digits, text)

    # 6. 剩余基数词与小数
    text = re.sub(r"((?<![A-Za-z0-9])-)?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)", conv_num, text)
    return text


def normalize_en(text: str, normalize_numbers: bool = False) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    if normalize_numbers:
        text = normalize_en_numbers(text)
    text = re.sub(r"[-–—]", " ", text)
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
    norm = normalize_en(text, normalize_numbers=normalize_numbers)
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


def _are_homophones(r: str, h: str) -> bool:
    if r == h:
        return True
    if h in _ZH_HOMOPHONE_MAP.get(r, ()):
        return True
    try:
        from pypinyin import Style, pinyin

        r_py = pinyin(r, style=Style.NORMAL, heteronym=True)[0]
        h_py = pinyin(h, style=Style.NORMAL, heteronym=True)[0]
        # 若两字共享无调拼音且参考字本身并非多音字，则属于同音字替换而非多音字误读
        if len(set(r_py)) == 1 and (set(r_py) & set(h_py)):
            return True
    except Exception:
        pass
    return False


def _punctuation_affects_edits(
    ref_raw: str,
    hyp_raw: str,
    ref_norm: str,
    hyp_norm: str,
    opcodes: list[tuple[str, int, int, int, int]],
) -> bool:
    if not (_RE_QUOTES_OR_SPECIAL_PUNCT.search(ref_raw) or _RE_QUOTES_OR_SPECIAL_PUNCT.search(hyp_raw)):
        return False

    # 1. 仅由标点/空白差异导致的词边界合并或拆分（例如 well-known vs wellknown）
    if ref_norm != hyp_norm and re.sub(r"\s+", "", ref_norm) == re.sub(r"\s+", "", hyp_norm):
        return True

    # 2. 将 ref_norm 的字符索引映射回 NFKC 后的 ref_raw，检查对齐误差区间是否紧邻或包裹特殊标点
    ref_nfkc = unicodedata.normalize("NFKC", ref_raw).lower()
    norm_to_raw: list[tuple[int, int]] = [(0, len(ref_nfkc))] * len(ref_norm)
    sm_raw = difflib.SequenceMatcher(None, ref_nfkc, ref_norm.lower(), autojunk=False)
    for tag, a1, a2, b1, b2 in sm_raw.get_opcodes():
        if tag == "equal":
            for offset in range(b2 - b1):
                pos = a1 + offset
                norm_to_raw[b1 + offset] = (pos, pos + 1)
        elif tag == "replace":
            for idx in range(b1, b2):
                norm_to_raw[idx] = (a1, a2)
        elif tag == "insert":
            for idx in range(b1, b2):
                norm_to_raw[idx] = (a1, a1)

    for tag, i1, i2, _j1, _j2 in opcodes:
        if tag == "equal":
            continue
        raw_lo = norm_to_raw[i1 - 1][1] if i1 > 0 and norm_to_raw else 0
        raw_hi = norm_to_raw[i2][0] if i2 < len(norm_to_raw) else len(ref_nfkc)
        if raw_lo > raw_hi:
            raw_lo, raw_hi = raw_hi, raw_lo
        if _RE_QUOTES_OR_SPECIAL_PUNCT.search(ref_nfkc[raw_lo:raw_hi]):
            return True

    return False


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
    opcodes = difflib.SequenceMatcher(None, ref_norm, hyp_norm, autojunk=False).get_opcodes()
    non_equal_ops = [op for op in opcodes if op[0] != "equal"]

    if _RE_NUM_DATE.search(ref_raw) or _RE_NUM_DATE.search(hyp_raw):
        categories.append("numbers_and_dates")

    if _has_mixed_scripts(ref_raw) or _has_mixed_scripts(hyp_raw):
        categories.append("mixed_language")

    if _punctuation_affects_edits(ref_raw, hyp_raw, ref_norm, hyp_norm, opcodes):
        categories.append("punctuation")

    # 多音字 / 汉字读音差异：中/日文经编辑对齐后全部为等长 CJK/假名替换（排除纯删/插与纯同音字替换）
    if language in ("zh", "ja") and non_equal_ops and all(
        tag == "replace" and (i2 - i1) == (j2 - j1)
        for tag, i1, i2, j1, j2 in non_equal_ops
    ):
        diff_chars = [
            (ref_norm[i1 + k], hyp_norm[j1 + k])
            for _tag, i1, i2, j1, _j2 in non_equal_ops
            for k in range(i2 - i1)
        ]
        if (
            diff_chars
            and all(
                (_RE_CJK.match(r) or _RE_KANA.match(r)) and (_RE_CJK.match(h) or _RE_KANA.match(h))
                for r, h in diff_chars
            )
            and any(not _are_homophones(r, h) for r, h in diff_chars)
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
