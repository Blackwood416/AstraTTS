#!/usr/bin/env python3
"""Offline unit tests for tools/verify_asr.py."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import verify_asr as V  # noqa: E402


class TestVerifyAsrMultilingual(unittest.TestCase):
    def test_japanese_kanji_not_altered_by_zhconv(self) -> None:
        calls: list[tuple[str, str]] = []
        fake_zhconv = types.ModuleType("zhconv")

        def _fake_convert(text: str, locale: str) -> str:
            calls.append((text, locale))
            # Simulate destructive simplified-Chinese conversion on Japanese Kanji
            return text.replace("図書館", "图书馆").replace("電話", "电话").replace("東京", "东京")

        fake_zhconv.convert = _fake_convert  # type: ignore[attr-defined]

        with mock.patch.dict(sys.modules, {"zhconv": fake_zhconv}):
            ja_norm = V.normalize("東京の図書館で電話します。", language="ja")
            self.assertEqual(ja_norm, "東京の図書館で電話します")
            self.assertEqual(calls, [], "zhconv must not be invoked in Japanese mode")

            zh_norm = V.normalize("東京圖書館電話", language="zh")
            self.assertEqual(len(calls), 1, "zhconv should still be invoked in Chinese mode")
            self.assertIn("东京", zh_norm)
            self.assertIn("电话", zh_norm)

    def test_english_uses_word_level_wer_not_spaceless_cer(self) -> None:
        # 1 out of 2 words differs -> WER = 0.5
        # (Spaceless char CER on "helloworld" vs "hellothere" would also be 0.5,
        # so use unequal-length word replacement: "cat sat" vs "cat slept":
        # WER = 1/2 = 0.5, whereas spaceless char CER on "catsat" vs "catslept" = 3/6 = 0.5 ->
        # use "a dog" vs "a elephant": WER = 1/2 = 0.5, char CER on "adog" vs "aelephant" = 8/4 = 2.0!)
        res = V.evaluate_candidates(["a dog"], "a elephant", language="en")
        self.assertEqual(res["metric"], "WER")
        self.assertAlmostEqual(res["cers"]["full"], 0.5)
        self.assertAlmostEqual(res["cers"]["latin"], 0.5)
        self.assertEqual(res["edit_distance"], 1)

        # Hyphenated word preserves word boundary
        res_hyph = V.evaluate_candidates(["well-known fact"], "well known fact", language="en")
        self.assertEqual(res_hyph["score"], 0.0)

    def test_mixed_language_latin_spans_use_word_level_wer(self) -> None:
        # In Chinese+English mixed text, Latin subset scores by word-level WER:
        # "a dog" vs "a elephant" -> 1/2 = 0.5 WER (not 8/4 = 2.0 char CER).
        res = V.evaluate_candidates(["这是 a dog 测试"], "这是 a elephant 测试", language="zh")
        self.assertAlmostEqual(res["cers"]["cjk"], 0.0)
        self.assertAlmostEqual(res["cers"]["latin"], 0.5)

    def test_normalize_numbers_zh_en_ja(self) -> None:
        # Chinese: 百分之二十 vs 20% -> 0.0 error
        res_zh = V.evaluate_candidates(["百分之二十"], "20%", language="zh", normalize_numbers=True)
        self.assertEqual(res_zh["score"], 0.0)

        res_zh_dec = V.evaluate_candidates(["三点一四"], "3.14", language="zh", normalize_numbers=True)
        self.assertEqual(res_zh_dec["score"], 0.0)

        # English: twenty percent vs 20% -> 0.0 error
        res_en = V.evaluate_candidates(["twenty percent"], "20%", language="en", normalize_numbers=True)
        self.assertEqual(res_en["score"], 0.0)

        # Japanese: 二十パーセント vs 20% -> 0.0 error
        res_ja = V.evaluate_candidates(["二十パーセント"], "20%", language="ja", normalize_numbers=True)
        self.assertEqual(res_ja["score"], 0.0)

        # Inherited context-aware rules: Chinese years/hotlines & English ordinals/years (mixed case)
        res_zh_year = V.evaluate_candidates(["二零二四年发布"], "2024年发布", language="zh", normalize_numbers=True)
        self.assertEqual(res_zh_year["score"], 0.0)

        res_zh_hotline = V.evaluate_candidates(["拨打一零零八六"], "拨打10086", language="zh", normalize_numbers=True)
        self.assertEqual(res_zh_hotline["score"], 0.0)

        res_en_ord = V.evaluate_candidates(["first place"], "1ST place", language="en", normalize_numbers=True)
        self.assertEqual(res_en_ord["score"], 0.0)

        res_en_year = V.evaluate_candidates(["in twenty twenty four"], "In 2024", language="en", normalize_numbers=True)
        self.assertEqual(res_en_year["score"], 0.0)

    def test_cli_main_offline_asr_text_and_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            json_out = Path(tmp) / "report.json"
            rc = V.main([
                "--text", "百分之二十",
                "--asr_text", "20%",
                "--language", "zh",
                "--normalize_numbers",
                "--max_cer", "0.0",
                "--json_out", str(json_out),
            ])
            self.assertEqual(rc, 0)
            report = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertEqual(report["cer"], 0.0)
            self.assertEqual(report["metric"], "CER")

            # Backward-compatible --accept and --max_cer failure
            rc_accept = V.main([
                "--text", "百分之五十",
                "--accept", "50%",
                "--asr_text", "50%",
                "--language", "zh",
                "--max_cer", "0.0",
            ])
            self.assertEqual(rc_accept, 0)

            rc_fail = V.main([
                "--text", "a dog",
                "--asr_text", "a elephant",
                "--language", "en",
                "--max_cer", "0.25",
            ])
            self.assertEqual(rc_fail, 1)


if __name__ == "__main__":
    unittest.main()
