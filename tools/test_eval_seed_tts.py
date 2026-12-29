#!/usr/bin/env python3
"""Offline unit tests for tools/eval_seed_tts.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import eval_seed_tts as E  # noqa: E402


class TestEvalSeedTtsNormalization(unittest.TestCase):
    def test_normalize_zh_percentages_and_decimals_survive_punctuation_strip(self) -> None:
        self.assertEqual(E.normalize_zh("便宜了20%", True), "便宜了百分之二十")
        self.assertEqual(E.normalize_zh("3.14", True), "三点一四")
        self.assertEqual(E.normalize_zh("增长了3.5%，达到100%！", True), "增长了百分之三点五达到百分之一百")
        self.assertEqual(E.normalize_zh("下降-5%", True), "下降负百分之五")
        self.assertEqual(E.normalize_zh("共10,001元", True), "共一万零一元")

    def test_normalize_zh_without_number_normalization(self) -> None:
        self.assertEqual(E.normalize_zh("便宜了20%！", False), "便宜了20")

    def test_normalize_en_preserves_word_boundaries_for_hyphens(self) -> None:
        self.assertEqual(E.normalize_en("well-known"), "well known")
        self.assertEqual(E.normalize_en("state-of-the-art model"), "state of the art model")
        self.assertEqual(E.normalize_en("don't stop"), "don't stop")

    def test_normalize_en_numbers_and_percentages(self) -> None:
        self.assertEqual(
            E.normalize_en("Save 20% on 3.14 items!", normalize_numbers=True),
            "save twenty percent on three point one four items",
        )
        norm, units, metric = E.normalize_text("20% off, $1,024", "en", normalize_numbers=True)
        self.assertEqual(metric, "WER")
        self.assertEqual(norm, "twenty percent off one thousand twenty four")
        self.assertEqual(units, ["twenty", "percent", "off", "one", "thousand", "twenty", "four"])

    def test_normalize_ja_numbers_and_percentages(self) -> None:
        self.assertEqual(E.normalize_ja("20%引きで3.14円。", True), "二十パーセント引きで三点一四円")
        self.assertEqual(E.normalize_ja("サーバー", True), "サーバー")

    def test_normalize_zh_years_and_dates(self) -> None:
        ref = E.normalize_zh("2024年发布", True)
        hyp = E.normalize_zh("二零二四年发布", True)
        self.assertEqual(ref, "二零二四年发布")
        self.assertEqual(E.edit_distance(list(ref), list(hyp)), 0)

        self.assertEqual(E.normalize_zh("2024年10月1日", True), "二零二四年十月一日")
        self.assertEqual(E.normalize_zh("请于2024-10-01出发", True), "请于二零二四年十月一日出发")
        self.assertEqual(E.normalize_zh("日期2024/05/09", True), "日期二零二四年五月九日")
        # Invalid month/day is not treated as a date
        self.assertNotIn("十三月", E.normalize_zh("2024-13-40", True))

    def test_normalize_zh_phones_hotlines_and_long_digit_codes(self) -> None:
        ref = E.normalize_zh("拨打10086", True)
        hyp = E.normalize_zh("拨打一零零八六", True)
        self.assertEqual(ref, "拨打一零零八六")
        self.assertEqual(E.edit_distance(list(ref), list(hyp)), 0)

        self.assertEqual(E.normalize_zh("请致电95588", True), "请致电九五五八八")
        self.assertEqual(E.normalize_zh("客服热线：12345", True), "客服热线一二三四五")
        self.assertEqual(E.normalize_zh("号码为12306", True), "号码为一二三零六")
        self.assertEqual(E.normalize_zh("验证码：0421", True), "验证码零四二一")
        self.assertEqual(E.normalize_zh("手机13800138000", True), "手机一三八零零一三八零零零")
        self.assertEqual(E.normalize_zh("热线400-123-4567", True), "热线四零零一二三四五六七")
        self.assertEqual(E.normalize_zh("座机010-12345678", True), "座机零一零一二三四五六七八")
        self.assertEqual(E.normalize_zh("订单1234567已发货", True), "订单一二三四五六七已发货")

        # Regression guards: decimals, comma-grouped numbers, negatives, and bare cardinals remain cardinal
        self.assertEqual(E.normalize_zh("圆周率3.1415926", True), "圆周率三点一四一五九二六")
        self.assertEqual(E.normalize_zh("共1,000,000元", True), "共一百万元")
        self.assertEqual(E.normalize_zh("共2024个", True), "共二千零二十四个")
        self.assertEqual(E.normalize_zh("亏损-1234567元", True), "亏损负一百二十三万四千五百六十七元")

    def test_normalize_en_ordinals_and_invalid_suffix_guards(self) -> None:
        self.assertEqual(E.normalize_en("1st place", True), "first place")
        self.assertEqual(E.normalize_en("21st century", True), "twenty first century")
        self.assertEqual(E.normalize_en("2nd, 3rd, 4th, 5th", True), "second third fourth fifth")
        self.assertEqual(E.normalize_en("8th, 9th, 11th, 12th, 13th", True), "eighth ninth eleventh twelfth thirteenth")
        self.assertEqual(E.normalize_en("20th, 22nd, 23rd, 100th", True), "twentieth twenty second twenty third one hundredth")
        self.assertEqual(E.normalize_en("1ST PLACE", True), "first place")

        # Invalid ordinal suffixes must not be converted as ordinals
        self.assertNotEqual(E.normalize_en("1th", True), "first")
        self.assertNotEqual(E.normalize_en("2st", True), "second")
        self.assertNotEqual(E.normalize_en("3th", True), "third")
        self.assertNotEqual(E.normalize_en("11st", True), "eleventh")
        self.assertEqual(E.normalize_en("1th", True), "one th")
        self.assertEqual(E.normalize_en("2st", True), "two st")

    def test_normalize_en_spoken_years_and_cardinal_guards(self) -> None:
        self.assertEqual(E.normalize_en("in 2024", True), "in twenty twenty four")
        self.assertEqual(E.normalize_en("from 1999", True), "from nineteen ninety nine")
        self.assertEqual(E.normalize_en("since 2005", True), "since two thousand and five")
        self.assertEqual(E.normalize_en("until 2000", True), "until two thousand")
        self.assertEqual(E.normalize_en("before 1905", True), "before nineteen oh five")
        self.assertEqual(E.normalize_en("after 2010", True), "after twenty ten")
        self.assertEqual(E.normalize_en("by 2025", True), "by twenty twenty five")
        self.assertEqual(E.normalize_en("January 2024", True), "january twenty twenty four")
        self.assertEqual(E.normalize_en("May 1st, 2024", True), "may first twenty twenty four")
        self.assertEqual(E.normalize_en("from 2020 to 2024", True), "from twenty twenty to twenty twenty four")

        # Non-year 4-digit quantities must keep cardinal form
        self.assertEqual(E.normalize_en("$2024", True), "two thousand twenty four")
        self.assertEqual(E.normalize_en("2024 items", True), "two thousand twenty four items")
        self.assertEqual(E.normalize_en("in 2024.5", True), "in two thousand twenty four point five")

    def test_normalize_disabled_unchanged_for_new_patterns(self) -> None:
        self.assertEqual(E.normalize_zh("2024年拨打10086", False), "2024年拨打10086")
        self.assertEqual(E.normalize_en("1st place in 2024", False), "1st place in 2024")
        self.assertEqual(E.normalize_ja("2024年", False), "2024年")


class TestEvalSeedTtsErrorClassification(unittest.TestCase):
    def test_single_char_deletion_is_not_polyphone(self) -> None:
        ref_raw = "今天天气很好"
        hyp_raw = "今天气很好"
        ref_norm = E.normalize_zh(ref_raw, False)
        hyp_norm = E.normalize_zh(hyp_raw, False)
        dist = E.edit_distance(list(ref_norm), list(hyp_norm))
        cats = E.classify_error_categories(ref_raw, hyp_raw, ref_norm, hyp_norm, "zh", dist)
        self.assertNotIn("polyphone", cats)
        self.assertEqual(cats, ["acoustic_or_asr"])

    def test_homophone_substitution_is_not_polyphone(self) -> None:
        for ref_raw, hyp_raw in (("他来了", "她来了"), ("工本费", "公本费")):
            ref_norm = E.normalize_zh(ref_raw, False)
            hyp_norm = E.normalize_zh(hyp_raw, False)
            dist = E.edit_distance(list(ref_norm), list(hyp_norm))
            cats = E.classify_error_categories(ref_raw, hyp_raw, ref_norm, hyp_norm, "zh", dist)
            self.assertNotIn("polyphone", cats, msg=f"{ref_raw} vs {hyp_raw}")
            self.assertEqual(cats, ["acoustic_or_asr"])

    def test_true_polyphone_substitution_is_tagged(self) -> None:
        ref_raw = "银行"
        hyp_raw = "银航"
        ref_norm = E.normalize_zh(ref_raw, False)
        hyp_norm = E.normalize_zh(hyp_raw, False)
        dist = E.edit_distance(list(ref_norm), list(hyp_norm))
        cats = E.classify_error_categories(ref_raw, hyp_raw, ref_norm, hyp_norm, "zh", dist)
        self.assertIn("polyphone", cats)

    def test_english_modal_may_is_not_numbers_and_dates(self) -> None:
        ref_raw = "It may rain tomorrow."
        hyp_raw = "It might rain tomorrow."
        ref_norm = E.normalize_en(ref_raw)
        hyp_norm = E.normalize_en(hyp_raw)
        dist = E.edit_distance(ref_norm.split(), hyp_norm.split())
        cats = E.classify_error_categories(ref_raw, hyp_raw, ref_norm, hyp_norm, "en", dist)
        self.assertNotIn("numbers_and_dates", cats)
        self.assertEqual(cats, ["acoustic_or_asr"])

    def test_english_month_may_in_date_context_is_numbers_and_dates(self) -> None:
        for ref_raw, hyp_raw in (
            ("Meeting on May 5.", "Meeting on June 5."),
            ("Scheduled for 12th of May.", "Scheduled for 12th of June."),
        ):
            ref_norm = E.normalize_en(ref_raw)
            hyp_norm = E.normalize_en(hyp_raw)
            dist = E.edit_distance(ref_norm.split(), hyp_norm.split())
            cats = E.classify_error_categories(ref_raw, hyp_raw, ref_norm, hyp_norm, "en", dist)
            self.assertIn("numbers_and_dates", cats, msg=ref_raw)

    def test_punctuation_not_triggered_on_unrelated_error_with_brackets(self) -> None:
        ref_raw = "（说明）今天天气很好"
        hyp_raw = "（说明）今天天气很差"
        ref_norm = E.normalize_zh(ref_raw, False)
        hyp_norm = E.normalize_zh(hyp_raw, False)
        dist = E.edit_distance(list(ref_norm), list(hyp_norm))
        cats = E.classify_error_categories(ref_raw, hyp_raw, ref_norm, hyp_norm, "zh", dist)
        self.assertNotIn("punctuation", cats)

    def test_punctuation_triggered_when_edit_touches_brackets_or_token_boundary(self) -> None:
        # Bracketed span dropped
        ref_raw = "《三体》很好看"
        hyp_raw = "很好看"
        ref_norm = E.normalize_zh(ref_raw, False)
        hyp_norm = E.normalize_zh(hyp_raw, False)
        dist = E.edit_distance(list(ref_norm), list(hyp_norm))
        cats = E.classify_error_categories(ref_raw, hyp_raw, ref_norm, hyp_norm, "zh", dist)
        self.assertIn("punctuation", cats)

        # Hyphen token boundary fused in hypothesis
        ref_en = "well-known author"
        hyp_en = "wellknown author"
        ref_en_norm = E.normalize_en(ref_en)
        hyp_en_norm = E.normalize_en(hyp_en)
        dist_en = E.edit_distance(ref_en_norm.split(), hyp_en_norm.split())
        cats_en = E.classify_error_categories(ref_en, hyp_en, ref_en_norm, hyp_en_norm, "en", dist_en)
        self.assertIn("punctuation", cats_en)


class TestEvalSeedTtsCliOffline(unittest.TestCase):
    def test_main_offline_use_manifest_hyp_zh_and_en(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            zh_manifest = tmp_path / "zh.jsonl"
            zh_json = tmp_path / "zh_eval.json"
            zh_tsv = tmp_path / "zh_eval.tsv"
            zh_manifest.write_text(
                "\n".join([
                    json.dumps({"id": "zh_1", "text": "便宜了20%", "hyp": "便宜了百分之二十"}, ensure_ascii=False),
                    json.dumps({"id": "zh_2", "text": "圆周率是3.14", "hyp": "圆周率是三点一四"}, ensure_ascii=False),
                ]),
                encoding="utf-8",
            )
            rc = E.main([
                "--manifest", str(zh_manifest),
                "--language", "zh",
                "--normalize_numbers",
                "--use_manifest_hyp",
                "--json_out", str(zh_json),
                "--tsv_out", str(zh_tsv),
            ])
            self.assertEqual(rc, 0)
            report = json.loads(zh_json.read_text(encoding="utf-8"))
            self.assertEqual(report["metric"], "CER")
            self.assertEqual(report["weighted"], 0.0)
            self.assertEqual(report["exact"], 2)
            self.assertTrue(zh_tsv.exists())

            en_manifest = tmp_path / "en.jsonl"
            en_json = tmp_path / "en_eval.json"
            en_manifest.write_text(
                json.dumps({
                    "id": "en_1",
                    "text": "A well-known 20% discount",
                    "hyp": "a well known twenty percent discount",
                }),
                encoding="utf-8",
            )
            rc_en = E.main([
                "--manifest", str(en_manifest),
                "--language", "en",
                "--normalize_numbers",
                "--use_manifest_hyp",
                "--json_out", str(en_json),
            ])
            self.assertEqual(rc_en, 0)
            en_report = json.loads(en_json.read_text(encoding="utf-8"))
            self.assertEqual(en_report["metric"], "WER")
            self.assertEqual(en_report["weighted"], 0.0)
            self.assertEqual(en_report["exact"], 1)


if __name__ == "__main__":
    unittest.main()
