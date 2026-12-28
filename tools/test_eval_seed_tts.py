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
