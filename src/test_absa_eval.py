"""absa_eval.py 评估模块单元测试。

覆盖任务要求的边界情况：
  - 漏检 aspect、多预测 aspect、位置正确但情感错误；
  - 同一方面重复预测（set 去重）；
  - gold 存在但 prediction 完全缺失的类别（含 conflict）；
  - aspect-only / joint / 三类 / 四类 Macro-F1 / conflict 单项；
  - 除零行为；以及 BIO 端到端解码路径。

运行：
  python -m unittest test_absa_eval -v
"""

import unittest

from absa_eval import (
    SENTIMENTS_3,
    SENTIMENTS_4,
    compute_metrics_from_pairs,
    evaluate_records,
    prf,
)


class PrfTest(unittest.TestCase):
    def test_normal_and_zero_division(self):
        self.assertAlmostEqual(prf(2, 1, 1)[0], 2 / 3)
        self.assertAlmostEqual(prf(2, 1, 1)[1], 2 / 3)
        self.assertAlmostEqual(prf(2, 1, 1)[2], 2 / 3)
        self.assertEqual(prf(0, 0, 0), (0.0, 0.0, 0.0))


class MetricsFromPairsTest(unittest.TestCase):
    def test_perfect_match(self):
        gold = {(0, 0, 4, "positive")}
        m = compute_metrics_from_pairs(gold, gold)
        self.assertEqual(m["aspect"]["tp"], 1)
        self.assertAlmostEqual(m["aspect"]["f1"], 1.0)
        self.assertAlmostEqual(m["joint"]["f1"], 1.0)
        self.assertAlmostEqual(m["macro_f1_3"], 1 / 3)
        self.assertAlmostEqual(m["macro_f1_4"], 1 / 4)
        self.assertEqual(m["sentiment_per_class"]["positive"]["support"], 1)

    def test_missing_aspect_is_fn(self):
        gold = {(0, 0, 4, "positive"), (0, 9, 13, "negative")}
        pred = {(0, 0, 4, "positive")}
        m = compute_metrics_from_pairs(gold, pred)
        self.assertEqual(m["aspect"]["tp"], 1)
        self.assertEqual(m["aspect"]["fn"], 1)
        self.assertAlmostEqual(m["aspect"]["recall"], 0.5)
        self.assertAlmostEqual(m["sentiment_per_class"]["negative"]["fn"], 1)

    def test_extra_prediction_is_fp(self):
        gold = {(0, 0, 4, "positive")}
        pred = {(0, 0, 4, "positive"), (0, 9, 13, "negative")}
        m = compute_metrics_from_pairs(gold, pred)
        self.assertEqual(m["aspect"]["tp"], 1)
        self.assertEqual(m["aspect"]["fp"], 1)
        self.assertAlmostEqual(m["aspect"]["precision"], 0.5)
        self.assertEqual(m["sentiment_per_class"]["negative"]["fp"], 1)

    def test_correct_span_wrong_sentiment(self):
        gold = {(0, 0, 4, "positive")}
        pred = {(0, 0, 4, "negative")}
        m = compute_metrics_from_pairs(gold, pred)
        # aspect-only 忽略情感 -> span 命中
        self.assertAlmostEqual(m["aspect"]["f1"], 1.0)
        # joint 严格 (span, sentiment) -> 完全不匹配
        self.assertEqual(m["joint"]["tp"], 0)
        self.assertAlmostEqual(m["joint"]["f1"], 0.0)
        # gold 类记 FN，pred 类记 FP
        self.assertEqual(m["sentiment_per_class"]["positive"]["fn"], 1)
        self.assertEqual(m["sentiment_per_class"]["negative"]["fp"], 1)

    def test_duplicate_prediction_deduplicated(self):
        gold = {(0, 0, 4, "positive")}
        # 同一 aspect 重复预测两次；函数内 set 化后只算一次
        pred_list = [(0, 0, 4, "positive"), (0, 0, 4, "positive")]
        m = compute_metrics_from_pairs(gold, pred_list)
        self.assertEqual(m["aspect"]["tp"], 1)
        self.assertEqual(m["aspect"]["fp"], 0)

    def test_gold_class_missing_in_prediction(self):
        gold = {(0, 0, 4, "conflict")}
        pred = set()
        m = compute_metrics_from_pairs(gold, pred)
        self.assertEqual(m["conflict"]["support"], 1)
        self.assertAlmostEqual(m["conflict"]["f1"], 0.0)
        self.assertEqual(m["aspect"]["fn"], 1)
        self.assertAlmostEqual(m["macro_f1_4"], 0.0)

    def test_conflict_absent_from_macro3(self):
        gold = {(0, 0, 4, "positive"), (0, 9, 13, "conflict")}
        pred = {(0, 0, 4, "positive")}  # 只漏 conflict
        m = compute_metrics_from_pairs(gold, pred)
        # 三类口径只看 pos/neg/neu：positive 完美 -> 1/3
        self.assertAlmostEqual(m["macro_f1_3"], 1 / 3)
        # 四类口径含 conflict(=0)：(1+0+0+0)/4
        self.assertAlmostEqual(m["macro_f1_4"], 0.25)
        self.assertEqual(m["conflict"]["support"], 1)

    def test_sentence_index_isolation(self):
        # 两个句子里相同字符跨度，不得串扰：只在句子 0 命中
        gold = {(0, 0, 4, "positive"), (1, 0, 4, "negative")}
        pred = {(0, 0, 4, "positive")}
        m = compute_metrics_from_pairs(gold, pred)
        self.assertEqual(m["aspect"]["tp"], 1)
        self.assertEqual(m["aspect"]["fp"], 0)
        self.assertEqual(m["aspect"]["fn"], 1)

    def test_empty(self):
        m = compute_metrics_from_pairs(set(), set())
        self.assertAlmostEqual(m["aspect"]["f1"], 0.0)
        self.assertAlmostEqual(m["joint"]["f1"], 0.0)
        self.assertAlmostEqual(m["macro_f1_3"], 0.0)
        self.assertAlmostEqual(m["macro_f1_4"], 0.0)
        for s in SENTIMENTS_4:
            self.assertEqual(m["sentiment_per_class"][s]["support"], 0)


class EvaluateRecordsTest(unittest.TestCase):
    def test_bio_end_to_end_single_and_multiword_conflict(self):
        # token0..2；B-POS(5) 单词；token1..2 多词 conflict: B-CONFLICT(7)+I-CONFLICT(8)
        offsets = [[0, 4], [5, 9], [10, 14]]
        record = {
            "ID": "X1",
            "sentence": "food was bad",
            "offsets": offsets,
            "labels": [5, 7, 8],
            "preds": [5, 7, 8],
        }
        m = evaluate_records([record])
        self.assertEqual(m["num_gold_pairs"], 2)
        self.assertAlmostEqual(m["aspect"]["f1"], 1.0)
        self.assertAlmostEqual(m["joint"]["f1"], 1.0)
        self.assertEqual(m["sentiment_per_class"]["conflict"]["support"], 1)
        self.assertEqual(m["sentiment_per_class"]["positive"]["support"], 1)

    def test_bio_wrong_sentiment_end_to_end(self):
        offsets = [[0, 4]]
        record = {
            "ID": "X2",
            "sentence": "food",
            "offsets": offsets,
            "labels": [5],       # gold positive
            "preds": [3],        # pred neutral
        }
        m = evaluate_records([record])
        self.assertAlmostEqual(m["aspect"]["f1"], 1.0)
        self.assertAlmostEqual(m["joint"]["f1"], 0.0)
        self.assertEqual(m["sentiment_per_class"]["positive"]["fn"], 1)
        self.assertEqual(m["sentiment_per_class"]["neutral"]["fp"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
