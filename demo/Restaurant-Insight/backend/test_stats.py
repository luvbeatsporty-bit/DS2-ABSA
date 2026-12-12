"""schemas.py / stats.py 单元验证（Phase 2）。"""
import unittest

from app.backend import stats as st
from app.backend.schemas import ReviewResult, validate_review_dict


def _row(rid, text, aspects):
    return ReviewResult(rid, text, []).to_dict() | {"aspects": aspects}


def _a(aspect, sentiment):
    return {"aspect": aspect, "sentiment": sentiment, "start_offset": 0, "end_offset": len(aspect)}


class TestStats(unittest.TestCase):
    def test_01_basic_stats(self):
        rows = [
            _row("R1", "food", [_a("food", "positive")]),
            _row("R2", "service", [_a("service", "negative")]),
            _row("R3", "ok", []),
        ]
        s = st.compute_stats(rows)
        self.assertEqual(s["basic"]["total_reviews"], 3)
        self.assertEqual(s["basic"]["analyzed_reviews"], 2)
        self.assertEqual(s["basic"]["no_aspect_reviews"], 1)
        self.assertEqual(s["basic"]["total_aspects"], 2)

    def test_02_sentiment_stats(self):
        rows = [
            _row("R1", "a", [_a("food", "positive"), _a("staff", "positive")]),
            _row("R2", "b", [_a("service", "negative")]),
            _row("R3", "c", [_a("ambience", "neutral")]),
            _row("R4", "d", [_a("x", "conflict")]),
        ]
        s = st.compute_stats(rows)
        self.assertEqual(s["sentiments"]["positive"]["count"], 2)
        self.assertEqual(s["sentiments"]["negative"]["count"], 1)
        self.assertEqual(s["sentiments"]["neutral"]["count"], 1)
        self.assertEqual(s["sentiments"]["conflict"]["count"], 1)
        self.assertEqual(s["basic"]["total_aspects"], 5)
        self.assertEqual(s["sentiments"]["positive"]["ratio"], 0.4)  # 2/5

    def test_03_top_aspects_and_rule_mapping(self):
        rows = [
            _row("R1", "a", [_a("food", "positive"), _a("food", "negative")]),
            _row("R2", "b", [_a("service", "negative")]),
        ]
        s = st.compute_stats(rows)
        self.assertEqual(s["top_aspects"][0]["aspect"], "food")
        self.assertEqual(s["top_aspects"][0]["approx_category"], "food")
        self.assertEqual(s["top_aspects"][0]["category_source"], "rule_based_approx")
        self.assertIn("非训练好的标准方面分类", s["notes"][0])

    def test_04_top_negative_aspects(self):
        rows = [
            _row("R1", "a", [_a("service", "negative"), _a("service", "negative")]),
            _row("R2", "b", [_a("food", "positive")]),
        ]
        s = st.compute_stats(rows)
        self.assertEqual(s["top_negative_aspects"][0]["aspect"], "service")
        self.assertEqual(s["top_negative_aspects"][0]["negative_count"], 2)

    def test_05_filter_by_sentiment(self):
        rows = [
            _row("R1", "a", [_a("food", "positive")]),
            _row("R2", "b", [_a("service", "negative")]),
        ]
        out = st.filter_reviews(rows, sentiment="negative")
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["review_id"], "R2")

    def test_06_filter_by_aspect(self):
        rows = [
            _row("R1", "a", [_a("food", "positive")]),
            _row("R2", "b", [_a("service", "negative")]),
        ]
        out = st.filter_reviews(rows, aspect="serv")
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["review_id"], "R2")

    def test_07_schema_validation(self):
        good = _row("R1", "food is good", [{"aspect": "food", "sentiment": "positive",
                                            "start_offset": 0, "end_offset": 4}])
        validate_review_dict(good)
        bad = _row("R1", "food is good", [{"aspect": "food", "sentiment": "positive",
                                           "start_offset": 5, "end_offset": 9}])
        with self.assertRaises(ValueError):
            validate_review_dict(bad)
        with_conf = _row("R1", "food", [{"aspect": "food", "sentiment": "positive",
                                         "start_offset": 0, "end_offset": 4, "confidence": 0.9}])
        with self.assertRaises(ValueError):
            validate_review_dict(with_conf)


if __name__ == "__main__":
    unittest.main(verbosity=2)
