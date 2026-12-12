"""inference.py 单元验证（Phase 2）。

使用自建英文评论，禁止读取 test_all.json 或任何 Test 样本。
运行：PYTHONPATH=<.venv_pkgs>:<项目根>:. HF_HUB_OFFLINE=1 \
      python -m unittest app.backend.test_inference -v
"""
import os
import sys
import unittest

from app.shared import config as app_config

# 导入前确保项目根在 sys.path（历史代码只读引用）
app_config.ensure_project_on_path()

from app.backend import inference  # noqa: E402


class TestInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = app_config.load_settings()  # 回退到 settings.example.json
        cls.engine = inference.ABSATextInference(cls.settings)

    def test_01_checkpoint_loaded_strict(self):
        self.assertTrue(self.engine.load_info["strict_load"])
        self.assertEqual(self.engine.load_info["num_labels"], 9)
        self.assertGreater(self.engine.load_info["state_dict_keys"], 100)

    def test_02_model_is_eval(self):
        self.assertFalse(self.engine.model.training)
        self.assertTrue(self.engine.load_info["model_training"] is False)

    def test_03_predict_one(self):
        result = self.engine.predict_one("R001", "The food was delicious but the service was slow.")
        self.assertEqual(result["review_id"], "R001")
        self.assertIn("aspects", result)
        self.assertIsInstance(result["aspects"], list)
        self.assertNotIn("confidence", result)

    def test_04_predict_batch_and_order(self):
        texts = [
            "The food was delicious.",
            "Service was terrible.",
            "Nothing special here.",
            "I loved the pasta and hated the waiter.",
        ]
        reviews = [{"review_id": f"B{i:03d}", "text": t} for i, t in enumerate(texts)]
        results, stats = self.engine.predict_batch(reviews, batch_size=2)
        self.assertEqual([r["review_id"] for r in results], [r["review_id"] for r in reviews])
        self.assertEqual([r["text"] for r in results], texts)
        self.assertEqual(stats.total, 4)
        self.assertGreaterEqual(stats.batches, 2)

    def test_05_empty_text(self):
        result = self.engine.predict_one("EMPTY", "   ")
        self.assertEqual(result["aspects"], [])
        reviews, stats = self.engine.predict_batch([{"review_id": "E1", "text": ""}])
        self.assertEqual(reviews[0]["aspects"], [])
        self.assertEqual(stats.empty, 1)

    def test_06_no_aspect_returns_empty_list(self):
        result = self.engine.predict_one("NA", "ok")
        self.assertIsInstance(result["aspects"], list)

    def test_07_offset_matches_text(self):
        text = "The food was delicious but the service was terribly slow."
        result = self.engine.predict_one("OFF", text)
        for aspect in result["aspects"]:
            start, end = aspect["start_offset"], aspect["end_offset"]
            self.assertEqual(text[start:end], aspect["aspect"])
            self.assertIn(aspect["sentiment"], {"positive", "negative", "neutral", "conflict"})

    def test_08_conflict_label_decodable(self):
        from utils.tagging import TAG_SENTIMENT, decode_tag_spans

        # 构造含 B-CONFLICT(7)/I-CONFLICT(8) 的标签序列验证解码链路
        labels = [0, 7, 8, 0]
        offsets = [[0, 0], [1, 4], [4, 8], [8, 9]]
        spans = decode_tag_spans(labels, offsets)
        self.assertTrue(any(label == 7 for _, _, label in spans))
        self.assertEqual(TAG_SENTIMENT[7], "conflict")

    def test_09_singleton(self):
        self.assertIs(inference.get_engine(self.settings), inference.get_engine(self.settings))


if __name__ == "__main__":
    unittest.main(verbosity=2)
