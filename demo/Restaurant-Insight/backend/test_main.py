"""main.py FastAPI 接口端到端验证（Phase 2）。

不安装 httpx（不在允许依赖内）；直接调用路由函数验证真实流程。
使用自建英文评论，禁止读取 test_all.json。
"""
import asyncio
import io
import unittest

from fastapi import UploadFile

from app.backend import main as api
from app.backend.inference import get_engine


def make_upload(filename: str, content: bytes) -> UploadFile:
    spool = io.BytesIO(content)
    return UploadFile(filename=filename, file=spool)


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        get_engine()  # 触发一次模型加载

    def test_01_health(self):
        result = api.health()
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["model_loaded"])
        self.assertEqual(result["checkpoint"]["num_labels"], 9)
        self.assertTrue(result["checkpoint"]["strict_load"])

    def test_02_analyze_inline(self):
        req = api.AnalyzeRequest(reviews=[
            {"review_id": "A1", "text": "The food was delicious."},
            {"review_id": "A2", "text": "Service was terrible."},
        ])
        result = api.analyze(req)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["count"], 2)
        self.assertGreater(result["inference_stats"]["batches"], 0)

    def test_03_upload_csv(self):
        raw = "review_id,text\nC1,Great food and slow service\nC2,The steak was wonderful\n".encode("utf-8")
        up = make_upload("reviews.csv", raw)
        result = asyncio.run(api.upload_csv(up))
        self.assertEqual(result["status"], "pending")
        self.assertEqual(result["parsed"]["parsed"], 2)
        self.assertTrue(result["batch_id"].startswith("csv_"))
        self._batch = result["batch_id"]
        # 供后续测试使用（按字母序，03 在 04 之前）
        TestAPI.batch_id = result["batch_id"]

    def test_04_analyze_csv_and_jobs(self):
        batch_id = getattr(TestAPI, "batch_id", None)
        self.assertIsNotNone(batch_id)
        result = api.analyze_csv(batch_id)
        self.assertEqual(result["status"], "completed")
        job = api.get_job(batch_id)
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["total"], 2)

    def test_05_stats(self):
        result = api.get_stats(TestAPI.batch_id)
        s = result["stats"]
        self.assertEqual(s["basic"]["total_reviews"], 2)
        self.assertIn("sentiments", s)
        self.assertIn("top_aspects", s)
        self.assertTrue(any("规则近似" in note for note in s["notes"]))

    def test_06_reviews_filter(self):
        result = api.get_reviews(TestAPI.batch_id, sentiment="negative")
        self.assertIsInstance(result["reviews"], list)
        for row in result["reviews"]:
            for aspect in row["aspects"]:
                self.assertEqual(aspect["sentiment"], "negative")
        result2 = api.get_reviews(TestAPI.batch_id, aspect="steak")
        self.assertIsInstance(result2["reviews"], list)

    def test_07_export_csv(self):
        result = api.export_report(TestAPI.batch_id)
        self.assertEqual(result["format"], "csv")
        self.assertIn("review_id", result["content"])
        self.assertIn("aspect", result["content"])
        self.assertIn("approx_category", result["content"])

    def test_08_job_not_found(self):
        from fastapi import HTTPException
        with self.assertRaises(HTTPException):
            api.get_job("nonexistent_batch")


if __name__ == "__main__":
    unittest.main(verbosity=2)
