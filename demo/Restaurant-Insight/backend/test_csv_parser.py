"""csv_parser.py 单元验证（Phase 2）。"""
import unittest
from pathlib import Path

from app.backend import csv_parser as cp


class TestCSVParser(unittest.TestCase):
    def test_01_normal_csv(self):
        raw = "review_id,text\nR001,The food was great\nR002,Service was slow\n".encode("utf-8")
        r = cp.parse_csv_bytes(raw)
        self.assertEqual(len(r.reviews), 2)
        self.assertEqual(r.reviews[0]["review_id"], "R001")
        self.assertEqual(r.text_column, "text")
        self.assertEqual(r.id_column, "review_id")

    def test_02_utf8_sig(self):
        raw = "\ufeffreview_id,text\nR1,Good food\n".encode("utf-8")
        r = cp.parse_csv_bytes(raw)
        self.assertEqual(len(r.reviews), 1)
        self.assertEqual(r.reviews[0]["text"], "Good food")

    def test_03_column_mapping(self):
        raw = "comment\nThe pasta was delicious\n".encode("utf-8")
        r = cp.parse_csv_bytes(raw)
        self.assertEqual(r.text_column, "comment")
        self.assertEqual(r.reviews[0]["review_id"], "R0001")

    def test_04_missing_text_column(self):
        raw = "id,score\n1,5\n".encode("utf-8")
        with self.assertRaises(cp.CSVParseError) as ctx:
            cp.parse_csv_bytes(raw)
        self.assertIn("文本列", str(ctx.exception))

    def test_05_empty_rows_skipped(self):
        raw = "review_id,text\nR1,Good\nR2,\nR3,   \nR4,Bad\n".encode("utf-8")
        r = cp.parse_csv_bytes(raw)
        self.assertEqual(len(r.reviews), 2)
        self.assertEqual(r.skipped_empty, 2)

    def test_06_preserves_original_text(self):
        text = "  The FOOD was  great!  "
        raw = f"review_id,text\nR1,\"{text}\"\n".encode("utf-8")
        r = cp.parse_csv_bytes(raw)
        self.assertEqual(r.reviews[0]["text"], text)

    def test_07_length_limit(self):
        raw = f"review_id,text\nR1,{'x' * 5000}\n".encode("utf-8")
        r = cp.parse_csv_bytes(raw, max_text_length=100)
        self.assertEqual(len(r.reviews), 0)
        self.assertEqual(r.skipped_long, 1)

    def test_08_safe_batch_id(self):
        self.assertEqual(cp.safe_batch_id("batch_001"), "batch_001")
        for bad in ("../etc", "a/b", "..", ""):
            with self.assertRaises(cp.CSVParseError):
                cp.safe_batch_id(bad)

    def test_09_safe_upload_path(self):
        target = cp.safe_upload_path("/tmp/uploads", "../../etc/passwd")
        self.assertEqual(target.name, "passwd.csv")
        self.assertEqual(target.parent, Path("/tmp/uploads").resolve())

    def test_10_empty_file(self):
        with self.assertRaises(cp.CSVParseError):
            cp.parse_csv_bytes(b"")


if __name__ == "__main__":
    unittest.main(verbosity=2)
