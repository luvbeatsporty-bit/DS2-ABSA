"""Restaurant Insight CSV 解析（Phase 2）。

职责：安全读取用户上传的评论 CSV → [{review_id, text}]，保留原始文本，
记录跳过数量。上传文件只存 app/data/uploads/，不写研究工程。

约束：不读 Test 数据；不改写评论原文；限制文件/行/文本长度；防路径穿越。
"""
from __future__ import annotations

import csv
import io
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

LOGGER = logging.getLogger("restaurant_insight.csv_parser")

# 限制（合理默认值）
MAX_FILE_BYTES = 10 * 1024 * 1024      # 单文件 10 MB
MAX_ROWS = 20_000                      # 最多 2 万行
MAX_TEXT_LENGTH = 4000                 # 单条评论最大字符数
MAX_CELL_LENGTH = 8000                 # 单元格硬上限，防 CSV 炸弹

TEXT_COLUMN_CANDIDATES = ("text", "review", "comment", "content", "review_text", "body", "评论", "文本")
ID_COLUMN_CANDIDATES = ("review_id", "id", "reviewid", "评论id", "编号")

_SAFE_BATCH_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass
class ParseResult:
    reviews: List[Dict[str, str]] = field(default_factory=list)
    total_rows: int = 0
    skipped_empty: int = 0
    skipped_long: int = 0
    text_column: str = ""
    id_column: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "parsed": len(self.reviews),
            "skipped_empty": self.skipped_empty,
            "skipped_long": self.skipped_long,
            "text_column": self.text_column,
            "id_column": self.id_column,
        }


class CSVParseError(ValueError):
    """CSV 结构不满足要求时抛出，消息面向用户。"""


def safe_batch_id(raw: str) -> str:
    """生成/校验安全 batch_id：仅字母数字下划线连字符，杜绝路径穿越。"""
    candidate = str(raw).strip()
    if not _SAFE_BATCH_ID.match(candidate) or candidate in (".", ".."):
        raise CSVParseError("batch_id 非法：只允许字母、数字、下划线、连字符（≤64 字符）")
    return candidate


def safe_upload_path(upload_dir: str | os.PathLike, filename: str) -> Path:
    """把上传文件名清洗为只含basename的安全路径，限制在 upload_dir 内。"""
    base = Path(filename).name  # 丢弃任何目录成分，防 ../ 穿越
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._") or "upload.csv"
    if not base.lower().endswith(".csv"):
        base += ".csv"
    target = (Path(upload_dir) / base).resolve()
    root = Path(upload_dir).resolve()
    if root != target.parent:
        raise CSVParseError("上传路径越界")
    return target


def _decode(raw: bytes) -> str:
    """支持 UTF-8 与 UTF-8-SIG（BOM）。"""
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise CSVParseError("CSV 编码不支持：请保存为 UTF-8 或 UTF-8-SIG")


def _resolve_columns(header: List[str]) -> Tuple[str, str]:
    normalized = {name.strip().lower(): name for name in header if name is not None}
    text_col = ""
    for candidate in TEXT_COLUMN_CANDIDATES:
        if candidate in normalized:
            text_col = normalized[candidate]
            break
    if not text_col:
        raise CSVParseError(
            "无法识别文本列：请提供名为 text / review / comment / content 的列"
            f"（当前表头：{header}）"
        )
    id_col = ""
    for candidate in ID_COLUMN_CANDIDATES:
        if candidate in normalized:
            id_col = normalized[candidate]
            break
    return text_col, id_col


def parse_csv_bytes(
    raw: bytes,
    *,
    max_file_bytes: int = MAX_FILE_BYTES,
    max_rows: int = MAX_ROWS,
    max_text_length: int = MAX_TEXT_LENGTH,
) -> ParseResult:
    """从字节解析 CSV，返回评论列表与统计。原始文本不做改写。"""
    if not raw:
        raise CSVParseError("上传文件为空")
    if len(raw) > max_file_bytes:
        raise CSVParseError(f"文件过大：{len(raw)} 字节，上限 {max_file_bytes} 字节")

    text = _decode(raw)
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise CSVParseError("CSV 缺少表头")
    text_col, id_col = _resolve_columns(list(reader.fieldnames))

    result = ParseResult(text_column=text_col, id_column=id_col)
    for line_no, row in enumerate(reader, start=1):
        result.total_rows += 1
        if result.total_rows > max_rows:
            LOGGER.warning("行数超过上限 %d，截断", max_rows)
            break
        raw_text = row.get(text_col)
        if raw_text is None:
            raw_text = ""
        value = str(raw_text)
        if len(value) > MAX_CELL_LENGTH:
            result.skipped_long += 1
            continue
        if not value.strip():
            result.skipped_empty += 1
            continue
        if len(value) > max_text_length:
            result.skipped_long += 1
            continue
        raw_id = str(row.get(id_col, "")).strip() if id_col else ""
        review_id = raw_id or f"R{line_no:04d}"
        result.reviews.append({"review_id": review_id, "text": value})  # 原文保留
    return result


def parse_csv_file(path: str | os.PathLike, **kwargs) -> ParseResult:
    """从本地文件解析（测试/维护用）。生产上传走 parse_csv_bytes。"""
    target = Path(path)
    if not target.is_file():
        raise CSVParseError(f"文件不存在: {target}")
    with open(target, "rb") as handle:
        return parse_csv_bytes(handle.read(), **kwargs)
