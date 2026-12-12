"""Restaurant Insight 统一结果 schema（Phase 2）。

只定义纯数据结构与序列化，不含模型逻辑、不含 confidence 字段。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

SENTIMENTS = ("positive", "negative", "neutral", "conflict")


@dataclass
class AspectResult:
    aspect: str
    sentiment: str
    start_offset: int
    end_offset: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ReviewResult:
    review_id: str
    text: str
    aspects: List[AspectResult] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReviewResult":
        aspects = [AspectResult(**a) for a in data.get("aspects", [])]
        return cls(
            review_id=str(data.get("review_id", "")),
            text=str(data.get("text", "")),
            aspects=aspects,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "review_id": self.review_id,
            "text": self.text,
            "aspects": [a.to_dict() for a in self.aspects],
        }


def validate_review_dict(data: Dict[str, Any]) -> None:
    """校验推理结果结构：offset 必须与 aspect 一致，sentiment 必须在四类中。"""
    text = str(data.get("text", ""))
    for item in data.get("aspects", []):
        start, end = int(item["start_offset"]), int(item["end_offset"])
        if text[start:end] != item["aspect"]:
            raise ValueError(f"offset 与 aspect 不一致: {item}")
        if item["sentiment"] not in SENTIMENTS:
            raise ValueError(f"未知 sentiment: {item['sentiment']}")
        if "confidence" in item:
            raise ValueError("禁止输出 confidence 字段（模型无经认证的置信度）")
