"""Restaurant Insight 批次统计（Phase 2）。

统计全部基于真实模型输出。aspect 为自由文本，保留原样；近似映射只作
"规则归类"标注，不冒充训练好的标准分类体系。Conflict 不作高优先级预警。
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List

from app.backend.schemas import SENTIMENTS

# 独立近似映射规则（非模型能力，仅展示辅助；原始 aspect 始终保留）
APPROX_RULES: Dict[str, tuple] = {
    "food": ("food", "dish", "pasta", "steak", "pizza", "chicken", "beef", "fish",
             "burger", "sushi", "dessert", "cake", "soup", "menu", "taste", "meal"),
    "service": ("service", "staff", "waiter", "waitress", "server", "manager",
                "friendly", "slow", "rude", "attentive"),
    "ambience": ("ambience", "atmosphere", "environment", "decor", "noise",
                 "noisy", "clean", "seat", "music", "location"),
    "price": ("price", "cost", "expensive", "cheap", "value", "bill", "money"),
}


def approximate_category(aspect: str) -> str:
    """规则近似归类；返回 'other' 表示无法归类。必须标注为规则而非模型分类。"""
    value = aspect.strip().lower()
    for category, keywords in APPROX_RULES.items():
        if any(keyword in value for keyword in keywords):
            return category
    return "other"


def compute_stats(results: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """从推理结果列表计算基础/情感/方面统计。"""
    rows = list(results)
    total_reviews = len(rows)
    analyzed = sum(1 for row in rows if row.get("aspects"))
    no_aspect = total_reviews - analyzed

    sentiment_counter: Counter = Counter()
    aspect_counter: Counter = Counter()
    aspect_sentiments: Dict[str, Counter] = defaultdict(Counter)

    for row in rows:
        for aspect in row.get("aspects", []):
            sentiment = aspect.get("sentiment")
            term = aspect.get("aspect", "")
            if sentiment in SENTIMENTS:
                sentiment_counter[sentiment] += 1
            aspect_counter[term] += 1
            aspect_sentiments[term][sentiment] += 1

    total_aspects = sum(aspect_counter.values())

    def ratio(count: int) -> float:
        return round(count / total_aspects, 4) if total_aspects else 0.0

    sentiment_stats = {
        name: {"count": sentiment_counter[name], "ratio": ratio(sentiment_counter[name])}
        for name in SENTIMENTS
    }

    top_aspects = [
        {"aspect": term, "count": count,
         "approx_category": approximate_category(term),
         "category_source": "rule_based_approx"}
        for term, count in aspect_counter.most_common(20)
    ]

    aspect_distribution = [
        {
            "aspect": term,
            "count": count,
            "sentiments": {name: aspect_sentiments[term][name] for name in SENTIMENTS},
            "approx_category": approximate_category(term),
            "category_source": "rule_based_approx",
        }
        for term, count in aspect_counter.most_common(20)
    ]

    negative_aspects = [
        {"aspect": term, "negative_count": aspect_sentiments[term]["negative"]}
        for term in sorted(
            aspect_sentiments,
            key=lambda t: (-aspect_sentiments[t]["negative"], t),
        )
        if aspect_sentiments[term]["negative"] > 0
    ][:20]

    return {
        "basic": {
            "total_reviews": total_reviews,
            "analyzed_reviews": analyzed,
            "no_aspect_reviews": no_aspect,
            "total_aspects": total_aspects,
        },
        "sentiments": sentiment_stats,
        "top_aspects": top_aspects,
        "aspect_distribution": aspect_distribution,
        "top_negative_aspects": negative_aspects,
        "notes": [
            "aspect 为模型抽取的自由文本，非训练好的标准方面分类；approx_category 为规则近似，仅供参考。",
            "模型无经认证的置信度，结果不含 confidence 字段。",
            "Conflict 识别不可靠（E3-A Dev F1=0.0667），不得作为高优先级自动预警依据。",
        ],
    }


def filter_reviews(
    results: Iterable[Dict[str, Any]],
    sentiment: str | None = None,
    aspect: str | None = None,
) -> List[Dict[str, Any]]:
    """按 sentiment / aspect 筛选评论；aspect 子串匹配原始自由文本。"""
    output: List[Dict[str, Any]] = []
    for row in results:
        aspects = row.get("aspects", [])
        if sentiment:
            aspects = [a for a in aspects if a.get("sentiment") == sentiment]
            if not aspects:
                continue
        if aspect:
            needle = aspect.strip().lower()
            aspects = [a for a in aspects if needle in a.get("aspect", "").lower()]
            if not aspects:
                continue
        item = dict(row)
        item["aspects"] = aspects
        output.append(item)
    return output
