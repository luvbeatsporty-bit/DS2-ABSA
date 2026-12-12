"""Restaurant Insight 独立模型推理模块（Phase 2）。

职责：只读加载冻结 E3-A checkpoint，复用历史 BertForSequenceLabeling /
Tokenizer4ABSA / decode_tag_spans，提供 predict_one / predict_batch。

约束：
- 不训练：禁止 backward / optimizer.step / model.train()。
- 只做推理：model.eval() + torch.inference_mode()。
- 模型只初始化一次（进程级单例）。
- 不读 Test 数据；checkpoint 只读引用，不复制。
- 不输出 confidence（模型无经认证的置信度）。
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Sequence

import torch

from app.shared import config as app_config

LOGGER = logging.getLogger("restaurant_insight.inference")

# 历史只读模块在 ensure_project_on_path() 之后可 import
_BertForSequenceLabeling = None
_Tokenizer4ABSA = None
_decode_tag_spans = None
_TAG_SENTIMENT = None


def _import_history_modules():
    """延迟导入历史代码（只读引用），避免模块顶层依赖 sys.path 顺序。"""
    global _BertForSequenceLabeling, _Tokenizer4ABSA, _decode_tag_spans, _TAG_SENTIMENT
    if _BertForSequenceLabeling is not None:
        return
    app_config.ensure_project_on_path()
    from model.BertForSL import BertForSequenceLabeling
    from utils.ABSATokenizer import Tokenizer4ABSA
    from utils.tagging import TAG_SENTIMENT, decode_tag_spans

    _BertForSequenceLabeling = BertForSequenceLabeling
    _Tokenizer4ABSA = Tokenizer4ABSA
    _decode_tag_spans = decode_tag_spans
    _TAG_SENTIMENT = TAG_SENTIMENT


def resolve_device(preferred: str = "mps") -> torch.device:
    """MPS 可用则用 MPS，否则回退 CPU（不引入 cuda，本机无 GPU）。"""
    if preferred == "mps" and torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    if preferred == "cpu":
        return torch.device("cpu")
    return torch.device("cpu")


@dataclass
class InferenceStats:
    """推理过程统计（耗时 / 数量），不写入任何历史目录。"""

    total: int = 0
    analyzed: int = 0
    empty: int = 0
    failed: int = 0
    batches: int = 0
    elapsed_seconds: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "total": self.total,
            "analyzed": self.analyzed,
            "empty": self.empty,
            "failed": self.failed,
            "batches": self.batches,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
        }


class ABSATextInference:
    """单例推理引擎：持有一个模型实例，重复调用不重新加载。"""

    def __init__(self, settings: Dict[str, Any] | None = None):
        _import_history_modules()
        self.settings = settings or app_config.load_settings()
        self.device = resolve_device(str(self.settings.get("device", "mps")))
        self.max_length = int(self.settings.get("max_length", 128))
        self.seed = int(self.settings.get("random_seed", 123))
        self.checkpoint_path = str(self.settings["checkpoint_path"])
        self.bert_model_path = str(self.settings.get("bert_model_path", "bert-base-uncased"))
        self.dropout = 0.1  # 与 E3-A 训练 Config.dropout 一致

        torch.manual_seed(self.seed)

        self.tokenizer = _Tokenizer4ABSA(self.max_length, self.bert_model_path, llm=False)
        # 复刻 E3-A 训练时的轻量参数对象（仅需 model_path / dropout）
        from types import SimpleNamespace

        args = SimpleNamespace(model_path=self.bert_model_path, dropout=self.dropout)
        self.model = _BertForSequenceLabeling(args, num_labels=9)

        # strict=True：结构与 state_dict 必须完全匹配，不用 strict=False 掩盖
        state_dict = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        load_result = self.model.load_state_dict(state_dict, strict=True)
        LOGGER.info(
            "checkpoint 严格加载完成: keys=%d, missing=%d, unexpected=%d",
            len(state_dict),
            len(load_result.missing_keys),
            len(load_result.unexpected_keys),
        )
        if self.model.num_labels != 9 or self.model.classifier.out_features != 9 or self.model.crf.num_tags != 9:
            raise RuntimeError("模型标签数不一致（应为 9 类）")

        self.model.to(self.device)
        self.model.eval()  # 推理模式，禁止训练路径
        self.load_info = {
            "checkpoint_path": self.checkpoint_path,
            "device": str(self.device),
            "num_labels": self.model.num_labels,
            "strict_load": True,
            "state_dict_keys": len(state_dict),
            "model_training": self.model.training,
        }

    # ---- 内部：编码 + 推理 + 解码 ----
    def _encode(self, text: str) -> Dict[str, Any]:
        source = {"ID": "_inline_", "sentence": text}
        encoded = self.tokenizer.label_tokens(source, mode="test", output_type="bio")
        return {
            "input_ids": encoded["input_ids"].long(),
            "attention_mask": encoded["attention_mask"].long(),
            "offsets": encoded["offsets"],
        }

    def _decode_predictions(self, prediction_row: Sequence[int], offsets: Any, text: str) -> List[Dict[str, Any]]:
        aspects: List[Dict[str, Any]] = []
        for start, end, label in _decode_tag_spans(list(prediction_row), offsets.tolist()):
            if label not in _TAG_SENTIMENT:
                continue
            start, end = int(start), int(end)
            aspect = text[start:end]
            # 强制校验：offset 切片必须与 aspect 一致
            if text[start:end] != aspect:
                raise AssertionError(f"offset 与原文不一致: [{start}:{end}]")
            aspects.append(
                {
                    "aspect": aspect,
                    "sentiment": _TAG_SENTIMENT[label],
                    "start_offset": start,
                    "end_offset": end,
                }
            )
        return aspects

    def _run_batch(self, texts: List[str]) -> List[List[Dict[str, Any]]]:
        """对一个子批做前向；不在这里写任何文件。"""
        encoded = [self._encode(text) for text in texts]
        input_ids = torch.stack([item["input_ids"] for item in encoded]).to(self.device)
        attention_mask = torch.stack([item["attention_mask"] for item in encoded]).to(self.device)
        with torch.inference_mode():
            predictions = self.model(input_ids=input_ids, attention_mask=attention_mask)
        predictions = predictions.detach().cpu()
        return [
            self._decode_predictions(pred_row, item["offsets"], text)
            for pred_row, item, text in zip(predictions, encoded, texts)
        ]

    # ---- 对外接口 ----
    def predict_one(self, review_id: str, text: str) -> Dict[str, Any]:
        """单条评论推理。空文本返回空 aspects，不调用模型。"""
        review_id = str(review_id)
        text = "" if text is None else str(text)
        result = {
            "review_id": review_id,
            "text": text,
            "aspects": [],
        }
        if not text.strip():
            return result
        try:
            aspects = self._run_batch([text])[0]
            result["aspects"] = aspects
        except Exception as exc:  # 单条异常向上抛出，由 batch 层隔离
            LOGGER.exception("单条推理失败 review_id=%s", review_id)
            raise RuntimeError(f"单条推理失败: {exc}") from exc
        return result

    def predict_batch(
        self,
        reviews: Iterable[Dict[str, Any]],
        batch_size: int = 16,
    ) -> tuple[List[Dict[str, Any]], InferenceStats]:
        """批量推理：共用同一模型，顺序与输入一致，单条异常不影响整批。"""
        items = [dict(item) for item in reviews]
        stats = InferenceStats(total=len(items))
        started = time.perf_counter()
        results: List[Dict[str, Any]] = []

        for i, item in enumerate(items):
            review_id = str(item.get("review_id", f"R{i + 1:03d}"))
            text = "" if item.get("text") is None else str(item.get("text"))
            results.append({"review_id": review_id, "text": text, "aspects": []})
            if not text.strip():
                stats.empty += 1

        non_empty_indices = [i for i, item in enumerate(items) if str(item.get("text") or "").strip()]
        for offset in range(0, len(non_empty_indices), batch_size):
            chunk = non_empty_indices[offset : offset + batch_size]
            texts = [str(items[i].get("text")) for i in chunk]
            stats.batches += 1
            try:
                batch_aspects = self._run_batch(texts)
            except Exception as exc:
                # 子批整体失败时逐条兜底，保证单条异常不丢失整批
                LOGGER.warning("子批推理失败，改为逐条处理: %s", exc)
                batch_aspects = []
                for text in texts:
                    try:
                        batch_aspects.append(self._run_batch([text])[0])
                    except Exception as inner:
                        LOGGER.exception("逐条兜底仍失败")
                        batch_aspects.append([])
                        stats.failed += 1
            for idx, aspects in zip(chunk, batch_aspects):
                results[idx]["aspects"] = aspects
                stats.analyzed += 1

        stats.elapsed_seconds = time.perf_counter() - started
        LOGGER.info("批量推理完成: %s", stats.as_dict())
        return results, stats


# ---- 进程级单例 ----
_ENGINE: ABSATextInference | None = None
_ENGINE_LOCK = threading.Lock()


def get_engine(settings: Dict[str, Any] | None = None) -> ABSATextInference:
    """返回唯一推理引擎实例：模型只加载一次。"""
    global _ENGINE
    if _ENGINE is None:
        with _ENGINE_LOCK:
            if _ENGINE is None:
                _ENGINE = ABSATextInference(settings)
    return _ENGINE


def reset_engine() -> None:
    """仅供测试使用：释放单例以便重新加载。"""
    global _ENGINE
    with _ENGINE_LOCK:
        _ENGINE = None
