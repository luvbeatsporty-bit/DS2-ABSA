"""TAG-BERT 完整 Res14 基线训练 - 独立 BIO 序列标注评估模块。

本模块只服务于新建的基线训练程序 train_tag_bert_res14.py，不改动
utils/evaluation.py（生成式文本模型口径）与 utils/tagging.py:tag_f1
（micro 联合 F1 口径）。

设计原则
--------
1. 所有指标基于 aspect 级严格匹配，不使用 token-level accuracy。
2. 复用已通过测试的 decode_tag_spans() 将 BIO 标签解码为
   (start, end, label_id) 字符跨度；再用 TAG_SENTIMENT 映射为情感。
3. 匹配单位为 (句子序号, 字符起点, 字符终点, 情感)；aspect-only
   指标忽略情感，仅用 (句子序号, 起点, 终点)。
4. 每个句子内对匹配单位去重成 set，避免同一 aspect 被重复预测时
   虚增 TP/FP（重复预测不计多次）。跨句子用句子序号隔离，避免不同
   句子中相同字符跨度相互串扰。
5. 情感 per-class 采用「aspect 身份匹配 + 情感一致」口径：
       TP_c = |gold_c ∩ pred_c|，FP_c = |pred_c - gold_c|，
       FN_c = |gold_c - pred_c|
   因此「位置正确但情感错误」会同时给 gold 类记 FN、给 pred 类记 FP。
6. 除零时 Precision/Recall/F1 一律返回 0.0（sklearn zero_division=0
   等价行为）；support=0 的类别仍参与 Macro 平均且 F1=0，保证
   「gold 存在但预测完全缺失的类别」会真实拉低 Macro-F1。

对外 API
--------
    metrics = evaluate_records(records)
    # records: List[dict]，每条至少含 "labels"(gold label id 列表)、
    #          "preds"(预测 label id 列表)、"offsets"(字符偏移列表)

底层可直接测试的纯函数：
    prf(tp, fp, fn)
    compute_metrics_from_pairs(gold_pairs, pred_pairs)
"""

from utils.tagging import TAG_SENTIMENT, decode_tag_spans

SENTIMENTS_4 = ("negative", "neutral", "positive", "conflict")
SENTIMENTS_3 = ("negative", "neutral", "positive")


def prf(tp, fp, fn):
    """由 TP/FP/FN 计算 (precision, recall, f1)；除零返回 0.0。"""
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return precision, recall, f1


def _to_pairs(labels, offsets, sid):
    """BIO label id 序列 -> set[(sid, start, end, sentiment)]。"""
    pairs = set()
    for start, end, label in decode_tag_spans(labels, offsets):
        sentiment = TAG_SENTIMENT[int(label)]
        pairs.add((sid, int(start), int(end), sentiment))
    return pairs


def compute_metrics_from_pairs(gold_pairs, pred_pairs):
    """从解码后的 pair 集合计算全部指标。

    gold_pairs / pred_pairs: set of (sid, start, end, sentiment)。
    """
    gold_pairs = set(gold_pairs)
    pred_pairs = set(pred_pairs)

    # ---- 1. Aspect-only Micro（忽略情感）----
    gold_aspects = {(sid, s, e) for sid, s, e, _ in gold_pairs}
    pred_aspects = {(sid, s, e) for sid, s, e, _ in pred_pairs}
    a_tp = len(gold_aspects & pred_aspects)
    a_fp = len(pred_aspects - gold_aspects)
    a_fn = len(gold_aspects - pred_aspects)
    a_p, a_r, a_f = prf(a_tp, a_fp, a_fn)

    # ---- 6. Joint Aspect-Sentiment Micro（严格 (span, sentiment)）----
    j_tp = len(gold_pairs & pred_pairs)
    j_fp = len(pred_pairs - gold_pairs)
    j_fn = len(gold_pairs - pred_pairs)
    j_p, j_r, j_f = prf(j_tp, j_fp, j_fn)

    # ---- 2/3/4/5. 情感 per-class ----
    per_class = {}
    for sentiment in SENTIMENTS_4:
        gold_c = {(sid, s, e) for sid, s, e, sent in gold_pairs if sent == sentiment}
        pred_c = {(sid, s, e) for sid, s, e, sent in pred_pairs if sent == sentiment}
        tp = len(gold_c & pred_c)
        fp = len(pred_c - gold_c)
        fn = len(gold_c - pred_c)
        p, r, f = prf(tp, fp, fn)
        per_class[sentiment] = {
            "precision": p,
            "recall": r,
            "f1": f,
            "support": len(gold_c),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    macro3 = sum(per_class[s]["f1"] for s in SENTIMENTS_3) / len(SENTIMENTS_3)
    macro4 = sum(per_class[s]["f1"] for s in SENTIMENTS_4) / len(SENTIMENTS_4)

    return {
        "aspect": {
            "precision": a_p,
            "recall": a_r,
            "f1": a_f,
            "tp": a_tp,
            "fp": a_fp,
            "fn": a_fn,
        },
        "joint": {
            "precision": j_p,
            "recall": j_r,
            "f1": j_f,
            "tp": j_tp,
            "fp": j_fp,
            "fn": j_fn,
        },
        "sentiment_per_class": per_class,
        "macro_f1_3": macro3,
        "macro_f1_4": macro4,
        "conflict": dict(per_class["conflict"]),
        "num_gold_pairs": len(gold_pairs),
        "num_pred_pairs": len(pred_pairs),
    }


def evaluate_records(records):
    """对一批记录计算指标。

    records 中每条需含 "labels" / "preds" / "offsets"；可选 "ID" 仅作记录。
    labels/preds 是 BIO label id 列表，offsets 是字符偏移列表。
    """
    gold_pairs, pred_pairs = set(), set()
    for sid, record in enumerate(records):
        offsets = record["offsets"]
        gold_pairs |= _to_pairs(record["labels"], offsets, sid)
        pred_pairs |= _to_pairs(record["preds"], offsets, sid)
    return compute_metrics_from_pairs(gold_pairs, pred_pairs)
