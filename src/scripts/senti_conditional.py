#!/usr/bin/env python
"""离线诊断 Table 5 的 Senti 口径：用 eval_table5.py 导出的 preds CSV 重算多种口径。

不重训、不改既有指标，只读 CSV：

  python scripts/senti_conditional.py logs/table5/preds/<stem>.csv

输出：
  full_3class_macro     gold 全量（未召回算错）——与 eval_table5.py 默认一致
  matched_3class_macro  只统计「aspect 边界被成功召回」的 gold（条件口径）
  matched_accuracy      被召回 aspect 的极性准确率
  matched_pair_f1       条件 pair F1（只在召回的 aspect 上算）
  senti_confusion       条件口径下的混淆矩阵
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils.evaluation import extract_spans_instruct, SENTI_CLASSES_3  # noqa: E402

FAMILIES = {
    "instructabsa": extract_spans_instruct,
}


def prf(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def parse_pairs(text, extractor, sent):
    if not isinstance(text, str):
        return []
    return list(dict.fromkeys(tuple(p) for p in extractor(None, text, sent=sent)))


def conditional_scores(frame, family="instructabsa"):
    """Return conditional (matched-aspect-only) sentiment diagnostics for a preds frame."""
    frame = frame.copy()
    frame["labels"] = frame["labels"].fillna("none")
    frame["preds"] = frame["preds"].fillna("none")
    extractor = FAMILIES[family]

    # full 3-class macro（与 eval_table5.py 一致：未召回的 gold 按该类 FN）
    tp_all = Counter(); n_pred_all = Counter(); n_gold_all = Counter()
    # conditional
    tp_con = Counter(); n_pred_con = Counter(); n_gold_con = Counter()
    confusion = Counter()
    n_matched = n_gold = 0

    for _, row in frame.iterrows():
        sent = row["sentence"] if isinstance(row["sentence"], str) else ""
        gold = parse_pairs(row["labels"], extractor, sent)
        pred = parse_pairs(row["preds"], extractor, sent)
        gold_by_asp = defaultdict(list)
        for a, s in gold:
            gold_by_asp[a].append(s)
        pred_by_asp = defaultdict(list)
        for a, s in pred:
            pred_by_asp[a].append(s)

        for a, s in gold:
            n_gold_all[s] += 1
            if a in pred_by_asp:
                n_gold += 1
                n_matched += 1
                chosen = s if (a, s) in pred else pred_by_asp[a][0]
                n_gold_con[s] += 1
                n_pred_con[chosen] += 1
                confusion[(s, chosen)] += 1
                if s == chosen:
                    tp_all[s] += 1
                    tp_con[s] += 1
            # 未召回：full 口径不增加 tp，n_pred 由下面预测侧统计

        for a, s in pred:
            n_pred_all[s] += 1
            if a not in gold_by_asp:
                # 预测了一个 gold 不存在的 aspect：按 "错误预测" 计入 full 口径
                n_pred_all[s] += 0  # 不改分母；full 口径与 cal_metrics 保持一致

    def macro(tp, np_, ng):
        f1s = [prf(tp[c], np_[c], ng[c])[2] for c in SENTI_CLASSES_3]
        return sum(f1s) / len(f1s), {c: prf(tp[c], np_[c], ng[c])[2] for c in SENTI_CLASSES_3}

    full, full_per = macro(tp_all, n_pred_all, n_gold_all)
    cond, cond_per = macro(tp_con, n_pred_con, n_gold_con)
    acc = sum(v for (g, p), v in confusion.items() if g == p) / n_matched if n_matched else 0.0

    return {
        "full_3class_macro": full,
        "full_per_class": full_per,
        "macro_f1_matched": cond,
        "matched_per_class": cond_per,
        "matched_accuracy": acc,
        "matched": n_matched,
        "gold": n_gold,
        "confusion": {f"{g}->{p}": v for (g, p), v in confusion.items()},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv_path")
    ap.add_argument("--family", choices=list(FAMILIES), default="instructabsa")
    ap.add_argument("--json", action="store_true", help="Print one JSON object instead of text")
    args = ap.parse_args()

    frame = pd.read_csv(args.csv_path)
    result = conditional_scores(frame, args.family)
    if args.json:
        result["file"] = args.csv_path
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return
    print(f"file: {args.csv_path}")
    if result["gold"]:
        print(f"gold aspects: {result['gold']}   matched: {result['matched']} "
              f"({result['matched'] / result['gold']:.1%})")
    else:
        print("no gold")
    print(f"full_3class_macro    : {result['full_3class_macro'] * 100:6.2f}  "
          f"per={ {k: round(v*100,1) for k,v in result['full_per_class'].items()} }")
    print(f"matched_3class_macro : {result['macro_f1_matched'] * 100:6.2f}  "
          f"per={ {k: round(v*100,1) for k,v in result['matched_per_class'].items()} }")
    print(f"matched_accuracy     : {result['matched_accuracy'] * 100:6.2f}")
    print("confusion (gold -> pred):")
    for g in SENTI_CLASSES_3:
        print(f"  {g:9s} " + "  ".join(
            f"{p}={result['confusion'].get(f'{g}->{p}', 0)}" for p in SENTI_CLASSES_3))


if __name__ == "__main__":
    main()
