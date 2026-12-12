#!/usr/bin/env python
"""Turn the Table-5 metric journal into a paper-style table plus consistency checks.

Input (default): logs/table5/table5_metrics.jsonl, one JSON object per scored cell,
written by scripts/eval_table5.py. Fallback with ``--from-trainer``: read the
trainer's per-epoch journals (outputs/metrics/instructabsa_*.jsonl) and keep the
best-validation epoch of each cell.

Usage
-----
python scripts/summarize_table5.py
python scripts/summarize_table5.py --from-trainer
python scripts/summarize_table5.py --markdown logs/table5/table5_report.md
"""

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PAPER = {
    ("lap", "key", 0): (60.08, 64.14, 49.60),
    ("lap", "key", 1): (68.68, 69.64, 63.01),
    ("lap", "ins", 0): (70.90, 80.17, 60.41),
    ("lap", "ins", 1): (86.26, 85.87, 76.93),
    ("res", "key", 0): (57.32, 71.42, 50.52),
    ("res", "key", 1): (67.99, 81.85, 64.94),
    ("res", "ins", 0): (77.72, 86.12, 71.93),
    ("res", "ins", 1): (88.16, 88.26, 82.71),
}

ROW_LABELS = {
    ("key", 0): "Key-point-driven",
    ("key", 1): "  w/ label refinement",
    ("ins", 0): "Instance-driven",
    ("ins", 1): "  w/ label refinement",
}


def load_journal(path):
    cells = {}
    if not os.path.exists(path):
        return cells
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            scores = (record.get("scores") or {}).get("test")
            if scores is None:
                continue
            key = (record["domain"], record["type"], int(record["iter"]))
            # last record wins (re-evaluation after a retrain)
            cells[key] = scores
    return cells


def load_from_trainer(pattern):
    """Best-validation epoch per cell from the trainer's per-epoch journals."""
    cells = {}
    for path in glob.glob(pattern):
        best = None
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                metrics = record.get("test_metrics")
                if not metrics:
                    continue
                if best is None or record["epoch"] >= best["epoch"]:
                    best = {
                        "epoch": record["epoch"],
                        "is_new_best": record.get("is_new_best"),
                        "metrics": metrics,
                        "type": record.get("type"),
                        "noise": record.get("noise"),
                    }
        if best is None:
            continue
        stem = os.path.basename(path)
        parts = stem.split("_")
        domain = parts[1]
        dtype = best.get("type") or ("ins" if "_ins_" in stem else "key")
        iteration = 1 if "_iter1" in stem else 0
        cells[(domain, dtype, iteration)] = best["metrics"]
    return cells


def pct(value):
    return f"{value * 100:.2f}"


def render(cells, use_3class=True, use_matched=False, senti_field=None):
    lines = []
    senti_key = senti_field or ("macro_f1_matched" if use_matched else
                 ("macro_f1_3class" if use_3class else "macro_f1"))
    header = ("| Method | Lap14 Asp | Lap14 Senti | Lap14 Pair | "
              "Res14 Asp | Res14 Senti | Res14 Pair |")
    lines.append(header)
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    missing = []
    for (dtype, iteration) in [("key", 0), ("key", 1), ("ins", 0), ("ins", 1)]:
        row = [ROW_LABELS[(dtype, iteration)]]
        for domain in ("lap", "res"):
            scores = cells.get((domain, dtype, iteration))
            if scores is None:
                missing.append(f"{domain}/{dtype}/iter{iteration}")
                row.extend(["—", "—", "—"])
                continue
            row.extend([
                pct(scores["asp"]["f1"]),
                pct(scores["senti"][senti_key]),
                pct(scores["pair"]["f1"]),
            ])
        lines.append("| " + " | ".join(row) + " |")
    return lines, missing


def render_delta(cells, use_3class=True, use_matched=False, senti_field=None):
    lines = ["| Method | Lap14 Asp | Lap14 Senti | Lap14 Pair | Res14 Asp | Res14 Senti | Res14 Pair |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    senti_key = senti_field or ("macro_f1_matched" if use_matched else
                 ("macro_f1_3class" if use_3class else "macro_f1"))
    for (dtype, iteration) in [("key", 0), ("key", 1), ("ins", 0), ("ins", 1)]:
        row = [ROW_LABELS[(dtype, iteration)]]
        for domain in ("lap", "res"):
            scores = cells.get((domain, dtype, iteration))
            paper = PAPER.get((domain, dtype, iteration))
            if scores is None or paper is None:
                row.extend(["—", "—", "—"])
                continue
            ours = (scores["asp"]["f1"], scores["senti"][senti_key], scores["pair"]["f1"])
            row.extend([f"{o * 100 - p:+.2f}" for o, p in zip(ours, paper)])
        lines.append("| " + " | ".join(row) + " |")
    return lines


def consistency(cells):
    """The three relations the paper argues from Table 5."""
    out = []

    def pair(domain, dtype, iteration):
        scores = cells.get((domain, dtype, iteration))
        return None if scores is None else scores["pair"]["f1"] * 100

    gaps = [pair(d, "ins", 0) - pair(d, "key", 0)
            for d in ("lap", "res")
            if pair(d, "ins", 0) is not None and pair(d, "key", 0) is not None]
    if gaps:
        out.append(("精炼前 ins − key 的 Pair 差（论文 15.61）",
                    " / ".join(f"{g:+.2f}" for g in gaps) + f"  → 均值 {sum(gaps) / len(gaps):+.2f}"))

    for dtype, label in (("key", "key"), ("ins", "ins")):
        gains = [pair(d, dtype, 1) - pair(d, dtype, 0)
                 for d in ("lap", "res")
                 if pair(d, dtype, 1) is not None and pair(d, dtype, 0) is not None]
        if gains:
            out.append((f"{label} 流精炼带来的 Pair 提升（论文称 >10）",
                        " / ".join(f"{g:+.2f}" for g in gains)))

    asp_gains = []
    for dtype in ("key", "ins"):
        for domain in ("lap", "res"):
            a0 = cells.get((domain, dtype, 0))
            a1 = cells.get((domain, dtype, 1))
            if a0 and a1:
                asp_gains.append(a1["asp"]["f1"] * 100 - a0["asp"]["f1"] * 100)
    if asp_gains:
        out.append(("精炼带来的 Asp F1 提升（均值）",
                    f"{sum(asp_gains) / len(asp_gains):+.2f}（{len(asp_gains)} 格）"))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", default=os.path.join(ROOT, "logs/table5/table5_metrics.jsonl"))
    parser.add_argument("--from-trainer", action="store_true",
                        help="Read outputs/metrics/*.jsonl instead of the eval journal.")
    parser.add_argument("--trainer-pattern", default=os.path.join(ROOT, "outputs/metrics/instructabsa_*.jsonl"))
    parser.add_argument("--senti-4class", action="store_true",
                        help="Macro-F1 over every class present in gold, including the rare "
                             "'conflict' label. Default is the 3-class (pos/neg/neu) macro-F1, "
                             "which matches how InstructABSA-style evaluations report Senti.")
    parser.add_argument("--markdown", default=None, help="Write the report to this path.")
    parser.add_argument("--senti-matched", action="store_true",
                        help="Senti = 3-class macro-F1 computed only on gold aspects whose "
                             "boundary was successfully extracted (paper Table 5 convention).")
    parser.add_argument("--senti-field", default=None,
                        help="Use this key inside scores.senti directly (e.g. macro_f1_matched).")
    parser.add_argument("--pred-dir", default=None,
                        help="Directory with preds CSVs, for --senti-matched. "
                             "Default: logs/table5/preds")
    args = parser.parse_args()

    if args.from_trainer:
        cells = load_from_trainer(args.trainer_pattern)
        source = args.trainer_pattern
    else:
        cells = load_journal(args.journal)
        source = args.journal
    use_matched = args.senti_matched or args.senti_field == "macro_f1_matched"
    if use_matched and not args.senti_field:
        pred_dir = args.pred_dir or os.path.join(ROOT, "logs/table5/preds")
        import pandas as pd
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from senti_conditional import conditional_scores
        patched = 0
        for (domain, dtype, iteration), scores in cells.items():
            stem = f"{domain}_all5_gpt-3.5-turbo-0125_{dtype}_iter{iteration}_seed123"
            path = os.path.join(pred_dir, stem + ".csv")
            if not os.path.exists(path):
                continue
            result = conditional_scores(pd.read_csv(path), "instructabsa")
            scores.setdefault("senti", {})["macro_f1_matched"] = result["macro_f1_matched"]
            scores.setdefault("senti", {})["matched_accuracy"] = result["matched_accuracy"]
            patched += 1
        print(f"[senti-matched] patched {patched}/{len(cells)} cells from {pred_dir}",
              file=sys.stderr)

    if not cells:
        print(f"No scored cells found in {source}.", file=sys.stderr)
        print("Run scripts/run_table5.sh first (or --from-trainer).", file=sys.stderr)
        return 1

    body = ["# Table 5 复现结果（DS²-ABSA(Para), 5%-shot）", ""]
    try:
        shown = os.path.relpath(source, ROOT)
        if shown.startswith(".."):
            shown = source
    except ValueError:
        shown = source
    body.append(f"- 数据来源：`{shown}`")
    if use_matched:
        body.append("- Senti 口径：仅统计边界被成功召回的 aspect 的 3 类 macro-F1"
                    "（论文 Table 5 的条件口径，缺失 aspect 不计入）")
    else:
        body.append(f"- Senti 口径：{'全部出现类别 macro-F1（含 conflict）' if args.senti_4class else '3 类 macro-F1 (pos/neg/neu)'}")
    body.append("")
    senti_3class = not args.senti_4class and not use_matched
    table, missing = render(cells, senti_3class, use_matched, args.senti_field)
    body.extend(table)
    if missing:
        body.append("")
        body.append(f"> 缺 {len(missing)} 格未跑：{', '.join(missing)}")
    body.append("")
    body.append("## 与论文的差值（本机 − 论文）")
    body.append("")
    table_delta = render_delta(cells, senti_3class, use_matched, args.senti_field)
    body.extend(table_delta)
    body.append("")
    body.append("## 论文的三条论断是否成立")
    body.append("")
    for name, value in consistency(cells):
        body.append(f"- {name}：{value}")

    report = "\n".join(body)
    print(report)
    if args.markdown:
        os.makedirs(os.path.dirname(args.markdown) or ".", exist_ok=True)
        with open(args.markdown, "w", encoding="utf-8") as fh:
            fh.write(report + "\n")
        print(f"\nWritten: {args.markdown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
