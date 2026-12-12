#!/usr/bin/env python3
"""Export per-epoch metrics from a DS2-ABSA training log into a JSONL journal.

This is a post-hoc companion to the live journal written by
utils/seq2seq_train.py. It is useful for runs that started before live
journaling was enabled: the log already contains every evaluated epoch, so
we can materialize the same per-epoch records without retraining.

Usage:
  python scripts/export_metrics_from_log.py \
      --log logs/baselines/inst_stage1_gold_T0_20261122_234503.log \
      --stem res_all5_gpt-3.5-turbo-0125_mix_sft_iter0_seed123 \
      --family instructabsa --stage 1
"""
import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.utils import ensure_parent, output_path

TRAIN_RE = re.compile(r"Epoch\s+(\d+)\s+-\s+Train loss:\s+([0-9.eE+-]+)")
VAL_RE = re.compile(
    r"Epoch\s+(\d+)\s+-\s+Val\s+(?:loss:\s+[0-9.eE+-]+\s+)?"
    r"Precision:\s+([0-9.]+)\s+Recall:\s+([0-9.]+)\s+F1:\s+([0-9.]+)"
)
TEST_RE = re.compile(
    r"Epoch\s+(\d+)\s+-\s+Test\s+(?:loss:\s+[0-9.eE+-]+\s+)?"
    r"Precision:\s+([0-9.]+)\s+Recall:\s+([0-9.]+)\s+F1:\s+([0-9.]+)"
)
BEST_RE = re.compile(r"Best checkpoint:\s+(\S+)")


def parse_log(text):
    epochs = {}
    best_names = {}
    for line in text.splitlines():
        m = TRAIN_RE.search(line)
        if m:
            epochs.setdefault(int(m.group(1)), {})["train_loss"] = float(m.group(2))
        m = VAL_RE.search(line)
        if m:
            epochs.setdefault(int(m.group(1)), {})["val"] = {
                "precision": float(m.group(2)),
                "recall": float(m.group(3)),
                "f1": float(m.group(4)),
            }
        m = TEST_RE.search(line)
        if m:
            epochs.setdefault(int(m.group(1)), {})["test"] = {
                "precision": float(m.group(2)),
                "recall": float(m.group(3)),
                "f1": float(m.group(4)),
            }
        m = BEST_RE.search(line)
        if m:
            best_names[len(best_names) + 1] = m.group(1)
    return epochs, best_names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True, help="Training log file to parse")
    parser.add_argument("--stem", required=True, help="Checkpoint stem (without _best.bin)")
    parser.add_argument("--family", default="instructabsa")
    parser.add_argument("--stage", default="")
    parser.add_argument("--mode", default="")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    text = Path(args.log).read_text(encoding="utf-8", errors="replace")
    epochs, best_names = parse_log(text)
    records = []
    running_best = -1.0
    running_best_test = 0.0
    running_best_name = f"{args.stem}_best.bin"
    for epoch in sorted(epochs):
        item = epochs[epoch]
        if "val" not in item or "test" not in item:
            continue
        val_f1 = item["val"]["f1"]
        test_f1 = item["test"]["f1"]
        is_new_best = val_f1 > running_best
        if is_new_best:
            running_best = val_f1
            running_best_test = test_f1
        if epoch in best_names:
            running_best_name = best_names[epoch]
        records.append({
            "ts": datetime.fromtimestamp(
                os.path.getmtime(args.log)
            ).isoformat(timespec="seconds"),
            "stage": str(args.stage),
            "family": args.family,
            "mode": args.mode,
            "epoch": epoch,
            "train_loss": item.get("train_loss"),
            "val": item["val"],
            "test": item["test"],
            "best_val_f1": running_best,
            "best_test_f1": running_best_test,
            "best_checkpoint": running_best_name,
            "is_new_best": is_new_best,
            "source_log": str(args.log),
        })

    path = ensure_parent(output_path("metrics", f"{args.family}_{args.stem}.jsonl"))
    if path.exists() and not args.overwrite:
        print(f"Refusing to overwrite existing journal: {path}")
        print("Pass --overwrite to replace it.")
        return
    with open(path, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    print(f"Wrote {len(records)} epoch records to {path}")


if __name__ == "__main__":
    main()
