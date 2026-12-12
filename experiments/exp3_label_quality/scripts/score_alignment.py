#!/usr/bin/env python
"""Table 5 正确口径：用「裁判模型」给合成数据打标，衡量文本-标签对齐度。

论文原文：train INSTRUCTABSA with all training data and engage this model as
the standard ABSA model for assessment（5%-shot 下 "all training data" = 122 条金标）。

流程：
  1. 训练裁判：scripts/train_instructabsa_origin.sh（gold 122，BS8，LR1e-4，20ep）
  2. 本脚本对每个合成数据文件让裁判推理，产出 Asp / Senti / Pair
     - Asp / Pair 用 utils.evaluation.cal_metrics（全量 aspect）
     - Senti 用 senti_conditional.conditional_scores 的 macro_f1_matched
       （只在 aspect 边界被召回的 gold 上算 3 类 macro，论文 Table 5 口径）
  3. 结果追加到 jsonl，可直接喂给 summarize_table5.py

用法：
  python scripts/score_alignment.py --domain res --type key --iter 0 \
      --judge outputs/checkpoints/instructabsa/res_all5_origin_mix_sft_iter0_seed123_best.bin \
      --out logs/table5/alignment_metrics.jsonl
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("DS2_FORCE_RELEASE_REFINED", "1")
from utils.utils import synthetic_file  # noqa: E402
from senti_conditional import conditional_scores  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", required=True, choices=["lap", "res", "res15", "res16"])
    ap.add_argument("--type", required=True, choices=["key", "ins", "mix"])
    ap.add_argument("--iter", type=int, required=True, choices=[0, 1])
    ap.add_argument("--judge", required=True, help="Judge checkpoint path (trained on gold few-shot only)")
    ap.add_argument("--backbone", default=os.environ.get(
        "DS2_INSTRUCT_MODEL", "${AUTODL_TMP}/models/tk-instruct-large-def-pos"))
    ap.add_argument("--data_json", default=None, help="Override synthetic data path")
    ap.add_argument("--dataset", default="all")
    ap.add_argument("--engine", default="gpt-3.5-turbo-0125")
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_len", type=int, default=108)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--generate_chunk", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pred-dir", default="logs/table5/alignment_preds")
    ap.add_argument("--out", default="logs/table5/alignment_metrics.jsonl")
    args = ap.parse_args()

    data_path = args.data_json or str(synthetic_file(
        args.domain, args.dataset, args.shots, args.engine, args.type, args.iter, "instructabsa"))
    if not os.path.exists(data_path):
        print(f"data not found: {data_path}", file=sys.stderr)
        return 2
    if not os.path.exists(args.judge):
        print(f"judge checkpoint not found: {args.judge}", file=sys.stderr)
        return 2

    stem = f"{args.domain}_{args.type}_iter{args.iter}"
    pred_base = os.path.join(args.pred_dir, stem)
    os.makedirs(args.pred_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    cmd = [
        sys.executable, os.path.join(ROOT, "scripts/eval_table5.py"),
        "--family", "instructabsa", "--domain", args.domain,
        "--ckpt", args.judge, "--model_path", args.backbone,
        "--data_json", data_path, "--split", "test",
        "--max_len", str(args.max_len), "--batch_size", str(args.batch_size),
        "--generate_chunk", str(args.generate_chunk),
        "--num_workers", str(args.num_workers), "--device", args.device,
        "--dump_preds", pred_base,
    ]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    print(f"[align] {stem}: scoring {data_path} with {args.judge}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)

    frame = pd.read_csv(pred_base + ".csv")
    cond = conditional_scores(frame, "instructabsa")
    journal = os.path.join(ROOT, args.out)
    # 读取 eval_table5.py 通过 --out 未写入时的 scores：直接重算三指标
    from utils.evaluation import cal_metrics, extract_spans_instruct
    frame["labels"] = frame["labels"].fillna("none")
    frame["preds"] = frame["preds"].fillna("none")
    scores = cal_metrics(frame, None, extract_spans_instruct, do_fuzzy="normalization")
    scores["senti"]["macro_f1_matched"] = cond["macro_f1_matched"]
    scores["senti"]["matched_accuracy"] = cond["matched_accuracy"]

    record = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "protocol": "alignment", "domain": args.domain, "type": args.type,
        "iter": args.iter, "noise": False, "seed": 123, "split": "test",
        "limit": args.limit or None, "data_json": data_path,
        "judge": args.judge,
        "scores": {"test": scores},
    }
    with open(journal, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(
        f"[align] {stem} done: Asp {scores['asp']['f1']*100:.2f} | "
        f"Senti(matched) {cond['macro_f1_matched']*100:.2f} | "
        f"Pair {scores['pair']['f1']*100:.2f} | appended to {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
