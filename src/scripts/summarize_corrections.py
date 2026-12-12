#!/usr/bin/env python3
"""Consolidate the 2%/5% shot corrections against the paper's Table 2 (Res14)."""
import json
import os

METRIC = "outputs/metrics"
OUT = "logs/baselines/final_corrections_summary.md"


def best(stem, n_min=20):
    p = os.path.join(METRIC, stem + ".jsonl")
    if not os.path.exists(p):
        return None
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    if not rows:
        return None
    b = max(rows, key=lambda r: r.get("val", {}).get("f1") or 0)
    return {
        "rows": len(rows),
        "epoch": b["epoch"],
        "val": b["val"]["f1"],
        "test": (b.get("test") or {}).get("f1", 0.0),
        "loss": b.get("train_loss"),
    }


def avg(stems):
    vals = []
    for s in stems:
        r = best(s)
        if r:
            vals.append(r)
    if not vals:
        return None, []
    return sum(v["test"] for v in vals) / len(vals), vals


CASES = [
    # label, paper(%), original value, seeds stems, note
    ("2% TAG-BERT Origin", 37.49, 0.0078, [
        "tagbert_res_all2_origin_mix_sft_iter0_seed123_paperfix_lr5e5",
        "tagbert_res_all2_origin_mix_sft_iter0_seed456_paperfix_lr5e5",
        "tagbert_res_all2_origin_mix_sft_iter0_seed789_paperfix_lr5e5",
    ], "LR 5e-6→5e-5，过滤 15 条无 aspect，3 seeds"),
    ("2% TAG-BERT MELM", 46.26, 0.3398, [
        "tagbert_res_all2_melmfix_key_iter0_seed123_melmfix_lr5e5",
        "tagbert_res_all2_melmfix_key_iter0_seed456_melmfix_lr5e5",
        "tagbert_res_all2_melmfix_key_iter0_seed789_melmfix_lr5e5",
    ], "masked-entity 数据 + LR 5e-5，3 seeds"),
    ("2% Paraphrase MELM", 57.11, 0.5082, [
        "paraphrase_res_all2_melmfix_key_iter0_seed123",
        "paraphrase_res_all2_melmfix_key_iter0_seed456",
        "paraphrase_res_all2_melmfix_key_iter0_seed789",
    ], "masked-entity 数据，3 seeds"),
    ("2% INSTRUCTABSA MELM", 64.24, 0.5953, [
        "instructabsa_res_all2_melmfix_key_iter0_seed123",
        "instructabsa_res_all2_melmfix_key_iter0_seed456",
        "instructabsa_res_all2_melmfix_key_iter0_seed789",
    ], "masked-entity 数据，3 seeds"),
    ("5% TAG-BERT Origin", 51.64, 0.2950, [
        "tagbert_res_all5_origin_mix_sft_iter0_seed123_paperfix_lr5e5",
        "tagbert_res_all5_origin_mix_sft_iter0_seed456_paperfix_lr5e5",
        "tagbert_res_all5_origin_mix_sft_iter0_seed789_paperfix_lr5e5",
    ], "LR 5e-6→5e-5，过滤 46 条无 aspect，3 seeds"),
]

lines = ["# 修正实验汇总（对照论文 Table 2, Res14）", ""]
lines.append("| 实验 | 修正前 | 修正后（3-seed 平均） | 论文 | 差值 | 改动 |")
lines.append("|---|---:|---:|---:|---:|---|")
detail = []
for label, paper, orig, stems, note in CASES:
    mean, vals = avg(stems)
    if mean is None:
        lines.append(f"| {label} | {orig:.4f} | 缺失 | {paper/100:.4f} | — | {note} |")
        continue
    diff = mean - paper / 100
    lines.append(
        f"| {label} | {orig:.4f} | **{mean:.4f}** | {paper/100:.4f} | {diff:+.4f} | {note} |"
    )
    detail.append((label, paper, vals, mean))

lines.append("")
lines.append("## 逐 seed 明细")
for label, paper, vals, mean in detail:
    lines.append("")
    lines.append(f"### {label}（论文 {paper/100:.4f}）")
    lines.append("")
    lines.append("| seed | best ep | Val F1 | Test F1 |")
    lines.append("|---:|---:|---:|---:|")
    for i, v in enumerate(vals):
        seed = [123, 456, 789][i] if len(vals) == 3 else i
        lines.append(
            f"| {seed} | {v['epoch']} | {v['val']:.6f} | {v['test']:.6f} |"
        )
    lines.append(f"| **平均** | — | — | **{mean:.6f}** |")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines[:12]))
print()
print("written:", OUT)
