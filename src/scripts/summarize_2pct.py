#!/usr/bin/env python3
"""Summarize 2%-shot per-epoch metrics into logs/baselines/final_results_2pct.md."""
import glob
import json
import os
from datetime import datetime

ROOT = "${AUTODL_TMP}/DS2-ABSA-main"
MET = os.path.join(ROOT, "outputs/metrics")
OUT = os.path.join(ROOT, "logs/baselines/final_results_2pct.md")

FINAL = {
    ("TAG-BERT", "Origin"): "tagbert_res_all2_origin_mix_sft_iter0_seed123.jsonl",
    ("TAG-BERT", "MELM"): "tagbert_res_all2_melm_key_iter0_seed123.jsonl",
    ("TAG-BERT", "DS²-ABSA"): "tagbert_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl",
    ("PARAPHRASE", "Origin"): "paraphrase_res_all2_origin_mix_sft_iter0_seed123.jsonl",
    ("PARAPHRASE", "MELM"): "paraphrase_res_all2_melm_key_iter0_seed123.jsonl",
    ("PARAPHRASE", "DS²-ABSA"): "paraphrase_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl",
    ("INSTRUCTABSA", "Origin"): "instructabsa_res_all2_origin_mix_sft_iter0_seed123.jsonl",
    ("INSTRUCTABSA", "MELM"): "instructabsa_res_all2_melm_key_iter0_seed123.jsonl",
    ("INSTRUCTABSA", "DS²-ABSA"): "instructabsa_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl",
}

CONFIG = {
    "TAG-BERT": {"origin": "gold 49, BS8 LR5e-6 20ep", "melm": "MELM 294, BS8 LR5e-6 20ep",
                 "ds2": "5ep BS32 LR3e-6 → gold 20ep BS8 LR5e-6 ×2"},
    "PARAPHRASE": {"origin": "gold 49, BS8 LR1e-4 20ep", "melm": "MELM 294, BS8 LR1e-4 20ep",
                   "ds2": "5ep BS32 LR3e-5 → gold 20ep BS8 LR1e-4"},
    "INSTRUCTABSA": {"origin": "gold 49, BS8 LR1e-4 20ep", "melm": "MELM 294, BS8 LR1e-4 20ep",
                     "ds2": "5ep effBS24 LR2e-5 → gold 20ep BS8 LR1e-4"},
}


def read_rows(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def best(rows):
    done = [r for r in rows if r.get("val", {}).get("f1") is not None]
    return max(done, key=lambda r: r["val"]["f1"]) if done else None


lines = [
    "# 2%-shot 实验结果汇总（Res14，5 折验证口径不变）",
    "",
    f"生成时间：{datetime.now().isoformat(timespec='seconds')}",
    "",
    "| Backbone | 方法 | Best epoch | Val F1 | Test F1 | 配置 |",
    "|---|---|---:|---:|---:|---|",
]
for (bb, method), fname in FINAL.items():
    path = os.path.join(MET, fname)
    if not os.path.exists(path):
        lines.append(f"| {bb} | {method} | — | — | — | 尚未生成：{fname} |")
        continue
    rows = read_rows(path)
    b = best(rows)
    if b is None:
        lines.append(f"| {bb} | {method} | — | — | — | 文件存在但无有效轮次 |")
        continue
    key = "ds2" if method.startswith("DS") else method.lower()
    lines.append(
        f"| {bb} | {method} | {b.get('epoch')} | {b['val']['f1']:.6f} | "
        f"{b.get('test', {}).get('f1', 0):.6f} | {CONFIG[bb][key]} |"
    )

lines += [
    "",
    "## 逐阶段（DS²-ABSA）",
    "",
]
for bb, stems in [
    ("TAG-BERT", [
        "tagbert_res_all2_gpt-3.5-turbo-0125_mix_iter0_seed123.jsonl",
        "tagbert_res_all2_gpt-3.5-turbo-0125_mix_sft_iter0_seed123.jsonl",
        "tagbert_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl",
        "tagbert_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl",
    ]),
    ("PARAPHRASE", [
        "paraphrase_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl",
        "paraphrase_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl",
    ]),
    ("INSTRUCTABSA", [
        "instructabsa_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl",
        "instructabsa_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl",
    ]),
]:
    lines.append(f"### {bb}")
    lines.append("")
    lines.append("| 指标文件 | 轮数 | Best Val F1 | 对应 Test F1 |")
    lines.append("|---|---:|---:|---:|")
    for stem in stems:
        path = os.path.join(MET, stem)
        if not os.path.exists(path):
            continue
        rows = read_rows(path)
        b = best(rows)
        if b is None:
            continue
        lines.append(
            f"| {stem} | {len(rows)} | {b['val']['f1']:.6f} | "
            f"{b.get('test', {}).get('f1', 0):.6f} |"
        )
    lines.append("")

lines += [
    "## 数据说明",
    "",
    "- 2% gold：data/res/sample2_all.json（49 条）。",
    "- 2% MELM：scripts/make_melm_2pct.py 从 49 条 gold 句用 BERT-MLM 生成 245 条替换句 + 49 原句 = 294 条；",
    "  5% MELM 数据并非 2% 的子集，故不能直接抽样。",
    "- 2% DS² 合成数据：data_synthetic_norm/res/all2_gpt-3.5-turbo-0125_{key,ins}.json。",
    "- 交付路径：逐轮指标 outputs/metrics/*all2*.jsonl（每轮实时落盘），日志 logs/baselines/2pct_*.log。",
    "",
]
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
print(OUT)
print("\n".join(lines[:16]))
