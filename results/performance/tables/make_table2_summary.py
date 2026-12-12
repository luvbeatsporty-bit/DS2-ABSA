#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""合并 2% 与 5% 两档实验，生成「表 2 总表」与全部逐轮明细。

输入：../02_逐轮指标/{2pct,5pct}/*.jsonl
输出：
  表2_总表.md                     一页看完 2%+5% 共 18 格结果、论文对照、修正前后
  ../08_逐轮明细/逐轮明细_全部.csv  两档所有实验的每一轮 Val/Test 指标
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MET = os.path.join(ROOT, "02_逐轮指标")
DETAIL_DIR = os.path.join(ROOT, "08_逐轮明细")

# (shot, backbone, method, seed, 文件, 配置说明)
RUNS = [
    # ---------------- 2% ----------------
    ("2%", "TAG-BERT", "Origin", "123", "2pct/tagbert_res_all2_origin_mix_sft_iter0_seed123_paperfix_lr5e5.jsonl", "LR 5e-5 + seed-filter"),
    ("2%", "TAG-BERT", "Origin", "456", "2pct/tagbert_res_all2_origin_mix_sft_iter0_seed456_paperfix_lr5e5.jsonl", "LR 5e-5 + seed-filter"),
    ("2%", "TAG-BERT", "Origin", "789", "2pct/tagbert_res_all2_origin_mix_sft_iter0_seed789_paperfix_lr5e5.jsonl", "LR 5e-5 + seed-filter"),
    ("2%", "TAG-BERT", "Origin", "123", "2pct/tagbert_res_all2_origin_mix_sft_iter0_seed123.jsonl", "修正前：LR 5e-6 + 全 O 样本"),
    ("2%", "TAG-BERT", "MELM", "123", "2pct/tagbert_res_all2_melmfix_key_iter0_seed123_melmfix_lr5e5.jsonl", "新 MELM 219 条 + LR 5e-5"),
    ("2%", "TAG-BERT", "MELM", "456", "2pct/tagbert_res_all2_melmfix_key_iter0_seed456_melmfix_lr5e5.jsonl", "新 MELM 219 条 + LR 5e-5"),
    ("2%", "TAG-BERT", "MELM", "789", "2pct/tagbert_res_all2_melmfix_key_iter0_seed789_melmfix_lr5e5.jsonl", "新 MELM 219 条 + LR 5e-5"),
    ("2%", "TAG-BERT", "MELM", "123", "2pct/tagbert_res_all2_melm_key_iter0_seed123.jsonl", "修正前：LR 5e-6"),
    ("2%", "TAG-BERT", "DS2", "123", "2pct/tagbert_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl", "五阶段 T1（最终）"),
    ("2%", "TAG-BERT", "DS2-T0", "123", "2pct/tagbert_res_all2_gpt-3.5-turbo-0125_mix_sft_iter0_seed123.jsonl", "stage1 T0"),
    ("2%", "TAG-BERT", "DS2-syn0", "123", "2pct/tagbert_res_all2_gpt-3.5-turbo-0125_mix_iter0_seed123.jsonl", "stage0 合成预热"),
    ("2%", "TAG-BERT", "DS2-student", "123", "2pct/tagbert_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl", "stage3 noisy student"),

    ("2%", "Paraphrase", "Origin", "123", "2pct/paraphrase_res_all2_origin_mix_sft_iter0_seed123.jsonl", "BS8 / LR 1e-4 / 20ep"),
    ("2%", "Paraphrase", "MELM", "123", "2pct/paraphrase_res_all2_melmfix_key_iter0_seed123.jsonl", "新 MELM 219 条"),
    ("2%", "Paraphrase", "MELM", "456", "2pct/paraphrase_res_all2_melmfix_key_iter0_seed456.jsonl", "新 MELM 219 条"),
    ("2%", "Paraphrase", "MELM", "789", "2pct/paraphrase_res_all2_melmfix_key_iter0_seed789.jsonl", "新 MELM 219 条"),
    ("2%", "Paraphrase", "MELM", "123", "2pct/paraphrase_res_all2_melm_key_iter0_seed123.jsonl", "修正前：旧 MELM 数据"),
    ("2%", "Paraphrase", "DS2", "123", "2pct/paraphrase_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl", "合成预热 + gold 微调"),
    ("2%", "Paraphrase", "DS2-warmup", "123", "2pct/paraphrase_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl", "合成预热阶段"),

    ("2%", "INSTRUCTABSA", "Origin", "123", "2pct/instructabsa_res_all2_origin_mix_sft_iter0_seed123.jsonl", "BS8 / LR 1e-4 / max_len108"),
    ("2%", "INSTRUCTABSA", "Origin", "456", "2pct/instructabsa_res_all2_origin_mix_sft_iter0_seed456.jsonl", "BS8 / LR 1e-4 / max_len108"),
    ("2%", "INSTRUCTABSA", "Origin", "789", "2pct/instructabsa_res_all2_origin_mix_sft_iter0_seed789.jsonl", "BS8 / LR 1e-4 / max_len108"),
    ("2%", "INSTRUCTABSA", "MELM", "123", "2pct/instructabsa_res_all2_melmoff_key_iter0_seed123.jsonl", "官方 MELM 管线（XLMR/200ep/LR5e-5）"),
    ("2%", "INSTRUCTABSA", "MELM", "456", "2pct/instructabsa_res_all2_melmoff_key_iter0_seed456.jsonl", "官方 MELM 管线（XLMR/200ep/LR5e-5）"),
    ("2%", "INSTRUCTABSA", "MELM", "789", "2pct/instructabsa_res_all2_melmoff_key_iter0_seed789.jsonl", "官方 MELM 管线（XLMR/200ep/LR5e-5）"),
    ("2%", "INSTRUCTABSA", "MELM-v2", "123", "2pct/instructabsa_res_all2_melmfix_key_iter0_seed123.jsonl", "手写 BERT 版 MELM（v2）"),
    ("2%", "INSTRUCTABSA", "MELM-v2", "456", "2pct/instructabsa_res_all2_melmfix_key_iter0_seed456.jsonl", "手写 BERT 版 MELM（v2）"),
    ("2%", "INSTRUCTABSA", "MELM-v2", "789", "2pct/instructabsa_res_all2_melmfix_key_iter0_seed789.jsonl", "手写 BERT 版 MELM（v2）"),
    ("2%", "INSTRUCTABSA", "MELM-v3", "123", "2pct/instructabsa_res_all2_melmv3_key_iter0_seed123.jsonl", "手写版+轮转兜底（v3）"),
    ("2%", "INSTRUCTABSA", "MELM-v3", "456", "2pct/instructabsa_res_all2_melmv3_key_iter0_seed456.jsonl", "手写版+轮转兜底（v3）"),
    ("2%", "INSTRUCTABSA", "MELM-v3", "789", "2pct/instructabsa_res_all2_melmv3_key_iter0_seed789.jsonl", "手写版+轮转兜底（v3）"),
    ("2%", "INSTRUCTABSA", "MELM", "123", "2pct/instructabsa_res_all2_melm_key_iter0_seed123.jsonl", "修正前：旧 MELM 数据"),
    ("2%", "INSTRUCTABSA", "DS2", "123", "2pct/instructabsa_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl", "合成预热 + gold 微调"),
    ("2%", "INSTRUCTABSA", "DS2-warmup", "123", "2pct/instructabsa_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl", "合成预热阶段"),

    # ---------------- 5% ----------------
    ("5%", "TAG-BERT", "Origin", "123", "5pct/tagbert_res_all5_origin_mix_sft_iter0_seed123_paperfix_lr5e5.jsonl", "LR 5e-5 + seed-filter"),
    ("5%", "TAG-BERT", "Origin", "456", "5pct/tagbert_res_all5_origin_mix_sft_iter0_seed456_paperfix_lr5e5.jsonl", "LR 5e-5 + seed-filter"),
    ("5%", "TAG-BERT", "Origin", "789", "5pct/tagbert_res_all5_origin_mix_sft_iter0_seed789_paperfix_lr5e5.jsonl", "LR 5e-5 + seed-filter"),
    ("5%", "TAG-BERT", "Origin", "123", "5pct/tagbert_res_all5_origin_mix_sft_iter0_seed123.jsonl", "修正前：LR 5e-6 + 全 O 样本"),
    ("5%", "TAG-BERT", "MELM", "123", "5pct/tagbert_res_all5_melm_key_iter0_seed123.jsonl", "官方 MELM 704 条 / LR 5e-6"),
    ("5%", "TAG-BERT", "DS2", "123", "5pct/tagbert_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl", "五阶段 T1（最终）"),
    ("5%", "TAG-BERT", "DS2-T0", "123", "5pct/tagbert_res_all5_gpt-3.5-turbo-0125_mix_sft_iter0_seed123.jsonl", "stage1 T0"),
    ("5%", "TAG-BERT", "DS2-syn0", "123", "5pct/tagbert_res_all5_gpt-3.5-turbo-0125_mix_iter0_seed123.jsonl", "stage0 合成预热"),
    ("5%", "TAG-BERT", "DS2-student", "123", "5pct/tagbert_res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl", "stage3 noisy student"),

    ("5%", "Paraphrase", "Origin", "123", "5pct/paraphrase_res_all5_origin_mix_sft_iter0_seed123.jsonl", "BS8 / LR 1e-4 / 20ep"),
    ("5%", "Paraphrase", "MELM", "123", "5pct/paraphrase_res_all5_melm_key_iter0_seed123.jsonl", "官方 MELM 704 条"),
    ("5%", "Paraphrase", "DS2", "123", "5pct/paraphrase_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl", "合成预热 + gold 微调"),
    ("5%", "Paraphrase", "DS2-warmup", "123", "5pct/paraphrase_res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl", "合成预热阶段"),

    ("5%", "INSTRUCTABSA", "Origin", "123", "5pct/instructabsa_res_all5_origin_mix_sft_iter0_seed123.jsonl", "BS8 / LR 1e-4 / max_len108"),
    ("5%", "INSTRUCTABSA", "MELM", "123", "5pct/instructabsa_res_all5_melm_key_iter0_seed123.jsonl", "官方 MELM 704 条"),
    ("5%", "INSTRUCTABSA", "DS2", "123", "5pct/instructabsa_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl", "四阶段 T1（最终）"),
    ("5%", "INSTRUCTABSA", "DS2-T0", "123", "5pct/instructabsa_res_all5_gpt-3.5-turbo-0125_mix_sft_iter0_seed123.jsonl", "stage1 T0"),
    ("5%", "INSTRUCTABSA", "DS2-syn0", "123", "5pct/instructabsa_res_all5_gpt-3.5-turbo-0125_mix_iter0_seed123.jsonl", "stage0 合成预热"),
    ("5%", "INSTRUCTABSA", "DS2-student", "123", "5pct/instructabsa_res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl", "stage3 noisy student"),
]

# 论文 Table 2（Res14 列）
PAPER = {
    ("2%", "TAG-BERT"): {"Origin": 37.49, "MELM": 46.26, "DS2": 60.39},
    ("2%", "Paraphrase"): {"Origin": 53.40, "MELM": 57.11, "DS2": 64.92},
    ("2%", "INSTRUCTABSA"): {"Origin": 63.36, "MELM": 64.24, "DS2": 69.65},
    ("5%", "TAG-BERT"): {"Origin": 51.64, "MELM": 57.39, "DS2": 62.37},
    ("5%", "Paraphrase"): {"Origin": 62.01, "MELM": 63.42, "DS2": 68.41},
    ("5%", "INSTRUCTABSA"): {"Origin": 67.59, "MELM": 68.15, "DS2": 71.94},
}

# 修正前结果（首次跑完、未按论文改代码时的数字，来自早期报告）
BEFORE = {
    ("2%", "TAG-BERT", "Origin"): 0.78, ("2%", "TAG-BERT", "MELM"): 33.98, ("2%", "TAG-BERT", "DS2"): 57.79,
    ("2%", "Paraphrase", "Origin"): 54.75, ("2%", "Paraphrase", "MELM"): 50.82, ("2%", "Paraphrase", "DS2"): 63.47,
    ("2%", "INSTRUCTABSA", "Origin"): 64.11, ("2%", "INSTRUCTABSA", "MELM"): 59.53, ("2%", "INSTRUCTABSA", "DS2"): 69.40,
    ("5%", "TAG-BERT", "Origin"): 29.50, ("5%", "TAG-BERT", "MELM"): 54.19, ("5%", "TAG-BERT", "DS2"): 59.50,
    ("5%", "Paraphrase", "Origin"): 60.50, ("5%", "Paraphrase", "MELM"): 64.82, ("5%", "Paraphrase", "DS2"): 68.78,
    ("5%", "INSTRUCTABSA", "Origin"): 68.19, ("5%", "INSTRUCTABSA", "MELM"): 68.42, ("5%", "INSTRUCTABSA", "DS2"): 70.54,
}

# 最终口径使用的 run（修正前的那条不参与）
FINAL_RUNS = {
    ("2%", "TAG-BERT", "Origin"): [("123", "2pct/tagbert_res_all2_origin_mix_sft_iter0_seed123_paperfix_lr5e5.jsonl"),
                                   ("456", "2pct/tagbert_res_all2_origin_mix_sft_iter0_seed456_paperfix_lr5e5.jsonl"),
                                   ("789", "2pct/tagbert_res_all2_origin_mix_sft_iter0_seed789_paperfix_lr5e5.jsonl")],
    ("2%", "TAG-BERT", "MELM"): [("123", "2pct/tagbert_res_all2_melmfix_key_iter0_seed123_melmfix_lr5e5.jsonl"),
                                 ("456", "2pct/tagbert_res_all2_melmfix_key_iter0_seed456_melmfix_lr5e5.jsonl"),
                                 ("789", "2pct/tagbert_res_all2_melmfix_key_iter0_seed789_melmfix_lr5e5.jsonl")],
    ("2%", "TAG-BERT", "DS2"): [("123", "2pct/tagbert_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl")],
    ("2%", "Paraphrase", "Origin"): [("123", "2pct/paraphrase_res_all2_origin_mix_sft_iter0_seed123.jsonl")],
    ("2%", "Paraphrase", "MELM"): [("123", "2pct/paraphrase_res_all2_melmfix_key_iter0_seed123.jsonl"),
                                   ("456", "2pct/paraphrase_res_all2_melmfix_key_iter0_seed456.jsonl"),
                                   ("789", "2pct/paraphrase_res_all2_melmfix_key_iter0_seed789.jsonl")],
    ("2%", "Paraphrase", "DS2"): [("123", "2pct/paraphrase_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl")],
    ("2%", "INSTRUCTABSA", "Origin"): [("123", "2pct/instructabsa_res_all2_origin_mix_sft_iter0_seed123.jsonl"),
                                       ("456", "2pct/instructabsa_res_all2_origin_mix_sft_iter0_seed456.jsonl"),
                                       ("789", "2pct/instructabsa_res_all2_origin_mix_sft_iter0_seed789.jsonl")],
    ("2%", "INSTRUCTABSA", "MELM"): [("123", "2pct/instructabsa_res_all2_melmoff_key_iter0_seed123.jsonl"),
                                     ("456", "2pct/instructabsa_res_all2_melmoff_key_iter0_seed456.jsonl"),
                                     ("789", "2pct/instructabsa_res_all2_melmoff_key_iter0_seed789.jsonl")],
    ("2%", "INSTRUCTABSA", "DS2"): [("123", "2pct/instructabsa_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl")],
    ("5%", "TAG-BERT", "Origin"): [("123", "5pct/tagbert_res_all5_origin_mix_sft_iter0_seed123_paperfix_lr5e5.jsonl"),
                                   ("456", "5pct/tagbert_res_all5_origin_mix_sft_iter0_seed456_paperfix_lr5e5.jsonl"),
                                   ("789", "5pct/tagbert_res_all5_origin_mix_sft_iter0_seed789_paperfix_lr5e5.jsonl")],
    ("5%", "TAG-BERT", "MELM"): [("123", "5pct/tagbert_res_all5_melm_key_iter0_seed123.jsonl")],
    ("5%", "TAG-BERT", "DS2"): [("123", "5pct/tagbert_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl")],
    ("5%", "Paraphrase", "Origin"): [("123", "5pct/paraphrase_res_all5_origin_mix_sft_iter0_seed123.jsonl")],
    ("5%", "Paraphrase", "MELM"): [("123", "5pct/paraphrase_res_all5_melm_key_iter0_seed123.jsonl")],
    ("5%", "Paraphrase", "DS2"): [("123", "5pct/paraphrase_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl")],
    ("5%", "INSTRUCTABSA", "Origin"): [("123", "5pct/instructabsa_res_all5_origin_mix_sft_iter0_seed123.jsonl")],
    ("5%", "INSTRUCTABSA", "MELM"): [("123", "5pct/instructabsa_res_all5_melm_key_iter0_seed123.jsonl")],
    ("5%", "INSTRUCTABSA", "DS2"): [("123", "5pct/instructabsa_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl")],
}


def load(rel):
    p = os.path.join(MET, rel)
    if not os.path.exists(p):
        return None
    return [json.loads(l) for l in open(p, encoding="utf-8-sig") if l.strip()]


def best(rows):
    b = max(rows, key=lambda r: (r.get("val") or {}).get("f1", -1))
    return b, 100 * (b.get("val") or {}).get("f1", 0), 100 * (b.get("test") or {}).get("f1", 0)


def main():
    os.makedirs(DETAIL_DIR, exist_ok=True)

    # ---------- 全部逐轮明细 ----------
    csv_path = os.path.join(DETAIL_DIR, "逐轮明细_全部.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["shot", "backbone", "method", "seed", "file", "epoch", "train_loss",
                    "val_P", "val_R", "val_F1", "test_P", "test_R", "test_F1", "is_new_best", "说明"])
        for shot, bb, meth, seed, rel, note in RUNS:
            rows = load(rel)
            if not rows:
                continue
            for r in rows:
                v, t = r.get("val") or {}, r.get("test") or {}
                w.writerow([shot, bb, meth, seed, os.path.basename(rel), r.get("epoch"),
                            r.get("train_loss"),
                            round(100 * v.get("precision", 0), 2), round(100 * v.get("recall", 0), 2),
                            round(100 * v.get("f1", 0), 2),
                            round(100 * t.get("precision", 0), 2), round(100 * t.get("recall", 0), 2),
                            round(100 * t.get("f1", 0), 2), r.get("is_new_best"), note])

    # ---------- 总表 ----------
    L = ["# 表 2 · DS²-ABSA 复现总表（Res14，2%-shot 与 5%-shot 合并）", "",
         "评测口径：pair-level micro-F1；**按 Val F1 选 best 轮，再报告该轮 Test F1**；标注「3 seeds」的为 123/456/789 平均。",
         "数据：Res14 gold 子集 2% = 49 条（过滤后 34 条参与 SFT）、5% = 122 条（过滤后 76 条）。",
         "",
         "> 论文对每组报告 3 个随机种子的平均。本次 18 格中有 6 格是 3 seeds 平均"
         "（2% 的 TAG-BERT Origin/MELM、Paraphrase MELM、INSTRUCTABSA Origin/MELM，5% 的 TAG-BERT Origin），"
         "其余 12 格为单 seed（服务器上只跑了 seed123）；与论文对照时需容忍约 ±1~4 分的种子波动。", ""]
    overall = {}
    for shot in ("2%", "5%"):
        L += [f"## {shot}-shot", "",
              "| Backbone | 方法 | 本次复现 | 论文 Table 2 | Δ | 修正前 | 支撑 seeds |",
              "|---|---|---:|---:|---:|---:|---|"]
        tot, paper_tot = [], []
        for bb in ("TAG-BERT", "Paraphrase", "INSTRUCTABSA"):
            for meth in ("Origin", "MELM", "DS2"):
                files = FINAL_RUNS[(shot, bb, meth)]
                vals = []
                for seed, rel in files:
                    rows = load(rel)
                    if not rows:
                        continue
                    _, _, test = best(rows)
                    vals.append(test)
                if not vals:
                    continue
                ours = sum(vals) / len(vals)
                paper = PAPER[(shot, bb)][meth]
                before = BEFORE[(shot, bb, meth)]
                seeds = "3 seeds" if len(vals) > 1 else "1 seed"
                L.append(f"| {bb} | {meth} | **{ours:.2f}** | {paper:.2f} | {ours - paper:+.2f} | "
                         f"{before:.2f} | {seeds} |")
                tot.append(ours)
                paper_tot.append(paper)
        if tot:
            m, mp = sum(tot) / len(tot), sum(paper_tot) / len(paper_tot)
            L.append(f"| **平均（九组）** | — | **{m:.2f}** | {mp:.2f} | {m - mp:+.2f} | — | — |")
            overall[shot] = (m, mp)
        L.append("")

    if len(overall) == 2:
        L += ["## 两档合计", "",
              "| | 本次复现 | 论文 | Δ |", "|---|---:|---:|---:|"]
        m2, p2 = overall["2%"]
        m5, p5 = overall["5%"]
        L.append(f"| 2%-shot 九组平均 | {m2:.2f} | {p2:.2f} | {m2 - p2:+.2f} |")
        L.append(f"| 5%-shot 九组平均 | {m5:.2f} | {p5:.2f} | {m5 - p5:+.2f} |")
        L.append(f"| 十八组平均 | {(m2 + m5) / 2:.2f} | {(p2 + p5) / 2:.2f} | {((m2 + m5) - (p2 + p5)) / 2:+.2f} |")
        L.append("")

    # ---------- DS² 分阶段 ----------
    L += ["## DS²-ABSA 分阶段（best Test F1）", "",
          "| Shot | Backbone | stage0 合成预热 | T0 gold SFT | noisy student | T1 最终 |", "|---|---|---:|---:|---:|---:|"]
    stage_map = {
        ("2%", "TAG-BERT"): ("2pct/tagbert_res_all2_gpt-3.5-turbo-0125_mix_iter0_seed123.jsonl",
                             "2pct/tagbert_res_all2_gpt-3.5-turbo-0125_mix_sft_iter0_seed123.jsonl",
                             "2pct/tagbert_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl",
                             "2pct/tagbert_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl"),
        ("2%", "Paraphrase"): ("2pct/paraphrase_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl", None, None,
                               "2pct/paraphrase_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl"),
        ("2%", "INSTRUCTABSA"): ("2pct/instructabsa_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl",
                                 None, None,
                                 "2pct/instructabsa_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl"),
        ("5%", "TAG-BERT"): ("5pct/tagbert_res_all5_gpt-3.5-turbo-0125_mix_iter0_seed123.jsonl",
                             "5pct/tagbert_res_all5_gpt-3.5-turbo-0125_mix_sft_iter0_seed123.jsonl",
                             "5pct/tagbert_res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl",
                             "5pct/tagbert_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl"),
        ("5%", "Paraphrase"): ("5pct/paraphrase_res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl", None, None,
                               "5pct/paraphrase_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl"),
        ("5%", "INSTRUCTABSA"): ("5pct/instructabsa_res_all5_gpt-3.5-turbo-0125_mix_iter0_seed123.jsonl",
                                 "5pct/instructabsa_res_all5_gpt-3.5-turbo-0125_mix_sft_iter0_seed123.jsonl",
                                 "5pct/instructabsa_res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl",
                                 "5pct/instructabsa_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl"),
    }
    for (shot, bb), rels in stage_map.items():
        cells = []
        for rel in rels:
            if rel is None:
                cells.append("—")
                continue
            rows = load(rel)
            cells.append(f"{best(rows)[2]:.2f}" if rows else "—")
        L.append(f"| {shot} | {bb} | " + " | ".join(cells) + " |")
    L += ["", "> Paraphrase 为两阶段（合成预热 → gold 微调），无 T0 / noisy student；",
          "> 2% INSTRUCTABSA 复用同域 5% 链路的精修合成数据，直接两阶段，无 stage0/T0 的独立指标文件（数字见训练日志）。", ""]

    out = os.path.join(HERE, "表2_总表.md")
    open(out, "w", encoding="utf-8").write("\n".join(L))
    print("wrote", out)
    print("wrote", csv_path)


if __name__ == "__main__":
    main()
