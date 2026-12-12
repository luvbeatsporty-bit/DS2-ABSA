#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 02_逐轮指标/*.jsonl 生成 2%-shot 逐轮明细与结果汇总（本地离线运行）。

输出：
  2pct_逐轮明细.csv   每个 run 的每一轮 val/test 指标
  2pct_结果汇总.md     每个 run 的最佳轮、对应 test F1、末轮指标
"""
import csv
import json
import os
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
METRICS = os.path.join(ROOT, "02_逐轮指标")

# 结果文件 -> (骨干, 方法, 数据/配置说明, seed)
RUN_META = OrderedDict([
    ("tagbert_res_all2_origin_mix_sft_iter0_seed123.jsonl",
     ("TAG-BERT", "Origin", "修正前（LR 5e-6 + 全 O 样本，单 seed）", "123")),
    ("tagbert_res_all2_origin_mix_sft_iter0_seed123_paperfix_lr5e5.jsonl",
     ("TAG-BERT", "Origin", "最终：LR 5e-5 + seed-filter", "123")),
    ("tagbert_res_all2_origin_mix_sft_iter0_seed456_paperfix_lr5e5.jsonl",
     ("TAG-BERT", "Origin", "最终：LR 5e-5 + seed-filter", "456")),
    ("tagbert_res_all2_origin_mix_sft_iter0_seed789_paperfix_lr5e5.jsonl",
     ("TAG-BERT", "Origin", "最终：LR 5e-5 + seed-filter", "789")),

    ("tagbert_res_all2_melm_key_iter0_seed123.jsonl",
     ("TAG-BERT", "MELM", "修正前（LR 5e-6，单 seed）", "123")),
    ("tagbert_res_all2_melm_key_iter0_seed123_paperfix_lr5e5.jsonl",
     ("TAG-BERT", "MELM", "中间版：旧 MELM 数据 + LR 5e-5", "123")),
    ("tagbert_res_all2_melm_key_iter0_seed456_paperfix_lr5e5.jsonl",
     ("TAG-BERT", "MELM", "中间版：旧 MELM 数据 + LR 5e-5", "456")),
    ("tagbert_res_all2_melm_key_iter0_seed789_paperfix_lr5e5.jsonl",
     ("TAG-BERT", "MELM", "中间版：旧 MELM 数据 + LR 5e-5", "789")),
    ("tagbert_res_all2_melmfix_key_iter0_seed123_melmfix_lr5e5.jsonl",
     ("TAG-BERT", "MELM", "最终：masked-entity 新数据 + LR 5e-5", "123")),
    ("tagbert_res_all2_melmfix_key_iter0_seed456_melmfix_lr5e5.jsonl",
     ("TAG-BERT", "MELM", "最终：masked-entity 新数据 + LR 5e-5", "456")),
    ("tagbert_res_all2_melmfix_key_iter0_seed789_melmfix_lr5e5.jsonl",
     ("TAG-BERT", "MELM", "最终：masked-entity 新数据 + LR 5e-5", "789")),

    ("tagbert_res_all2_gpt-3.5-turbo-0125_mix_iter0_seed123.jsonl",
     ("TAG-BERT", "DS2", "stage0 合成预热", "123")),
    ("tagbert_res_all2_gpt-3.5-turbo-0125_mix_sft_iter0_seed123.jsonl",
     ("TAG-BERT", "DS2", "stage1 T0（gold SFT）", "123")),
    ("tagbert_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl",
     ("TAG-BERT", "DS2", "stage3 noisy student", "123")),
    ("tagbert_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl",
     ("TAG-BERT", "DS2", "stage4 T1（最终）", "123")),

    ("paraphrase_res_all2_origin_mix_sft_iter0_seed123.jsonl",
     ("Paraphrase", "Origin", "BS8/LR1e-4/20ep", "123")),
    ("paraphrase_res_all2_melm_key_iter0_seed123.jsonl",
     ("Paraphrase", "MELM", "修正前（旧 MELM 数据，单 seed）", "123")),
    ("paraphrase_res_all2_melmfix_key_iter0_seed123.jsonl",
     ("Paraphrase", "MELM", "最终：masked-entity 新数据", "123")),
    ("paraphrase_res_all2_melmfix_key_iter0_seed456.jsonl",
     ("Paraphrase", "MELM", "最终：masked-entity 新数据", "456")),
    ("paraphrase_res_all2_melmfix_key_iter0_seed789.jsonl",
     ("Paraphrase", "MELM", "最终：masked-entity 新数据", "789")),
    ("paraphrase_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl",
     ("Paraphrase", "DS2", "合成预热阶段", "123")),
    ("paraphrase_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl",
     ("Paraphrase", "DS2", "gold 微调（最终）", "123")),

    ("instructabsa_res_all2_origin_mix_sft_iter0_seed123.jsonl",
     ("INSTRUCTABSA", "Origin", "BS8/LR1e-4/20ep/max_len108", "123")),
    ("instructabsa_res_all2_melm_key_iter0_seed123.jsonl",
     ("INSTRUCTABSA", "MELM", "修正前（旧 MELM 数据，单 seed）", "123")),
    ("instructabsa_res_all2_melmfix_key_iter0_seed123.jsonl",
     ("INSTRUCTABSA", "MELM", "最终：masked-entity 新数据", "123")),
    ("instructabsa_res_all2_melmfix_key_iter0_seed456.jsonl",
     ("INSTRUCTABSA", "MELM", "最终：masked-entity 新数据", "456")),
    ("instructabsa_res_all2_melmfix_key_iter0_seed789.jsonl",
     ("INSTRUCTABSA", "MELM", "最终：masked-entity 新数据", "789")),
    ("instructabsa_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl",
     ("INSTRUCTABSA", "DS2", "合成预热阶段", "123")),
    ("instructabsa_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl",
     ("INSTRUCTABSA", "DS2", "gold 微调（最终）", "123")),
])


def load(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    detail_path = os.path.join(HERE, "2pct_逐轮明细.csv")
    with open(detail_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["backbone", "method", "seed", "说明", "file",
                    "epoch", "val_P", "val_R", "val_F1", "test_P", "test_R", "test_F1"])
        for name, (bb, meth, note, seed) in RUN_META.items():
            p = os.path.join(METRICS, name)
            if not os.path.exists(p):
                continue
            for r in load(p):
                val, test = r.get("val") or {}, r.get("test") or {}
                w.writerow([bb, meth, seed, note, name, r.get("epoch"),
                            round(100 * val.get("precision", 0), 2),
                            round(100 * val.get("recall", 0), 2),
                            round(100 * val.get("f1", 0), 2),
                            round(100 * test.get("precision", 0), 2),
                            round(100 * test.get("recall", 0), 2),
                            round(100 * test.get("f1", 0), 2)])

    lines = ["# 2%-shot（Res14）逐轮结果汇总", "",
             "由 `02_逐轮指标/*.jsonl` 自动生成；F1 为百分数（pair-level micro-F1）。",
             "「Test@bestVal」= 验证集选出的最佳轮在测试集上的 F1，即最终报告口径。", ""]
    order = ["TAG-BERT", "Paraphrase", "INSTRUCTABSA"]
    for bb in order:
        lines += [f"## {bb}", "",
                  "| 方法 | seed | 说明 | 轮数 | best Val F1 | Test@bestVal | 末轮 Val | 末轮 Test |",
                  "|---|---:|---|---:|---:|---:|---:|---:|"]
        for name, (b, meth, note, seed) in RUN_META.items():
            if b != bb:
                continue
            p = os.path.join(METRICS, name)
            if not os.path.exists(p):
                continue
            rows = load(p)
            if not rows:
                continue
            best = max(rows, key=lambda r: (r.get("val") or {}).get("f1", -1))
            last = rows[-1]
            lines.append("| {} | {} | {} | {} | {:.2f} | **{:.2f}** | {:.2f} | {:.2f} |".format(
                meth, seed, note, len(rows),
                100 * (best.get("val") or {}).get("f1", 0),
                100 * (best.get("test") or {}).get("f1", 0),
                100 * (last.get("val") or {}).get("f1", 0),
                100 * (last.get("test") or {}).get("f1", 0)))
        lines.append("")

    out = os.path.join(HERE, "2pct_结果汇总.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("wrote", detail_path)
    print("wrote", out)


if __name__ == "__main__":
    main()
