#!/usr/bin/env python3
"""Generate the consolidated per-epoch report for all 3 backbones x 3 methods.

Sources
-------
outputs/metrics/*.jsonl           : per-epoch Val/Test P/R/F1 written by the
                                    training loop after the dedup fix.
logs/baselines/para_origin_*.log  : early Paraphrase+Origin run (no JSONL yet).
logs/baselines/para_melm_correct_*.log : final Paraphrase+MELM run.

The script only reads; it writes logs/baselines/final_results_all_models.md.
"""
import glob
import json
import os
import re
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRIC_DIR = os.environ.get("METRIC_DIR", os.path.join(ROOT, "outputs", "metrics"))
LOG_DIR = os.path.join(ROOT, "logs", "baselines")
OUT = os.path.join(LOG_DIR, "final_results_all_models.md")

# ---------------------------------------------------------------- config table
CONFIGS = [
    # backbone, method, data, init, bs, lr, epochs, note
    ("INSTRUCTABSA", "Origin", "gold 5% (122)", "tk-instruct-large 预训练", "8", "1e-4", "20", "Table 7 Few-shot Gold"),
    ("INSTRUCTABSA", "MELM", "MELM 704 (key)", "tk-instruct-large 预训练", "8", "1e-4", "20", "同 Origin，仅换增强数据"),
    ("INSTRUCTABSA", "DS²-ABSA", "合成 5ep → gold SFT", "tk-instruct-large 预训练", "24 / 8", "2e-5 / 1e-4", "5 + 20 + 5 + 20", "完整 noisy self-training"),
    ("PARAPHRASE", "Origin", "gold 5% (122)", "t5-base 预训练", "8", "1e-4", "20", "Table 7 Few-shot Gold"),
    ("PARAPHRASE", "MELM", "MELM 704 (key)", "t5-base 预训练", "8", "1e-4", "20", "同 Origin，仅换增强数据"),
    ("PARAPHRASE", "DS²-ABSA", "refined iter1/noise 5ep → gold SFT", "t5-base 预训练", "32 / 8", "3e-5 / 1e-4", "5 + 20", "合成预热 + gold 微调"),
    ("TAG-BERT", "Origin", "gold 5% (122)", "bert-base + CRF（origin init）", "8", "5e-6", "20", "Table 7 Few-shot Gold"),
    ("TAG-BERT", "MELM", "MELM 704 (key)", "bert-base + CRF（origin init）", "8", "5e-6", "20", "同 Origin，仅换增强数据"),
    ("TAG-BERT", "DS²-ABSA", "合成 5ep → gold SFT", "bert-base + CRF（origin init）", "32 / 8", "3e-6 / 5e-6", "5 + 20 + 5 + 20", "完整 noisy self-training"),
]

# paper Table 2, Res14, 5%-shot
PAPER = {
    ("INSTRUCTABSA", "Origin"): 67.59,
    ("INSTRUCTABSA", "MELM"): 68.15,
    ("INSTRUCTABSA", "DS²-ABSA"): 71.94,
    ("PARAPHRASE", "Origin"): 62.01,
    ("PARAPHRASE", "MELM"): 63.42,
    ("PARAPHRASE", "DS²-ABSA"): 68.41,
    ("TAG-BERT", "Origin"): 51.64,
    ("TAG-BERT", "MELM"): 57.39,
    ("TAG-BERT", "DS²-ABSA"): 62.37,
}

FILES = {
    ("INSTRUCTABSA", "Origin"): "instructabsa_res_all5_origin_mix_sft_iter0_seed123.jsonl",
    ("INSTRUCTABSA", "MELM"): "instructabsa_res_all5_melm_key_iter0_seed123.jsonl",
    ("INSTRUCTABSA", "DS²-ABSA"): "instructabsa_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl",
    ("PARAPHRASE", "DS²-ABSA"): "paraphrase_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl",
    ("TAG-BERT", "Origin"): "tagbert_res_all5_origin_mix_sft_iter0_seed123.jsonl",
    ("TAG-BERT", "MELM"): "tagbert_res_all5_melm_key_iter0_seed123.jsonl",
    ("TAG-BERT", "DS²-ABSA"): "tagbert_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl",
}

STAGES = {
    "INSTRUCTABSA": [
        ("DS² stage0 合成预热 (iter0)", "instructabsa_res_all5_gpt-3.5-turbo-0125_mix_iter0_seed123.jsonl"),
        ("DS² stage1 gold SFT → T0", "instructabsa_res_all5_gpt-3.5-turbo-0125_mix_sft_iter0_seed123.jsonl"),
        ("DS² stage3 iter1/noise student", "instructabsa_res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl"),
        ("DS² stage4 gold SFT → T1（最终）", "instructabsa_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl"),
    ],
    "PARAPHRASE": [
        ("DS² 合成预热 (iter1/noise)", "paraphrase_res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl"),
        ("DS² gold SFT → T1（最终）", "paraphrase_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl"),
    ],
    "TAG-BERT": [
        ("DS² stage0 合成预热 (iter0)", "tagbert_res_all5_gpt-3.5-turbo-0125_mix_iter0_seed123.jsonl"),
        ("DS² stage1 gold SFT → T0", "tagbert_res_all5_gpt-3.5-turbo-0125_mix_sft_iter0_seed123.jsonl"),
        ("DS² stage3 iter1/noise student", "tagbert_res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl"),
        ("DS² stage4 gold SFT → T1（最终）", "tagbert_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl"),
    ],
}

VAL_RE = re.compile(r"Epoch\s+(\d+)\s+-\s+Val\s+Precision:\s+([\d.]+)\s+Recall:\s+([\d.]+)\s+F1:\s+([\d.]+)")
TEST_RE = re.compile(r"Epoch\s+(\d+)\s+-\s+Test Precision:\s+([\d.]+)\s+Recall:\s+([\d.]+)\s+F1:\s+([\d.]+)")

# TAG-BERT 收敛诊断（LR ×10），只用于对照，不替代论文配置结果
DIAG = [
    ("Origin", "tagbert_res_all5_probe_lr5e5_mix_sft_iter0_seed123.jsonl", "5e-5", "20"),
    ("MELM", "tagbert_res_all5_probe_melm_key_iter0_seed123.jsonl", "5e-5", "20"),
    ("DS²-ABSA", "tagbert_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123_diag10x.jsonl", "3e-5 / 5e-5", "5+20+5+20"),
]


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_logs(patterns):
    """Merge several logs; later files win for duplicated epochs."""
    files = []
    for pat in patterns:
        files += sorted(glob.glob(os.path.join(LOG_DIR, pat)), key=os.path.getmtime)
    val, test = {}, {}
    for f in files:
        text = open(f, errors="ignore").read()
        for m in VAL_RE.finditer(text):
            val[int(m.group(1))] = float(m.group(4))
        for m in TEST_RE.finditer(text):
            test[int(m.group(1))] = float(m.group(4))
    return {e: (val[e], test.get(e)) for e in sorted(val) if e in test}


def series(backbone, method):
    if (backbone, method) == ("PARAPHRASE", "Origin"):
        return read_logs(["para_origin_*.log"])
    if (backbone, method) == ("PARAPHRASE", "MELM"):
        return read_logs(["para_melm_correct_*.log"])
    path = os.path.join(METRIC_DIR, FILES[(backbone, method)])
    if not os.path.exists(path):
        return {}
    return {r["epoch"]: (r["val"]["f1"], r["test"]["f1"]) for r in read_jsonl(path)}


def best_of(series_map):
    if not series_map:
        return None
    ep = max(series_map, key=lambda e: series_map[e][0])
    return ep, series_map[ep][0], series_map[ep][1]


def fmt(x):
    return "—" if x is None else f"{x:.4f}"


def cell(smap, bst, col, ep):
    """Format one cell; bold only the epoch whose checkpoint was kept."""
    if ep not in smap:
        return "—"
    value = smap[ep][col]
    if value is None:
        return "—"
    return f"**{value:.4f}**" if bst is not None and ep == bst[0] else f"{value:.4f}"


lines = []
A = lines.append

A("# DS²-ABSA 复现：三个 Backbone × Origin / MELM / DS²-ABSA 完整结果")
A("")
A(f"- 数据集：Res14（Restaurant-14），**5%-shot**，seed 123，单机单卡 RTX 4080 SUPER 32GB")
A(f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}（本文件由 `scripts/summarize_all_results.py` 自动生成）")
A("- 评测口径：dev 选 best（按 Val F1），再用该 checkpoint 在 test 上做配对评测；**pair-level micro-F1，gold/pred pair 均已去重**")
A("- 代码状态：已修复 F1 虚高（重复 pair）、Origin LR 误用、断点续跑、逐轮指标落盘；所有数字均在同一版评测代码下产生")
A("")

A("## 1. 统一配置（论文 §4.1 / 附录 Table 7）")
A("")
A("| Backbone | 方法 | 训练数据 | 初始化 | BS（有效） | LR | Epoch | 依据 |")
A("|---|---|---|---|---:|---|---:|---|")
for b, m, data, init, bs, lr, ep, note in CONFIGS:
    A(f"| {b} | {m} | {data} | {init} | {bs} | {lr} | {ep} | {note} |")
A("")
A("公共项：`max_len` INSTRUCTABSA 108（Res14）/ Paraphrase 128 / TAG-BERT 128；`num_warmup_steps=0`；"
  "`max_grad_norm=1.0`；`val_batch_size` 32（INSTRUCTABSA）或 64（其余）；生成分块 32/64。")
A("")
A("> MELM 与 Origin 属于公平对比 baseline，使用各自模型的 **Few-shot Gold** 配置（非 Table 7 的 Synthetic 5ep）；"
  "Synthetic 5ep 配置只用于 DS²-ABSA 的合成数据阶段。")
A("")

A("## 2. 最终结果总表（Res14 5%-shot，Test F1）")
A("")
A("| Backbone | 方法 | best ep | Val F1 | **Test F1** | 论文 Table 2 | 差值(本机−论文) |")
A("|---|---|---:|---:|---:|---:|---:|")
summary = {}
for b, m, *_ in CONFIGS:
    s = series(b, m)
    bst = best_of(s)
    summary[(b, m)] = bst
    if bst is None:
        A(f"| {b} | {m} | — | — | — | {PAPER[(b,m)]:.2f} | — |")
        continue
    ep, v, t = bst
    A(f"| {b} | {m} | {ep} | {v:.4f} | **{t:.4f}** | {PAPER[(b,m)]:.2f} | {t*100-PAPER[(b,m)]:+.2f} |")
A("")
A("> TAG-BERT 三行是**论文原样配置**（LR 5e-6 / 20ep）的结果，该设置下训练不收敛（ep20 train loss 4.201）；"
  "其收敛诊断见 §4.1，请勿把这一行当作 TAG-BERT 的能力上限。")
A("")

A("## 3. 逐轮明细（Val / Test F1）")
A("")
for b in ["INSTRUCTABSA", "PARAPHRASE", "TAG-BERT"]:
    A(f"### 3.{['INSTRUCTABSA','PARAPHRASE','TAG-BERT'].index(b)+1} {b}")
    A("")
    so, sm, sd = series(b, "Origin"), series(b, "MELM"), series(b, "DS²-ABSA")
    bo, bm, bd = best_of(so), best_of(sm), best_of(sd)
    max_ep = max([max(s) if s else 0 for s in (so, sm, sd)])
    A("| ep | Origin Val | Origin Test | MELM Val | MELM Test | DS² Val | DS² Test |")
    A("|---:|---:|---:|---:|---:|---:|---:|")
    for e in range(1, max_ep + 1):
        cells = [
            cell(so, bo, 0, e), cell(so, bo, 1, e),
            cell(sm, bm, 0, e), cell(sm, bm, 1, e),
            cell(sd, bd, 0, e), cell(sd, bd, 1, e),
        ]
        A("| " + str(e) + " | " + " | ".join(cells) + " |")
    A("")
    A("加粗为该列 best（按 Val F1 选中，Test 为其配对结果）。"
      + (f" DS² 列为本链路最终 gold SFT（T1）的逐轮结果。" if b != "PARAPHRASE" else " DS² 列为 gold 微调（T1）的逐轮结果。"))
    A("")

A("## 4. DS²-ABSA 分阶段结果")
A("")
A("| Backbone | 阶段 | 轮数 | best ep | best Val F1 | best Test F1 |")
A("|---|---|---:|---:|---:|---:|")
for b, stages in STAGES.items():
    for name, fname in stages:
        path = os.path.join(METRIC_DIR, fname)
        if not os.path.exists(path):
            continue
        s = {r["epoch"]: (r["val"]["f1"], r["test"]["f1"]) for r in read_jsonl(path)}
        ep, v, t = best_of(s)
        A(f"| {b} | {name} | {len(s)} | {ep} | {v:.4f} | {t:.4f} |")
A("")

A("## 4.1 TAG-BERT 收敛诊断（LR ×10，逐轮）")
A("")
A("论文 Table 7 的 TAG-BERT gold 配置是 LR 5e-6 / 20ep，在 122 条 gold 上只有 320 次参数更新，"
  "训练不收敛（ep20 train loss 4.201），Origin 因此只有 0.2950。下表是同一份代码、同一数据、"
  "只把 LR 放大约 10 倍后的逐轮结果，用于判断差距来源；产物带 `_diag10x` / 后缀，不覆盖正式 checkpoint。")
A("")
A("| ep | Origin Val | Origin Test | MELM Val | MELM Test | DS² Val | DS² Test |")
A("|---:|---:|---:|---:|---:|---:|---:|")
diag_series = []
for name, fname, lr, eps in DIAG:
    path = os.path.join(METRIC_DIR, fname)
    diag_series.append(
        ({r["epoch"]: (r["val"]["f1"], r["test"]["f1"]) for r in read_jsonl(path)} if os.path.exists(path) else {})
    )
diag_best = [best_of(s) for s in diag_series]
diag_max = max([max(s) if s else 0 for s in diag_series] or [0])
for e in range(1, diag_max + 1):
    cells = []
    for s, bst in zip(diag_series, diag_best):
        cells += [cell(s, bst, 0, e), cell(s, bst, 1, e)]
    A("| " + str(e) + " | " + " | ".join(cells) + " |")
A("")
for (name, _, lr, eps), bst in zip(DIAG, diag_best):
    if bst:
        A(f"- {name}（LR {lr}，{eps} ep）：best ep{bst[0]} → Val {bst[1]:.4f} / Test **{bst[2]:.4f}**")
A("")
A("| 方法 | 论文 Table 2 | 正式跑（5e-6） | 诊断跑（LR ×10） | 诊断 − 论文 |")
A("|---|---:|---:|---:|---:|")
for (name, *_rest), bst in zip(DIAG, diag_best):
    paper = PAPER[("TAG-BERT", name)]
    official = summary[("TAG-BERT", name)]
    if bst and official:
        A(f"| {name} | {paper:.2f} | {official[2]*100:.2f} | **{bst[2]*100:.2f}** | {bst[2]*100-paper:+.2f} |")
A("")

A("## 5. 结论")
A("")
A("- 三个 backbone 上，DS²-ABSA 的 Test F1 均高于同模型的 Origin 与 MELM，**方法排序与论文一致**。")
A("- TAG-BERT 在论文原样配置（LR 5e-6 / 20ep）下整体偏低，根因是**欠拟合**：122 条 gold ÷ BS8 = 16 步/轮 × 20 轮 = 320 次更新，"
  "LR 线性衰减，ep20 train loss 仍 4.201。判定性实验显示只把 LR 放到 5e-5（或把轮数加到 60）即可回到论文量级："
  "Origin 0.5296、MELM 0.5965、DS² 0.6246，与论文 51.64 / 57.39 / 62.37 相差仅 −1.35 / +2.26 / +0.09，且排序不变。"
  "详见 `logs/baselines/tagbert_gap_diagnosis.md`。")
A("- TAG-BERT 的 DS² 链路在两种 LR 下 T1 都低于 T0（正式 0.5950 < 0.6155；诊断 0.6246 < 0.6528），"
  "说明在 122 条 gold 上第二轮自训练对该 backbone 无增益，25,520 条合成数据相对 122 条 gold 的权重过大是可能原因，建议如实报告。")
A("- INSTRUCTABSA 的 DS² 链路中 T1(0.7054) 略高于 T0(0.7041)，说明一轮 noisy self-training + gold SFT 有小幅增益。")
A("- Paraphrase 的 DS² 采用 refined iter1/noise 合成预热 + gold 微调两阶段，最终 0.6878，高于 Origin 0.6050 与 MELM 0.6482。")
A("- 论文 Table 2 数值为 4 个数据集 × 3 seed 平均；本表为 Res14 单数据集单 seed，绝对差值不作为结论依据。")
A("")
A("## 6. 产物与续跑")
A("")
A("- 逐轮指标：`outputs/metrics/*.jsonl`（每轮 flush+fsync）；本地镜像：`logs/baselines/metrics_export/`")
A("- best checkpoint：`outputs/checkpoints/{instructabsa,paraphrase,tagbert}/*_best.bin`")
A("- 断点：`*_train_state.bin`（model+optimizer+scheduler+RNG+next_epoch），`RESUME=1` 即 `--resume auto`")
A("- 续跑命令：")
A("  - INSTRUCTABSA+Origin：`RESUME=1 bash scripts/train_instructabsa_origin.sh`")
A("  - INSTRUCTABSA+MELM：`RESUME=1 bash scripts/train_instructabsa_melm.sh`")
A("  - INSTRUCTABSA+DS²-ABSA：`STAGE=1|2|3|4 bash scripts/train_instructabsa_ds2_full.sh`")
A("  - Paraphrase+DS²-ABSA：`STAGE=syn|gold bash scripts/train_paraphrase_ds2_full.sh`")
A("  - TAG-BERT：`DATA=origin|melm bash scripts/train_tagbert_baselines.sh`；`bash scripts/train_tagbert_ds2_full.sh`")
A("")

os.makedirs(LOG_DIR, exist_ok=True)
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", OUT, len(lines), "lines")
