# 实验三：标签质量分析（Label Quality）

DS²-ABSA(Paraphrase)，5%-shot，Lap14 与 Res14 两个领域。评估 Key-point-driven 与 Instance-driven 两路合成数据在标签精炼前后的对齐质量。

## 预测形式与 conflict 说明

- 实验三为**生成式文本预测**（Paraphrase / T5），模型输出 `方面:情感` 文本串；逐样本预测 CSV 中**可能出现 `conflict` 字符串**（来自合成文本或生成结果）。
- 预测中出现 conflict **不代表**正式指标采用 4 类：`eval_table5.py` 虽可输出 4-class 与 3-class 两种 macro-F1，但正式 Table 5 采用 **3 类 macro-F1**（negative/neutral/positive，排除 conflict）。
- 这与 TAG-BERT 正式 7 类 BIO 编码（Conflict 被跳过）的口径一致；详见 `results/label_quality/tables/report_table5.md` 与 `docs/PHASE3_6_标签体系与MELM隔离审计报告.md`。

## 指标口径（原始，未改）

- Aspect F1：方面词边界 F1。
- Sentiment Macro-F1：仅统计边界被成功召回的 aspect 的三类 macro-F1（论文 Table 5 条件口径，缺失 aspect 不计入）。
- Pair F1：aspect–sentiment 对级 F1。

## 主要结果（本地复现值，与 PPT 展示值一致）

Res14：

| 方法 | Aspect F1 | Sentiment Macro-F1 | Pair F1 |
|---|---:|---:|---:|
| Key-point-driven | 62.48 | 63.88 | 53.90 |
| Key-point-driven + 标签精炼 | 69.62 | 71.34 | 65.19 |
| Instance-driven | 81.39 | 86.53 | 75.39 |
| Instance-driven + 标签精炼 | 88.25 | 90.55 | 83.92 |

Lap14 全套数值与「与论文差值」「论文三条论断是否成立」分析见 `results/label_quality/tables/report_table5.md`（= `report_alignment.md`）。

> 记录的原报告舍入差异：key 流 Res14 Pair 提升展示值 65.19 − 53.90 = +11.29（叙述文字曾写 +11.28）。此处沿用展示值，未改动正式数据。

## 文件索引

| 内容 | 位置 |
|---|---|
| 结果报告（本地复现 vs 论文） | `results/label_quality/tables/report_table5.md`、`report_alignment.md` |
| 对齐指标明细 | `results/label_quality/tables/alignment_metrics.jsonl`、`table5_metrics.jsonl` |
| 逐样本预测 CSV（8 个，合成文本，可复核） | `results/label_quality/tables/{lap,res}_{key,ins}_iter{0,1}.csv` |
| 运行进度/状态 | `results/label_quality/logs/` |
| 评估脚本 | `scripts/eval_table5.py`、`score_alignment.py` |
| 执行脚本 | `scripts/run_table5.sh`、`run_table5_alignment.sh`、`supervise_table5.sh` |

## 说明

所有指标与统计口径逐字节复制自原始归档，未重新计算或修改。逐样本预测 CSV 含合成评论文本，作为实验三可复核证据保留（约 24 MB）。
