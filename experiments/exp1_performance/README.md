# 实验一：主性能对比（Performance Comparison）

Res14 数据集，2%-shot 与 5%-shot 两档 × 三骨干（TAG-BERT / Paraphrase / INSTRUCTABSA）× 三方法（Origin / MELM / DS²-ABSA），共 18 格。

## 评测口径（来自实际报告，未改动）

- 指标：pair-level micro-F1（aspect–polarity 对级）。这是**二元对的 micro 平均**，不是 4 类情感分类的 macro 结果，不应被解读为「4 类分类」指标。
- 选轮：按 Val F1 选最佳 epoch，再报该 epoch 的 Test F1（论文协议）。
- 数据：Res14 gold 子集，2% = 49 条（过滤全 O 后 34 条参与 SFT）、5% = 122 条（过滤后 76 条）。

## 标签体系（正式 7 类 BIO）

- TAG-BERT 正式 BIO 编码为 7 类（O + B/I × NEG/NEU/POS），见 `src/utils/data_utils.py` 与 `src/test_label_consistency.py`（9 项测试通过）。
- 模型输出头保留 9 维是 Conflict 预留结构，不等于正式训练使用 9 类；Conflict 在编码时被跳过，不参与正式 BIO 训练。实验一推理 CSV 的预测列无 conflict。
- MELM baseline 的源码已因上游许可不明确而整体隔离（见 `docs/references/README.md`）；下表 MELM 一列为**已保留的正式实验结果**，不代表本仓库仍分发 MELM 源码。

## 随机种子与重复次数（如实记录，未做统一）

> 任务要求：如实写明每组结果的实际种子与重复次数，不统一改成 42/123/2025。原始结果来自 `results/performance/tables/表2_总表.md`、`表2_最终结果与配置_2pct_5pct.md` 与 `02_逐轮指标/` 现场重算。

### 2%-shot（9 格）

| 骨干 | Origin | MELM | DS²-ABSA |
|---|---|---|---|
| TAG-BERT | 39.69（3 seeds: 123/456/789） | 45.91（3 seeds: 123/456/789） | 57.79（单 seed 123） |
| Paraphrase | 54.75（单 seed 123） | 56.75（3 seeds: 123/456/789） | 63.47（单 seed 123） |
| INSTRUCTABSA | 63.25（3 seeds: 123/456/789） | 65.60（3 seeds: 123/456/789） | 69.40（单 seed 123） |

### 5%-shot（9 格）

| 骨干 | Origin | MELM | DS²-ABSA |
|---|---|---|---|
| TAG-BERT | 49.40（3 seeds: 123/456/789） | 54.19（单 seed 123） | 59.50（单 seed 123） |
| Paraphrase | 60.50（单 seed 123） | 64.82（单 seed 123） | 68.78（单 seed 123） |
| INSTRUCTABSA | 68.19（单 seed 123） | 68.42（单 seed 123） | 70.54（单 seed 123） |

- 18 格中 6 格为 3-seed 平均（种子 **123/456/789**），其余 12 格为单 seed **123**。
- PPT 中曾写「42/123/2025」：经核对，该组种子实际属于实验二消融；本实验未使用 42/2025。此处按实际记录保留，不改写历史结果。

## 主要结果（本地复现值，均与 PPT 展示值一致）

- 2%-shot 九组平均 57.40（论文 Table 2 为 57.42）。
- 5%-shot 九组平均 62.70（论文 63.66）。
- 十八组合计 60.05（论文 60.54）。
- DS²-ABSA 分阶段（best Test F1）与各组 P/R、与论文差值见 `results/performance/tables/` 下两个总表报告。

## 文件索引

| 内容 | 位置 |
|---|---|
| 表2 总表 / 最终配置报告 | `results/performance/tables/表2_总表.md`、`summary_2pct/表2_最终结果与配置_2pct_5pct.md` |
| 逐轮指标（JSONL，重算来源） | `results/performance/{2shot,5shot}/metrics/` |
| 原始训练日志 | `results/performance/{2shot,5shot}/logs/` |
| 实验报告 | `results/performance/reports/` |
| 逐轮明细/选轮口径对比 | `results/performance/epoch_details/` |
| 训练与队列脚本 | `scripts/` |
| 汇总重算脚本 | `src/summarize_all_results.py`、`src/scripts/summarize_*.py` |

## 已知遗留（来自原报告 §7，未改动）

- 5% TAG-BERT 三格偏低 2.2~3.2 分：MELM/DS² 仍是早期批次（LR 5e-6、单 seed、未过滤全 O），未重跑。
- TAG-BERT 的 DS² 第 ② 阶段仍用 LR 5e-6。
- 13 格为单 seed，±2~4 分波动足以吞掉多数 1 分级的差值。
