# 参考文献与资源

## 论文

- **DS2-ABSA: Dual-Stream Data Synthesis with Label Refinement for Few-Shot Aspect-Based Sentiment Analysis**
- 发表：ACL 2025（Long Papers），ACL Anthology ID `2025.acl-long.752`，pp.15460–15478
- 链接：https://aclanthology.org/2025.acl-long.752/
- 作者：Hongling Xu, Yice Zhang, Qianlong Wang, Ruifeng Xu（已核实）
- DOI：`10.18653/v1/2025.acl-long.752`（已核实，取自 ACL Anthology 官方页面）
- Oral：原作者官方 GitHub README 自述为 "ACL 2025 Oral Paper"；**ACL Anthology 官方页面未标注 Oral/Poster**（该站不提供 presentation type 字段）。故"Oral"仅有官方仓库自述依据，非 Anthology 官方标注。
- arXiv ID：**未核实**。arXiv 官方 API 按精确标题与 "DS2-ABSA" 检索均无结果；ACL Anthology 页面亦未给出 arXiv 链接。不填写任何推测 ID。

## 原始实现与数据

- 官方仓库：论文 ACL Anthology 页面所列 GitHub（原始 README 见 `demo/Restaurant-Insight/docs/original_app_README.md` 与历史归档；本仓库的 MIT LICENSE 保留原作者版权声明 Copyright (c) 2025 Hongling Xu et al.）
- 中文译本、汇报 PPT、实验报告为本地整理材料，未随仓库发布。

## 相关方法/模型（本项目调用或对比，版权归原作者）

| 名称 | 说明 |
|---|---|
| TAG-BERT | 序列标注式 ABSA 骨干，`bert-base-uncased` 初始化 |
| Paraphrase (T5) | seq2seq ABSA 骨干，`t5-base` |
| InstructABSA | instruction-tuned seq2seq，`tk-instruct-large-def-pos` |
| MELM | 标签线性化 + masked entity prediction 的数据增强基线（ACL 2022, Anthology `2022.acl-long.160`, DOI `10.18653/v1/2022.acl-long.160`，已核实）。官方仓库 `https://github.com/RandyZhouRan/MELM` 无 LICENSE。**本仓库不再分发其源码及 ABSA 改造副本**（已整体隔离，仅本地留存）。实验一 MELM 正式结果仍保留在 `results/`，结果保留不代表源码被授权分发。 |

## MELM 基线复现前置条件（源码未随仓库分发）

- 上游项目：https://github.com/RandyZhouRan/MELM （最新可见 commit `662c6dc`，2022-06-18）。
- 论文：Qin et al., ACL 2022，Anthology `2022.acl-long.160`，DOI `10.18653/v1/2022.acl-long.160`。
- 许可：上游仓库未发现任何 LICENSE/NOTICE，无法确认可再分发许可；本仓库**不自行判断其代码为 MIT 或可公开分发**。
- 复现方式：请用户自行获取上游代码，并自行核对其使用与再分发条件。该管线额外依赖 `tqdm` 与 `XLM-R-base`；`tqdm` 已从本仓库核心 `requirements.txt` 移除（仅供外部 MELM 管线使用）。
- 转换/适配脚本（`convert_absa_to_conll.py` 等）与上游模块强耦合，随源码一并隔离，不在本仓库保留。
- 历史报告路径说明：`results/performance/reports/2pct_INSTRUCTABSA_MELM_官方管线_最终.md` 中出现的 `${AUTODL_TMP}/MELM_official` 是 2026-11-24 实验期间服务器环境的工作路径，仅属历史实验环境记录；它不代表当前公开仓库包含 MELM 源码。MELM 上游源码未随本仓库分发，用户需自行从上游获取并核实其使用条件；保留历史实验结果不等于获得 MELM 源码再分发授权。
| SemEval ABSA (Lap14/Res14/Res15/Res16) | few-shot 实验数据集，按各自许可使用 |

## 使用声明

- 本仓库研究代码沿用原项目 MIT 许可；第三方模型、数据集遵守各自许可。
- 实验数值均来自本地复现报告与日志，与论文展示值区分标注（见各实验 README）。
- `paper_only / historical_figure` 标记的图表不构成本地复现结果。
