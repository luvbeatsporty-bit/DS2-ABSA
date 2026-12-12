# DS²-ABSA

**双流数据合成与标签精炼的少样本方面级情感分析**
Dual-Stream Data Synthesis with Label Refinement for Few-Shot Aspect-Based Sentiment Analysis

> 研究项目：以双流数据合成（Key-point-driven + Instance-driven）与标签精炼（Label Normalization + Noisy Self-Training）提升少样本 ABSA 性能。含三组正式实验与一个应用 Demo。
> 论文出处：ACL 2025（Long Papers，pp.15460–15478），ACL Anthology ID `2025.acl-long.752`，DOI `10.18653/v1/2025.acl-long.752`（https://aclanthology.org/2025.acl-long.752/ ，已核实）。原作者官方仓库自述为 "ACL 2025 Oral Paper"；ACL Anthology 页面本身不标注 Oral/Poster，故 Oral 以官方仓库声明为准。arXiv ID 未核实（arXiv 官方 API 按标题检索无结果）。详见 `docs/references/README.md`。
> 语言说明：README 以中文为主，英文项目名与技术名词保留。

---

## 1. 项目简介

DS²-ABSA 面向少样本场景下的方面级情感分析（ABSA）：标注数据稀缺、合成数据标签噪声高。项目通过两条互补的数据合成流扩充训练数据，并用规则归一化 + 噪声自训练迭代精炼合成标签，最终在 TAG-BERT、Paraphrase、INSTRUCTABSA 三个骨干上验证有效性。

**项目定位**：DS²-ABSA 是核心 NLP 研究项目；`demo/Restaurant-Insight/` 是基于其相关模型及推理能力开发的应用展示 Demo，不是项目主体。

## 2. 研究问题

- 少样本条件下，人工标注的 ABSA 数据不足，模型性能受限。
- 单纯数据增强存在覆盖单一、领域相关性弱、标签噪声高等问题。
- 关键问题：如何同时提升合成数据的**多样性**、**领域相关性**与**标签质量**。

## 3. DS²-ABSA 总体架构

整体流程：**双流数据合成 → 标签归一化 → 教师—学生噪声自训练迭代 → 下游 ABSA 训练**。架构图与实验图版权/来源待确认，暂未纳入本仓库（`figures/` 目录保留为空，发布时按需补充）。

```
种子评论 ─┬─ Key-point-driven 流（领域属性→评论→标签）──┐
          └─ Instance-driven 流（样本组合→选择性重构）──┤
                                                        ├→ 合并合成数据 → Label Normalization
                                                        │                 → Noisy Self-Training（迭代精炼）
                                                        └→ 精炼数据 + 金标 → TAG-BERT / Paraphrase / INSTRUCTABSA
```

## 4. Key-point-driven 方法（关键点驱动的数据合成）

目标：扩大属性覆盖与数据多样性。流程：

1. **Brainstorming**：领域属性探索（主体 subject、方面类别 aspect category、方面词 aspect term、观点词 opinion、情感 sentiment），见 `src/prompts/keypoint_driven.py`、`src/brainstorm_output/`。
2. **Attribute Prompting**：按分层属性组合提示生成评论，见 `src/utils_prompt/get_keypoint_prompts.py`。
3. **Synthetic Data (1)**：生成评论及 ABSA 标签。

## 5. Instance-driven 方法（实例驱动的数据合成）

目标：增强领域相关性，尽量保留原始标签信息。流程：

1. **Sample Combination**：从种子评论组合样本。
2. **Selective Reconstruction**：通过上下文保留（mask_generate）与方面保留进行选择性重构。
3. **Synthetic Data (2)**：生成与种子相关的新评论及标签。

实现见 `src/prompts/instance_driven.py`、`src/utils_prompt/get_instance_prompts.py`。合成执行入口：`src/scripts/generate_synthetic_data.py`（LLM 后端 `src/scripts/llm_backends.py`）。

## 6. Label Refinement 方法（标签精炼）

- **Label Normalization（规则式归一化）**：方面词位置匹配校验 + 模糊匹配修正（fuzzywuzzy + difflib），实现在 `src/postprocess/label_refine.py`（canonical 版本说明见 `docs/method/label_refine_版本说明.md`）。
- **Noisy Self-Training（噪声自训练）**：合成数据预热 → 金标微调得 teacher → teacher 打伪标签 → 标签精炼 → noisy student 训练 → 迭代（最多 3 iter，pnoise≈0.1）。执行脚本：`experiments/exp1_performance/scripts/` 下的 `train_iter0.sh`、`train_teacher_sft.sh`、`infer_for_self_training.sh`、`refine_and_train_iterk.sh`。

## 7. 正式实验标签体系（重要）

**三组正式实验的 TAG-BERT BIO 编码采用 7 类标签**，ID 0–6 依次为：

| ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| 标签 | O | B-NEG | I-NEG | B-NEU | I-NEU | B-POS | I-POS |

- 正式情感映射仅三种：`negative→NEG`、`neutral→NEU`、`positive→POS`（见 `src/utils/ABSATokenizer.py` 的 `SENTIMENT_TAG`）。
- **模型输出头保留 9 维**（`num_labels=9`，含 id 7/8 两个预留维度），这是给 Conflict 预留的结构，不等于正式训练使用了 9 类标签；7 类 BIO 编码与 9 维模型头是两个不同层面的设计。
- **Conflict 不参与正式 BIO 训练**：`SENTIMENT_TAG` 无 conflict，未知情感（含 conflict）在编码时被 `continue` 跳过、对应 token 保持 O，不会产生 B/I-CONFLICT。正式 7 类一致性由 `src/test_label_consistency.py` 验证（9 项通过）。
- **实验三为生成式文本预测**：预测 CSV 中可能出现 conflict 字符串，但正式 Table 5 指标采用 **3 类 macro-F1**（排除 conflict），详见 `experiments/exp3_label_quality/README.md`。
- 2026-12-06 在原数据集主目录所做的 9 类标签修改属于**后续本地诊断扩展**，不属于三组正式实验版本，未混入本仓库正式主线。

## 8. 实验一：主性能对比

Res14，2%-shot 与 5%-shot × 三骨干 × 三方法（Origin / MELM / DS²-ABSA），共 18 格。指标为 pair-level micro-F1，按 Val F1 选 best epoch 再报 Test F1。

**本地复现结果**（顺序 Origin / MELM / DS²-ABSA）：

| 骨干 | 2%-shot | 5%-shot |
|---|---|---|
| TAG-BERT | 39.69 / 45.91 / 57.79 | 49.40 / 54.19 / 59.50 |
| Paraphrase | 54.75 / 56.75 / 63.47 | 60.50 / 64.82 / 68.78 |
| INSTRUCTABSA | 63.25 / 65.60 / 69.40 | 68.19 / 68.42 / 70.54 |

2% 九组平均 57.40、5% 九组平均 62.70、十八组合计 60.05（论文 Table 2 分别为 57.42 / 63.66 / 60.54）。详见 `experiments/exp1_performance/README.md`、`results/performance/tables/`。

**种子口径（如实记录，未统一）**：6 格为 3 seeds（123/456/789），12 格为单 seed 123；PPT 曾写 42/123/2025，该组实际属于实验二。

## 9. 实验二：消融分析

Res14 2%-shot，三 seed **123 / 42 / 2025**，5 个变体：full / no-key / no-instance / no-normalization / no-noise。

**本地复现结果**（`results/ablation/tables/table4.csv`）：full 63.26、no-key 56.41、no-instance 63.48、no-normalization 63.07、no-noise 62.68。逐 seed 明细见 `teacher_scores.csv`。详见 `experiments/exp2_ablation/README.md`。

> **local_f1 / local_delta**：仅有历史绘图脚本与图片（`paper_only / historical_figure`），缺少独立可复核结果文件，未从图片反向生成数据，不作为本地复现结果。

## 10. 实验三：标签质量分析

DS²-ABSA(Paraphrase)，5%-shot，比较两路合成数据精炼前后的 Aspect/Sentiment Macro/Pair F1。

**本地复现结果**（Res14）：

| 方法 | Aspect F1 | Sentiment Macro-F1 | Pair F1 |
|---|---:|---:|---:|
| Key-point-driven | 62.48 | 63.88 | 53.90 |
| + 标签精炼 | 69.62 | 71.34 | 65.19 |
| Instance-driven | 81.39 | 86.53 | 75.39 |
| + 标签精炼 | 88.25 | 90.55 | 83.92 |

详见 `experiments/exp3_label_quality/README.md`、`results/label_quality/tables/report_table5.md`。

## 11. 技术栈

Python · PyTorch · Transformers · TAG-BERT（BERT+CRF）· T5 · TK-Instruct · XLM-R（MELM）· fuzzywuzzy · NLTK · spaCy · pandas/numpy ·（Demo：FastAPI + React + TypeScript + Vite + Recharts）。

## 12. 目录结构

```
DS2-ABSA/
├── README.md, LICENSE, requirements.txt, .gitignore
├── src/                       # 唯一一份核心源码
│   ├── brainstorm_output/     # Key-point 方法所需领域属性词表（核心依赖）
│   ├── model/ utils/ postprocess/ prompts/ utils_prompt/ scripts/
│   └── 入口 py（train_*/infer_*/absa_eval/test_label_consistency 等）
├── experiments/               # 三组实验：脚本、实验说明
│   ├── exp1_performance/ exp2_ablation/ exp3_label_quality/
├── configs/                   # 脱敏配置副本
├── results/                   # 三组实验结果（performance/ ablation/ label_quality/）
├── figures/                   # 预留目录（架构图/实验图版权待确认，当前为空）
├── data/                      # 仅 README 与获取说明（不含数据）
├── demo/Restaurant-Insight/   # 应用 Demo（后端+截图+说明；前端见公开链接）
└── docs/                      # method/ reproducibility/ references/
```

> 完整性核对用的内部审计文件（原始 SHA256 基线、脱敏清单等）已移出仓库、仅本地留存，不作为发布内容；有价值的版本说明见 `docs/method/`。

## 13. 环境安装

```bash
pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab
python -m spacy download en_core_web_sm
```

`requirements.txt` 已按用途分类标注（核心/标签精炼/评估/可选）；MELM 基线源码已从公开仓库隔离，其专用依赖 `tqdm` 不在本文件内，MELM 复现前置条件见 `docs/references/README.md`。Demo 的 FastAPI 等依赖单独见 `demo/Restaurant-Insight/backend/requirements.txt`。数据、权重与合成所需 API Key 按 `data/README.md` 自行准备（本仓库不含这些数据与密钥）。

> 安装与运行命令均标记为**待环境配置后验证**：本阶段仅做静态检查，未在新环境实际执行安装/训练。

## 14. 运行方法

所有 Python 入口以 `src/` 为根（内部 import 为 `from utils.*` 等）：

```bash
cd src
python train_tag_bert.py --help          # 其余 train_*.py / infer_*.py 同理
```

实验脚本见各 `experiments/exp*/scripts/`；历史脚本中的服务器路径为脱敏占位符，复现时须替换为本地路径（见 `docs/reproducibility/README.md`、`docs/references/路径脱敏说明.md`）。

## 15. 实验复现说明

- 三组实验的执行入口、种子口径、选轮协议、结果核对方式见 `docs/reproducibility/README.md` 与各实验 README。
- **结果区分**：「本地实验结果」= 本仓库 `results/` 下的复现值；「论文展示结果」= 各报告中的「论文 Table 2/5」列；`paper_only/historical_figure` = 旧图/无本地可复核来源，均已在报告中标注。
- 本仓库整理过程未重新计算或修改任何正式实验数据。

## 16. Restaurant Insight Demo

`demo/Restaurant-Insight/` 是基于本项目相关模型的应用展示 Demo，**非研究主体**：

- 复用核心 TAG-BERT 代码结构（`model.BertForSL` / `utils.ABSATokenizer` / `utils.tagging`）。
- 使用独立训练的 E3-A 四分类 checkpoint（不随仓库发布）。
- **不直接执行三组正式实验，也不将 Demo 推理结果包装为研究结果。** 详见 `demo/Restaurant-Insight/README.md`。
- 前端源码已独立开源：**https://github.com/luvbeatsporty-bit/restaurant-insight-frontend**（本仓库未修改其历史，仅通过链接与截图集成）。

## 17. 数据集、模型及参考文献

- 数据集：Lap14/Res14/Res15/Res16（SemEval，按各自许可）；2%/5% 划分来自官方 release；本仓库不打包原始数据。
- 模型权重：`bert-base-uncased`、`t5-base`、`tk-instruct-large-def-pos`、XLM-R-base、E3-A checkpoint 均按官方来源获取，不入库。
- 许可：研究代码沿用原项目 **MIT License, Copyright (c) 2025 Hongling Xu et al.**（见 `LICENSE`）；第三方数据与模型遵守各自许可，详见 `data/README.md`、`docs/references/README.md`。
- 第三方代码（MELM 基线）：MELM 官方实现（ACL 2022，`2022.acl-long.160`，DOI `10.18653/v1/2022.acl-long.160`）的 ABSA 改造副本因上游仓库**无任何 LICENSE 声明**，已按人工决定整体移出公开仓库、仅本地隔离留存；本仓库不再分发该源码。上游地址与复现前置条件见 `docs/references/README.md`。实验一的 MELM 基线正式结果仍完整保留（结果文件的保留不代表 MELM 源码也被授权分发）。
- 论文：ACL 2025 `2025.acl-long.752`，DOI `10.18653/v1/2025.acl-long.752`（已核实）；Oral 为官方仓库自述，arXiv ID 未核实（详见 `docs/references/README.md`）。
