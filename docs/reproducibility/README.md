# 实验复现说明

> 复现前请先按 `data/README.md` 准备数据集与模型权重（本仓库不含这些数据与权重）。所有路径配置请按本地环境设置，不要用仓库中的占位符直接运行。

## 环境

- Python 3.8+，PyTorch（CPU / CUDA / Apple MPS 均可），依赖见根目录 `requirements.txt`。
- 额外下载：`nltk.download('punkt')`、`python -m spacy download en_core_web_sm`。
- LLM 合成需 API Key：`export OPENAI_API_KEY=...`（仓库不含密钥）。

## 代码结构约定

所有 Python 入口以 `src/` 为根运行（内部 import 为 `from utils.*` / `from model.*` / `from postprocess.*`）：

```bash
cd src
# 例：训练 TAG-BERT
python train_tag_bert.py --help
```

## 三组实验

### 实验一：主性能对比

- 执行脚本：`experiments/exp1_performance/scripts/`（含 2%/5%、三方法、三骨干的训练与队列脚本）。
- 种子口径：详见 `experiments/exp1_performance/README.md`——6 格为 3 seeds（123/456/789），12 格为单 seed 123；**不统一改成 42/123/2025**。
- 选轮：按 Val F1 选 best epoch，再报 Test F1。
- 结果核对：`results/performance/tables/表2_总表.md`，由 `results/performance/tables/final_matrix.py` 从逐轮指标重算。

### 实验二：消融分析

- 执行：`experiments/exp2_ablation/scripts/run_ablation.py`、`refine_and_train_iterk.sh`。
- 5 变体 × 3 seed（123/42/2025），配置见 `configs/ablation_config.json`。
- 结果：`results/ablation/tables/`（table4.csv、teacher_scores.csv）。
- `local_f1/local_delta` 为 `paper_only / historical_figure`，无本地可复核结果文件。

### 实验三：标签质量分析

- 执行：`experiments/exp3_label_quality/scripts/`（eval_table5.py、score_alignment.py、run_table5_alignment.sh 等）。
- 5%-shot，Paraphrase 骨干，Lap14/Res14，3 指标（Aspect/Sentiment Macro/Pair F1），精炼前后对比。
- 结果：`results/label_quality/tables/report_table5.md`（= report_alignment.md）。
- 指标口径：Senti 仅统计边界召回成功的 aspect。

## 标签精炼循环（贯穿三组）

`experiments/exp1_performance/scripts/train_iter0.sh` → `train_teacher_sft.sh` → `infer_for_self_training.sh` → `refine_and_train_iterk.sh`（调用 `src/postprocess/label_refine.py`，canonical 版本说明见 `docs/method/label_refine_版本说明.md`）。核心方法 Python 脚本（数据合成、评估、MELM 转换、汇总）位于 `src/scripts/`。

## Restaurant Insight Demo

见 `demo/Restaurant-Insight/README.md`：复用 TAG-BERT 代码结构 + 独立 E3-A checkpoint，不执行三组实验，前端源码见其公开仓库链接。

## 说明

历史脚本中的 `cd ${AUTODL_TMP}/...`、模型路径等为脱敏占位符（见 `docs/references/路径脱敏说明.md`），仅为归档，复现时须替换为本地实际路径；本仓库未运行任何训练，脚本以原样归档保留。
