# 实验二：消融分析（Ablation Study）

Res14 2%-shot，iter1，三随机种子 **123 / 42 / 2025**（实验二种子口径，勿与实验一的 123/456/789 混淆）。

## 标签体系（正式 7 类 BIO）

- 实验二正式实现采用 7 类 BIO 编码（O + B/I × NEG/NEU/POS），与实验一一致（`src/utils/data_utils.py`、`src/test_label_consistency.py`）。模型输出头 9 维为 Conflict 预留结构，不代表使用 9 类标签。
- 消融 trainer 使用生成式基线（instructabsa/t5），标签以文本形式处理；数值口径沿用各变体原报告，未重新计算。

## 变体

| 变体 | 含义 |
|---|---|
| `full` | 完整 DS²-ABSA |
| `no-key` | 去除 Key-point-driven 数据合成流 |
| `no-instance` | 去除 Instance-driven 数据合成流 |
| `no-normalization` | 去除 Label Normalization |
| `no-noise` | 去除 Noisy Self-Training 的噪声注入 |

## 可复核结果（`results/ablation/tables/`）

- `table4.csv`：Res14 2% 列（local 复现值）——
  full **63.26**、no-key **56.41**、no-instance **63.48**、no-normalization **63.07**、no-noise **62.68**。
- `teacher_scores.csv`：5 变体 × 3 seed × 2 iteration 的 val_f1 / test_f1 / selected checkpoint，可核对选轮与三 seed 均值。
- `config.json`：variants/domains/shots/seeds/iterations 配置（**原始记录，含服务器绝对路径，未修改**；脱敏副本见仓库根 `configs/`）。
- `results/ablation/logs/`：15 个（变体×种子）目录的 `.done.json` 配置记录与 `.log` 训练日志。

## local_f1 / local_delta：历史图，非本地可复核结果

- 原始绘图脚本：`图片/scripts/plot_standalone.py`（本仓库未纳入图片工程，见 `docs/references`）。
- 历史图片：`图片/standalone/local_f1.png`、`local_delta.png`、`local_iterations_test_f1.png`、`local_iterations_val_f1.png`。
- **标记：`paper_only / historical_figure`。** 这些图未配套独立的本地结果 CSV/JSON，缺少可复核来源；按既有原则不从图片反向生成数据、不伪装为本地复现结果。当前**不存在**可供独立复核的 local_f1 / local_delta 结果数据，不应声称其可复核。

## 脚本

- `scripts/run_ablation.py`：消融执行主脚本（从实验2代码根目录复制）。
- `scripts/refine_and_train_iterk.sh`：逐轮精炼+训练脚本。

## 说明

实验二的正式数值（table4.csv / teacher_scores.csv）逐字节复制自原始归档，未重新计算或修改。合成数据 refined/ 与 predictions/ 大文件未纳入本仓库（属 GPT 合成数据，见 `data/README.md`）。
