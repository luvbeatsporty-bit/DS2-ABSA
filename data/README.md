# 数据与模型获取说明

按发布规范，本仓库**不直接包含**任何原始数据集、GPT 合成数据或模型权重。本目录仅说明获取与生成方式。

## 一、数据集

| 数据集 | 来源 | 许可/限制 |
|---|---|---|
| Lap14 / Res14 / Res15 / Res16 | SemEval ABSA 系列数据集；本项目的 2%/5% few-shot 划分由 DS²-ABSA 官方 release 提供 | SemEval 数据有各自的使用条款，**请从官方渠道获取并遵守其许可**；本仓库不打包原始数据 |
| 2%/5% few-shot split | DS²-ABSA 官方 GitHub / ACL Anthology 附件 | 同上；论文与官方仓库信息见 `docs/references/` |

获取后应放置于 `data/{lap,res,res15,res16}/`，文件命名沿用原始工程：`train_all.json`、`dev_all.json`、`test_all.json`、`sample2_all.json`、`sample5_all.json`。

## 二、合成数据

| 类型 | 生成方式 | 说明 |
|---|---|---|
| 归一化合成数据（norm） | 运行 `src/scripts/generate_synthetic_data.py`（Key-point-driven / Instance-driven 两路），再经 `src/postprocess/label_refine.py --iteration 0` 归一化 | 由 LLM（默认 `gpt-3.5-turbo-0125`）生成；需自备 API Key（环境变量 `OPENAI_API_KEY` 或 `--api_key`），本仓库不含任何密钥 |
| 精炼合成数据（refined） | `src/scripts/refine_and_train_iterk.sh`：teacher 打伪标签 → 标签精炼 → noisy student 迭代 | 由 GPT 生成并经本地模型精炼；生成数据的分发条款取决于所用 LLM 服务，请自行确认后再公开 |

> 实验归档中的预测 CSV（`results/`）含少量合成评论文本，作为可复核证据保留；完整合成语料不入库。

## 三、模型权重

| 模型 | 用途 | 获取 |
|---|---|---|
| `bert-base-uncased` | TAG-BERT 初始化 | Hugging Face Hub，遵守其模型卡许可 |
| `t5-base` | Paraphrase 骨干 | Hugging Face Hub |
| `tk-instruct-large-def-pos` | INSTRUCTABSA 骨干 | Hugging Face Hub（ alteza 等发布），按原许可使用 |
| XLM-R-base | MELM 实验一基线管线（源码未随本仓库分发，见下方说明） | Hugging Face Hub |
| E3-A 四分类 checkpoint | Restaurant Insight Demo 推理 | 本地训练产物（原始 SHA256 `953772f8…91bc83`），**不随仓库发布**；Demo 配置用 `<PROJECT_ROOT>` 占位符指向，需自行准备 |

## 四、MELM 基线（源码未随本仓库分发）

- MELM 是实验一涉及的外部数据增强基线（ACL 2022，`2022.acl-long.160`，DOI `10.18653/v1/2022.acl-long.160`）。
- **本仓库不再包含 MELM 官方源码或其改造副本**：上游 `https://github.com/RandyZhouRan/MELM` 未发现明确 LICENSE，无法确认再分发许可，故源码已整体隔离、不公开分发。
- 如需复现 MELM 基线，请自行获取上游代码并核对其使用与再分发条件；该管线额外依赖 `tqdm` 与 XLM-R-base。实验一的 MELM 正式结果仍保留在 `results/`，但结果保留不代表源码被授权分发。详见 `docs/references/README.md`。

## 五、许可与署名

- 本仓库研究代码沿用原项目 **MIT License, Copyright (c) 2025 Hongling Xu et al.**（见根目录 `LICENSE`）。请勿将第三方原始代码声明为本人原创。
- 数据集与第三方模型权重分别遵守其各自的许可与使用限制，详见上表与 `docs/references/`。
- 论文出处：ACL 2025，ACL Anthology ID `2025.acl-long.752`，DOI `10.18653/v1/2025.acl-long.752`（arXiv ID 未核实，见 `docs/references/README.md`）。
