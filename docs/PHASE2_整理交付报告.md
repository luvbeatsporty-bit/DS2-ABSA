# DS²-ABSA · Phase 2 GitHub 仓库整合与规范化整理 — 交付报告

- 整理目录：`<本机>/Desktop/DS2-ABSA-GitHub/`（原路径已脱敏）
- 时间：2026-12-11
- 性质：新目录中复制/整理/编写，**原始工作区未改动**（SHA256 全量核验通过）
- 状态：**完成，停止等待人工验收；未执行任何 Git add/commit/push，未创建/修改远程仓库**

---

## 一、整理后项目完整目录

```
DS2-ABSA-GitHub/                     （36 MB，636 文件）
├── README.md                        16 节中文 README
├── LICENSE                          MIT, Copyright (c) 2025 Hongling Xu et al.
├── requirements.txt                 研究代码依赖
├── .gitignore                       权重/数据/缓存/内部文件排除规则
├── src/                             唯一一份核心源码（56 文件）
│   ├── {train,infer}_*.py, absa_eval.py, summarize_all_results.py, verify_env.py, test_*.py
│   ├── prompts/        keypoint_driven / instance_driven / templates
│   ├── utils_prompt/   get_keypoint_prompts / get_instance_prompts
│   ├── model/          BertForSL / Seq2Seq
│   ├── postprocess/    label_refine.py（canonical 版本 B）+ 历史版本说明引用
│   ├── utils/          ABSATokenizer / data_utils / evaluation / tagging / ...
│   ├── scripts/        核心方法 .py（合成/评估/MELM/汇总）
│   └── MELM_official/  MELM 官方管线代码
├── experiments/                     三组实验脚本与说明（46 文件）
│   ├── exp1_performance/  scripts(36 sh) + README（种子口径/结果/遗留）
│   ├── exp2_ablation/     scripts(run_ablation.py 等) + README（含 paper_only 标注）
│   └── exp3_label_quality/ scripts + README
├── configs/                         ablation_config.json（脱敏）
├── results/                         三组结果（493 文件）
│   ├── performance/  2shot/5shot（metrics+logs）+ tables + reports + epoch_details
│   ├── ablation/     tables(table4/teacher_scores/config) + logs(15 变体)
│   └── label_quality/ tables(report_table5/metrics/预测CSV) + logs
├── figures/                         （空，预留；论文图未随仓库发布，见说明）
├── data/                            README.md（数据与模型获取/许可说明，不含数据）
├── demo/Restaurant-Insight/         Demo 后端+shared+config+screenshots(11)+docs+README（30 文件）
├── docs/
│   ├── method/          label_refine_版本说明.md + _historical/label_refine_9f51e66a.py
│   ├── reproducibility/ README.md
│   ├── references/      README.md + 路径脱敏说明.md
│   └── PHASE2_整理交付报告.md（本文件）
└── _audit/                          核对留档（不计入发布）：原始/整理后 SHA256、版本分析、脱敏清单
```

## 二、文件迁移与复制映射表

| 源（原始工作区，相对根） | 目标（整理副本） | 说明 |
|---|---|---|
| `代码合集/实验1 数据增强（总）/05_代码/` 的入口 py + 子包 | `src/` | canonical 源码主体 |
| `DS2-ABSA-main（原数据集）/` 的 absa_eval.py、test_*.py | `src/` | 评估与测试补充 |
| 实验1（总）`05_代码/postprocess/label_refine.py` | `src/postprocess/label_refine.py` | canonical 版本 B（SHA f135cc42） |
| `DS2-ABSA-main（原数据集）/postprocess/label_refine.py` | `docs/method/_historical/label_refine_9f51e66a.py` | 历史版本 A 保留 |
| 实验1（总）`scripts/*.sh` | `experiments/exp1_performance/scripts/` | 36 个执行脚本 |
| 实验1（总）`02_逐轮指标`/`03_训练日志`/`06_结果汇总`/`07_实验报告`/`08_逐轮明细` | `results/performance/` | 逐轮指标/日志/表2/报告/明细 |
| 实验2 `ablation_res14_2pct_iter1/{table4.csv,teacher_scores.csv,config.json}` | `results/ablation/tables/` | 消融正式结果 |
| 实验2 各变体 `.done.json`+`.log`（15 目录） | `results/ablation/logs/` | 跳过 refined/predictions 大数据 |
| 实验2 `DS2-ABSA-main/run_ablation.py` | `experiments/exp2_ablation/scripts/` | 消融执行脚本 |
| 实验3 `scripts/{eval_table5,score_alignment}.py` + 执行 sh | `experiments/exp3_label_quality/scripts/` | 标签质量脚本 |
| 实验3 `report_table5.md`、`logs/table5/{report_alignment.md,alignment_metrics.jsonl,table5_metrics.jsonl}`、预测 CSV | `results/label_quality/` | 标签质量结果与可复核预测 |
| `app/backend/*`、`app/shared/*`、`app/config/settings.example.json` | `demo/Restaurant-Insight/` | Demo 后端与配置 |
| `app/frontend/docs/screenshots/*.png`（11） | `demo/Restaurant-Insight/screenshots/` | 前端截图（SHA 与原图一致） |
| 实验2 `config.json` | `configs/ablation_config.json` | 脱敏配置副本 |

**未复制（按规范排除）**：所有 `*.bin/*.pt` 权重、`train_state.bin`、原始/合成数据集 JSON、`node_modules/`、`dist/`、`__pycache__/`、`*.pyc`、`*.log.tmp`、`.DS_Store`、`.workbuddy/`、`app/data/`（批次/上传/qa 记录）、PPT/PDF/论文原件、内部备份。

## 三、canonical 源码版本说明

- **唯一核心源码**：以实验1（总）`05_代码` 为主体，`src/` 下只保留一份。
- **label_refine.py**：选定版本 B（`f135cc42…542fba`）为 canonical；两版核心函数字节级一致，唯一差异是 B 多 6 行 sys.path 兼容代码，正式实验均以 `python -m` 调用，影响为零。版本 A（`9f51e66a…d5887fa0`）作为历史副本保留。完整分析见 `docs/method/label_refine_版本说明.md`。
- **去重**：`src/scripts` 与 `experiments/exp1` 原有 36 个 `.sh` 重复；已移除 src 侧副本，执行脚本统一归 `experiments/`，`src/scripts` 只留核心方法 `.py`。

## 四、三组实验文件清单

| 实验 | 脚本 | 结果 | 说明 |
|---|---|---|---|
| 实验一 | `experiments/exp1_performance/scripts/`（36 sh） | `results/performance/`（2shot/5shot metrics+logs、表2、报告、逐轮明细） | 种子如实：6 格 3 seeds(123/456/789)，12 格单 seed 123 |
| 实验二 | `experiments/exp2_ablation/scripts/`（run_ablation.py 等） | `results/ablation/tables/`（table4/teacher_scores/config）+ `logs/`（15 变体） | local_f1/delta 标记 paper_only/historical_figure |
| 实验三 | `experiments/exp3_label_quality/scripts/`（5 脚本） | `results/label_quality/tables/`（report_table5/metrics/8 预测 CSV） | Res14 六项与 PPT 一致 |

## 五、SHA256 完整性核对报告

| 项 | 结果 |
|---|---|
| 原始文件基线（`_audit/original_sha256_baseline.txt`） | 1763 个文件 |
| 整理后复核原始文件 | **1763/1763 SHA256 一致，0 变化，0 缺失** ✅ |
| 整理后文件 SHA256 清单 | `_audit/organized_sha256.txt`（636 文件） |
| 核心结果逐字节核对 | table4.csv 与原始完全一致；表2/report_table5 数值一致 |
| 脱敏影响 | 仅路径字符串替换，未触及任何数值字段（已逐项验证） |

## 六、README.md / requirements.txt / .gitignore

均已生成于仓库根目录。README 16 节中文；requirements 沿用原项目依赖；.gitignore 覆盖权重/数据/缓存/内部文件/隐私全部排除项。

## 七、数据与模型许可说明

见 `data/README.md` 与 `docs/references/README.md`：原始数据（SemEval + 官方 release）、GPT 合成数据、第三方权重（BERT/T5/TK-Instruct/XLM-R）、E3-A checkpoint 均不入库，仅说明获取方式与许可；MIT 许可与原作者署名保留。

## 八、整理后仓库体积

**36 MB / 636 文件**（原始工作区约 5.6 GB；排除权重、数据、缓存、前端依赖后）。最大文件为实验三预测 CSV（5.5 MB）与前端截图（<1 MB）。

## 九、未解决问题清单

1. 论文精确 DOI / arXiv ID / 是否 Oral 待核实（README 未写未经核实信息，仅给 ACL Anthology ID `2025.acl-long.752`）。
2. 实验一 PPT 种子表述 42/123/2025 与实际 123/456/789+单 seed 123 的差异：已如实记录，未统一修改，待人工确认是否在 README 补充说明。
3. local_f1/local_delta 无独立可复核结果文件：已标 `paper_only/historical_figure`，未从图反推数据，待补充来源或确认维持标注。
4. label_refine 两版虽确认功能等价并选定 B，但两版都曾产出正式结果，选 B 的决定待人工知悉（历史 A 已保留）。
5. 历史执行脚本中的 `${AUTODL_TMP}` 等为脱敏占位符，复现时需按本地环境替换；未做运行验证（本阶段禁止训练/跑正式实验）。
6. `figures/` 为空：论文/汇报图片版权与来源待确认后再决定是否纳入。

## 十、本地验收报告（12 项）

| # | 检查项 | 结果 |
|---|---|---|
| 1 | 核心源码齐全 | ✅ src 56 文件，入口/模型/工具/方法齐全 |
| 2 | 三组实验代码齐全 | ✅ 三组 scripts + README 齐全 |
| 3 | 代码引用路径正确 | ✅ 57 个内部 import 全部可解析（AST 静态检查） |
| 4 | 配置已脱敏 | ✅ 真实路径零残留（映射表已泛化） |
| 5 | README 与实际代码一致 | ✅ 抽查 13 个引用路径全部存在 |
| 6 | 实验结果与原始一致 | ✅ table4 逐字节一致；三组数值一致 |
| 7 | 原始文件 SHA256 未变 | ✅ 1763/1763 一致 |
| 8 | 模型权重全部排除 | ✅ 0 个 bin/pt/ckpt/train_state |
| 9 | 数据集按规范处理 | ✅ data/ 仅 README |
| 10 | 整理后体积 | ✅ 36 MB / 636 文件 |
| 11 | 无敏感信息 | ✅ 无密钥、无真实路径、无个人信息 |
| 12 | 前端链接正确 | ✅ https://github.com/luvbeatsporty-bit/restaurant-insight-frontend（未修改） |

## 十一、执行边界遵守

- ✅ 未修改原始项目；✅ 未删除原始归档；✅ 未改正式实验数据；✅ 未训练/未跑正式实验；✅ 未上传权重/未授权数据集；✅ 未执行 Git add/commit/push；✅ 未创建/修改远程仓库。
- 仅做静态检查（AST import 分析、SHA256、路径扫描），未调用外部 API。

---

**状态：整理完成，停止等待人工验收，不进入 GitHub 发布阶段。**
