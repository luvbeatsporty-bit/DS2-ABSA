# DS²-ABSA · Phase 3 代码精简、依赖梳理与仓库轻量化 — 交付报告

- 仓库目录：`<本机>/Desktop/DS2-ABSA-GitHub/`
- 时间：2026-12-11
- 性质：在 Phase 2 整理副本上做**保守精简**；**原始工作区零改动**（复核 1763/1763 SHA256 一致）
- 状态：**完成，停止等待人工验收；未执行任何 Git add/commit/push，未创建/修改远程仓库**

---

## 〇、一句话结论

本阶段在严格保证核心方法、三组实验入口与正式结果不变的前提下，移出 73 个冗余/临时/错位文件、补回 1 个被遗漏的核心依赖（brainstorm_output）、新增 1 个依赖（tqdm）。**仓库已接近精简极限**：体积从 36M 降到 35M，因为剩余体积几乎全部是必要材料（实验三 8 个逐样本预测 CSV 共 23MB、Demo 11 张截图 5.5MB）。刻意不删除有复核价值的文件，符合"宁可多保留一个必要文件"的原则。

---

## 一、精简前后对比

| 指标 | 精简前 | 精简后 | 变化 |
|---|---:|---:|---:|
| 仓库体积 | 36 MB | 35 MB | −1 MB |
| 文件总数 | 648 | 576 | **−72** |
| `src/` 文件数 | 57 | 61 | +4（补回 brainstorm_output 5 个 − 移出错位 sh 1 个） |
| `src/` Python 文件数 | 55 | 60 | +5 |
| `experiments/` 脚本数 | 47 | 43 | −4（移出 exp1 误入的 3 个 table5 sh + exp2 空目录） |
| `results/` 文件数 | 494 | 429 | **−65** |
| requirements 依赖项 | 11 | 12 | +1（tqdm） |

说明：`results/` 的 −65 = 53 个 0 字节运行标记 + 10 个跨目录重复 md + 1 个临时锁文件 + 1 个 .DS_Store。

---

## 二、删除文件清单（共 73 个，含理由与替代）

> 完整逐文件路径与 SHA256 见仓库外审计归档 `DS2-ABSA-GitHub_Audit_Archive_20261211/phase3_delete_manifest.md`。
> 删除方式为**移到仓库外隔离区** `DS2-ABSA-GitHub_Phase3_Trash_20261211/`（保留目录结构，完全可逆），另有完整备份 `DS2-ABSA-GitHub_Phase3_Backup_20261211/`。

| 类别 | 数量 | 原路径示例 | 删除理由 | 替代文件 | 影响复现 |
|---|---:|---|---|---|---|
| 0 字节运行完成标记 | 53 | `results/performance/2shot/metrics/done_2pct_*.marker`、`*/tagbert_ds2_*_stage*.done` | 训练脚本 touch 出的状态位，无数据、无文档引用 | 逐轮 jsonl 指标 + `表2_总表.md` | 否 |
| 跨目录重复 md | 10 | `results/performance/2shot/logs/final_results_2pct.md`、`5shot/logs/baselines/para_baseline_report.md` | 与 `tables/summary_*/` 下同名文件**字节完全相同**（SHA256 核验），logs 侧为冗余副本 | `results/performance/tables/` 同名文件 | 否 |
| 系统垃圾 | 5 | `./.DS_Store`、`src/.DS_Store`、`results/.DS_Store` 等 | macOS 系统文件 | 无 | 否 |
| 实验一误入的实验三脚本 | 3 | `experiments/exp1_performance/scripts/{run_table5,run_table5_alignment,supervise_table5}.sh` | 与 exp3 同名文件字节相同，且 exp1 目录内**无任何配套 py**（`scripts/` 下 0 个 .py），这 3 个脚本在 exp1 无法运行 | `experiments/exp3_label_quality/scripts/` 同名文件 | 否 |
| 临时锁文件 | 1 | `5shot/logs/baselines/.ds2absa_server_*.log.6dTpPaGFXo` | 带随机后缀的临时文件，正式同名 `.log` 内容相同 | 正式同名 `.log` | 否 |
| 错放的 shell 脚本 | 1 | `src/postprocess/run_synthesis_backbone.sh` | Python 包目录内不应放 sh，与 exp1 执行脚本字节相同 | `experiments/exp1_performance/scripts/run_synthesis_backbone.sh` | 否 |

另移出空目录 2 个：`experiments/exp1_performance/configs/`（未使用）、`results/performance/5shot/logs/table5/`（空残留）。
另将 `_audit/`（8 个内部核验文件）整体移至仓库外归档，因含原始工作区完整文件清单，属内部记录；其中有价值的 `label_refine_version_analysis.md` 已在 `docs/method/` 保留副本。

---

## 三、保留文件说明（为什么必须保留）

- **核心方法源码**：`src/prompts/`（keypoint/instance 驱动）、`src/postprocess/label_refine.py`（canonical 版本 B）、`src/utils_prompt/`、`src/model/`、`src/utils/`、`src/MELM_official/`。依赖关系经 AST 分析确认：62 个内部 import 全部可解析，均有实际引用，无孤儿代码。
- **补回的核心依赖** `src/brainstorm_output/`（5 个 py，88KB）：`get_keypoint_prompts.py` 的硬 import（领域属性词表），Phase 2 遗漏。已按原始 SHA256 逐字节复制，无敏感信息。**但其公开许可性质待人工确认**（见第九节）。
- **三组实验入口**：exp1 保留 33 个 sh（各有不同配置/模型/种子/探针用途，非重复，全部保留）；exp2 `run_ablation.py` + `refine_and_train_iterk.sh`；exp3 `eval_table5.py` + `score_alignment.py` + 3 个执行 sh。
- **正式实验结果**：`表2_总表.md`、`表2_最终结果与配置_2pct_5pct.md`、`table4.csv`、`teacher_scores.csv`、`config.json`、`report_table5.md`、`alignment_metrics.jsonl`、`table5_metrics.jsonl` —— 全部 SHA256 精简前后一致（见第六节）。
- **实验三 8 个逐样本预测 CSV（23MB）**：Aspect/Sentiment/Pair 指标的**唯一可复核逐样本材料**，虽占绝大部分体积，但属于"必须保留"，不因体积删除。
- **Demo 11 张截图（5.5MB）**：任务明确要求保留，且是 Demo 展示的必要组成。
- **测试脚本**：`test_absa_eval.py`（12 项测试全部通过，验证核心评估逻辑）、`test_label_consistency.py`（标签体系一致性，需 torch 环境）、`verify_env.py`（环境自检，优先保留）。

---

## 四、依赖精简报告

根 `requirements.txt` 逐项分类（统一标注在文件注释中）：

| 包 | 分类 | 用途 | 处理 |
|---|---|---|---|
| torch | 核心 | 模型/训练（19 文件 import） | 保留 |
| transformers | 核心 | BERT/Seq2Seq（13 文件） | 保留 |
| sentencepiece | 核心 | tokenizer | 保留 |
| pytorch-crf | 核心 | TAG-BERT CRF（import 名 torchcrf） | 保留 |
| numpy | 核心 | 数值基础（8 文件） | 保留 |
| pandas | 核心 | 数据处理（12 文件） | 保留 |
| fuzzywuzzy | 标签精炼 | `label_refine.py` 模糊匹配 | 保留 |
| python-Levenshtein | 可选 | fuzzywuzzy 加速后端（无则回退 difflib） | 保留（原项目依赖，标注可选） |
| editdistance | 标签精炼 | 编辑距离 | 保留 |
| nltk | 评估 | 评估辅助（3 文件） | 保留 |
| spacy | 评估 | 实例驱动 tokenization | 保留 |
| **tqdm** | MELM 基线 | `MELM_official/trainer.py` 进度条 | **Phase 3 新增**（原 requirements 遗漏；AST 扫描发现硬 import） |

- 删除依赖：**无**。原 11 个包均有实际 import 或明确的间接用途，强行删除会破坏复现。
- Demo 依赖（fastapi/uvicorn/pydantic 等）已在 `demo/Restaurant-Insight/backend/requirements.txt` 独立维护，不混入研究代码依赖。
- 版本约束一律沿用原项目，未升级任何版本。

---

## 五、许可证检查报告

| 对象 | 状态 | 说明 |
|---|---|---|
| 根 `LICENSE` | 保留未改 | MIT License, Copyright (c) 2025 Hongling Xu et al.（原作者声明） |
| `src/MELM_official/`（7 个 py） | **待人工确认** | 第三方 MELM 官方实现，无内嵌 LICENSE/NOTICE/版权头；根 MIT 不自动覆盖。已新增 `src/MELM_official/README_LICENSE.md` 说明来源、依赖与发布前需确认事项；未删改任何版权信息，未声明为本项目原创 |
| Restaurant Insight 前端 | 已完成 | 独立公开仓库 `github.com/luvbeatsporty-bit/restaurant-insight-frontend`，本仓库仅链接+截图，未改动其历史 |
| 数据集/第三方模型 | 见 `data/README.md` | SemEval 各数据集按各自许可；模型权重按官方来源获取，均不入库 |

---

## 六、实验结果核验（SHA256 精简前后对照）

| 文件 | 精简前 → 精简后 SHA256（前16位） | 结论 |
|---|---|---|
| `results/performance/tables/表2_总表.md` | 7cdc3bf54b35d6a9 → 7cdc3bf54b35d6a9 | ✅ 一致 |
| `results/performance/reports/表2_最终结果与配置_2pct_5pct.md` | 41bdc17d21981693 → 41bdc17d21981693 | ✅ 一致 |
| `results/ablation/tables/table4.csv` | 79276ad7de81b1b9 → 79276ad7de81b1b9 | ✅ 一致 |
| `results/ablation/tables/teacher_scores.csv` | 331202a2dd9cce92 → 331202a2dd9cce92 | ✅ 一致 |
| `results/ablation/tables/config.json` | c73d81a3fd9b4906 → c73d81a3fd9b4906 | ✅ 一致 |
| `results/label_quality/tables/report_table5.md` | 8f387eb8c6eaf5e2 → 8f387eb8c6eaf5e2 | ✅ 一致 |
| `results/label_quality/tables/alignment_metrics.jsonl` | d7f03651c62750d2 → d7f03651c62750d2 | ✅ 一致 |
| `results/label_quality/tables/table5_metrics.jsonl` | f91ce53b583442e0 → f91ce53b583442e0 | ✅ 一致 |

全量对照：精简后仍存在的 566 个文件与精简前基线逐字节一致；**仅 2 个文件内容变化——`README.md` 与 `requirements.txt`，均为本阶段有意更新的文档/依赖文件**。正式实验数据零改动。

---

## 七、未解决问题清单

1. **`brainstorm_output` 公开许可待确认**：属 GPT brainstorming 阶段生成的领域属性词表（aspects/objects/opinions 等），是核心方法硬依赖，已补回；但是否作为"GPT 合成数据"受发布限制，需人工判断。若不可公开，需改为可配置项并在 README 说明获取方式。
2. **MELM_official 许可证待确认**（见第五节）。
3. **运行入口未经实机验证**：所有训练/推理/复现命令标记为"待环境配置后验证"，本阶段未在新环境实际执行（无训练、无正式实验、无外部 API）。
4. **`test_label_consistency.py` 未通过**：当前默认 Python 无 torch，`ModuleNotFoundError`；属环境依赖缺失，非逻辑错误，未改代码。
5. **论文元数据待核实**：ACL 2025 `2025.acl-long.752` 的精确 DOI / arXiv ID / 是否 Oral，以及 MELM 的 arXiv ID/DOI。
6. **实验一 seed 口径差异**：真实为 6 格 3-seed（123/456/789）+ 12 格单 seed 123；PPT 曾写 42/123/2025（实属实验二）。README/实验说明已如实记录，未统一。
7. **local_f1/local_delta 缺独立复核数据**：仅历史图与绘图脚本，标 `paper_only / historical_figure`，未从图反推数据。
8. **figures 为空**：架构图/实验图版权来源待确认，目录以 `figures/README.md` 占位。

---

## 八、最终建议：是否进入 Phase 4

**建议：可以有条件地进入 Phase 4 最终发布验收**，但需先闭环以下人工确认项：
- 确认 `brainstorm_output` 的公开许可（第一优先级，关系核心方法完整性）；
- 确认 MELM_official 第三方许可证，补齐其 LICENSE/NOTICE；
- 核实论文 DOI/arXiv/Oral 信息；
- 在有 torch/transformers 的环境实际验证至少一个训练入口与 `test_label_consistency.py`。

上述为发布前的**人工确认项**，不构成 Phase 3 的技术阻塞：本阶段完成标准（核心方法未误删、三组入口完整、正式结果不变、无权重/数据入库、依赖精简、版权信息保护、README 同步、静态检查通过、精简对比明确、原始工作区不变）均已满足。

---

## 附：安全与边界声明

- 全程仅操作 `<本机>/Desktop/DS2-ABSA-GitHub/`，原始工作区（`<本机>/Desktop/大数据作业/`，已脱敏）零改动（复核 1763/1763 SHA256 一致）。
- 未训练模型、未运行正式实验、未调用外部 API。
- 删除采用"移到仓库外隔离区 + 完整备份"双重保险，完全可逆。
- 未执行任何 Git 操作，未接触远程仓库。
