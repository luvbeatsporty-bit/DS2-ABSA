# DS²-ABSA — Phase 3.7 正式修复与发布前整理报告

- 执行日期：2026-12-11
- 仓库：`<PROJECT_ROOT>`
- 原始工作区：`<ORIGINAL_WORKSPACE>`（全程只读）
- 仓库外备份/隔离区：`<BACKUP_ROOT>`
- 性质：受控修复（方案 A 已由人工决策），非重新开发实验；未执行任何 Git 操作，未进入 Phase 4。

---

## 1. 执行摘要

| 项目 | 结果 |
|---|---|
| 本阶段是否完成 | ✅ 全部 10 步按序完成 |
| 正式标签体系最终状态 | 7 类 BIO（O + B/I×NEG/NEU/POS）保持不变；测试已修正为验证 7 类，9/9 通过 |
| 模型输出头 | 9 维保持不变（静态检查确认，未加载权重） |
| MELM 隔离最终状态 | 整个目录（8 文件）已移出公开仓库，仓库外隔离留存，逐字节一致 |
| dependencies | tqdm 已从核心 requirements 移除（仅隔离的 MELM 使用） |
| 正式实验结果 | 429 文件 SHA256 逐行 + 聚合与修改前基线完全一致（`794d88de…`） |
| 原始工作区 | 未被修改（data_utils SHA 仍为 `754d28d71f09`；MELM 14 文件完整） |
| 是否仍存在公开发布阻塞 | **否**。Phase 3.5/3.6 的两项实质阻塞（标签测试失败、MELM 无许可源码）均已闭环。剩余为「需人工核实」的版权/元数据项（见第 9 节），非本阶段可解决 |

---

## 2. 修改文件清单

修改前均已备份至 `DS2-ABSA-Phase3.7-Backup/pre_modification/`，并核验源与备份 SHA 一致。

| 文件路径 | 修改原因 | 修改内容 | SHA12 前 → 后 |
|---|---|---|---|
| `src/test_label_consistency.py` | 原测试期望 9 类（含 B-CONFLICT、未知情感报错），与正式 7 类实现不符，5 FAIL + 1 ERROR | 重写为验证正式 7 类：标签映射/ID 连续/无 CONFLICT、三情感 B-I 编码与解码、Conflict 实际跳过行为、9 维头静态检查 | `bb5bba9c3b6f` → `f9a6ed79a395` |
| `requirements.txt` | tqdm 仅被已隔离的 MELM 使用 | 移除 tqdm 行与 M 分类，头注释指向 MELM 复现说明；其他依赖/版本未动 | `137503328791` → `97110fd7d132` |
| `README.md` | 缺正式标签体系说明；MELM 描述过时 | 新增「第 7 节 正式实验标签体系」；目录树/环境安装/第三方代码说明按隔离后结构更新；章节顺延为 1–17 | `8ad6dbf342f4` → `d8fa1fdef557` |
| `experiments/exp1_performance/README.md` | 需明确标签体系与 micro-F1 口径 | 补 7 类 BIO/9 维头/Conflict 跳过说明；明确 pair-level micro-F1 非 4 类分类；注明 MELM 结果保留≠源码分发 | `4f1160a5e021` → `599da7e0617e` |
| `experiments/exp2_ablation/README.md` | 需明确标签体系与 seeds 区分 | 补 7 类 BIO 说明；强调 seeds 123/42/2025 区别于实验一；明确 local_f1/local_delta 无独立可复核数据 | `b63325fa53ef` → `749059cb0e04` |
| `experiments/exp3_label_quality/README.md` | 需澄清 conflict 与 3-class 口径 | 补生成式预测说明：CSV 可含 conflict 但正式 Table 5 用 3 类 macro-F1 | `df08705a386b` → `51f8f6a244df` |
| `data/README.md` | 暗示仓库含 MELM 源码；DOI 说明过时 | MELM 行改为「源码未随仓库分发」；新增「四、MELM 基线」节；修正 DOI 为已核实 | `148c2d62f530` → `9236a212baf4` |
| `docs/references/README.md` | MELM 条目指向已隔离路径 | 更新 MELM 条目（源码不分发）；新增「MELM 复现前置条件」节（上游链接/论文/许可/tqdm） | `e9ae724a0f06` → `381f7132eb47` |

**未修改（SHA 与基线一致）**：`src/utils/data_utils.py`(`211af1ea`)、`ABSATokenizer.py`(`a777f1e5`)、`tagging.py`(`efa4d669`)、`model/BertForSL.py`(`c05979dc`)、`train_tag_bert.py`(`7b2bb15f`)、`infer_tag_bert.py`(`e2612a08`)、根 `LICENSE`、全部 `results/`、全部历史审计报告（`docs/PHASE*`）。

**目录级变更**：`src/MELM_official/`（8 文件）整体 `mv` 至仓库外 `DS2-ABSA-Phase3.7-Backup/MELM_official/`（非删除）。

---

## 3. 标签测试修复

- **原失败原因**：测试来自 2026-12-06 的 9 类本地扩展版本，期望 `LABEL_LIST` 9 类 + `B-CONFLICT/I-CONFLICT` + 未知情感报错，而正式实现为 7 类、SENTIMENT_TAG 无 conflict、未知情感走 `continue` 静默跳过（保持 O）。Phase 3.5 实测为 5 FAIL + 1 ERROR。
- **最终测试覆盖（9 项，全部 PASS）**：
  - A 标签映射：`test_01` 7 类精确比对；`test_02` ID 0–6 连续、无任何 CONFLICT 标签；`test_03` SENTIMENT_TAG 仅三情感；`test_04` ID/名称/顺序一致、每个 B 有对应 I（id+1）。
  - B 正常编码：`test_07` 实际调用 `label_tokens`，验证 positive/negative/neutral 的 B/I 边界并经 `decode_tag_sequence` 还原（food→B-POS、slow service→B-NEG/I-NEG、chicken wings→B-NEU/I-NEU）。
  - C Conflict 行为：`test_08` 实际调用验证 conflict（单词/多词）编码后所有 token 为 O、无 B/I-CONFLICT、解码为空；`test_09` 未知情感 surprise 同样静默跳过、不报错。断言均来自实际编码器输出，非代码表面推测。
  - D 模型结构：`test_05` 静态 AST 解析确认模型头默认 `num_labels=9`、classifier/CRF 用该变量、train/infer 显式 `num_labels=9`（未加载权重）；`test_06` 解码表保留 id=7=conflict，印证 9 维为预留结构。
- **7 类断言结果**：9/9 通过。
- **Conflict 断言结果**：确认被跳过、全 O、不产生 CONFLICT BIO。
- **9 维模型头**：保持不变（改动前后 BertForSL/train/infer SHA 一致）。
- 测试注释已写明：正式 7 类 BIO、9 维头为预留、Conflict 非正式标签、12 月 9 类扩展不属正式版本。

---

## 4. MELM 隔离报告

- **隔离目录位置**：`<BACKUP_ROOT>/MELM_official/`（仓库外，非删除）。
- **隔离文件数量**：8（README_LICENSE.md、convert_absa_to_conll.py、convert_conll_to_synthetic.py、data.py、data_gen.py、generate.py、labels.py、trainer.py）。
- **隔离前后 SHA256**：逐文件与修改前备份副本完全一致；内容聚合 `b4350d6012f519…` 前后相同。
  - 说明：Phase 3.7-A 基线清单按仓库根记录路径前缀 `src/MELM_official/xxx`，隔离后相对路径为 `xxx`，直接聚合会因路径字符串不同产生差异；改用「同结构目录逐文件比对」和「按内容聚合」核验，确认文件逐字节未变。`mv` 不改变文件内容。
- **核心依赖扫描结果**：0 个代码 import。核心训练/推理入口（train_*/infer_*）不 import MELM 内部模块；无外部脚本调用 MELM 目录脚本；7 个 MELM py 内部强耦合（互相 import labels/data/data_gen/trainer），故整体隔离、不拆分。路径提及仅存在于文档说明、requirements 注释、一个 sh 的软提示，以及 `results/` 下历史报告（正式结果，按要求未改）。
- **对 MELM 基线复现的实际影响**：仓库不再自带可直接运行的 MELM 源码；用户需自行获取上游（https://github.com/RandyZhouRan/MELM ，最新可见 commit `662c6dc`）并核对许可，额外准备 tqdm 与 XLM-R-base。实验一 MELM 正式结果完整保留，复现记录见 `results/performance/reports/2pct_INSTRUCTABSA_MELM_官方管线_最终.md`（未改动）。
- **README/引用更新**：根 README、exp1 README、data/README、docs/references/README 均已改为「源码已隔离、结果保留、需自行获取上游」口径；无活跃文档仍指向 `src/MELM_official`（历史审计报告除外，按要求保留）。

---

## 5. 依赖调整

- **tqdm：已移除**。证据：全仓仅 `requirements.txt` 自身与 README 说明文字提及；唯一实际使用者是被隔离的 `MELM_official/trainer.py`（`from tqdm import tqdm`）；原始实验脚本中 tqdm 也只在 MELM_official 出现。隔离后仓库内无任何代码 import tqdm，故从核心 requirements 移除，并在 requirements 头注释与 `docs/references/README.md` 的 MELM 复现节注明其仅适用于外部管线。
- 其他依赖及版本约束一律未改动；未做依赖升级。requirements 现有 11 个包。

---

## 6. 文档修改清单

| 文档 | 关键修改 |
|---|---|
| README.md | 新增第 7 节标签体系（7 类表、9 维头、Conflict、实验三 3-class、12 月扩展说明）；目录树去 MELM_official；环境说明去 tqdm/MELM；第三方代码段改为「已隔离」；章节 1–17 重新编号 |
| exp1_performance/README.md | 标签体系段；micro-F1 非 4 类分类澄清；MELM 结果保留说明；seeds 123/456/789 口径原样保留 |
| exp2_ablation/README.md | 标签体系段；seeds 123/42/2025 与实验一区分；local_f1/local_delta 明确无独立可复核数据 |
| exp3_label_quality/README.md | 生成式预测与 conflict 说明；正式 Table 5 为 3 类 macro-F1；边界召回条件口径原样保留 |
| data/README.md | MELM 行改为源码未分发；新增 MELM 基线节；DOI 修正为已核实 |
| docs/references/README.md | MELM 条目更新；新增复现前置条件节（上游/commit/论文/DOI/许可/tqdm） |

历史审计报告（`docs/PHASE2/PHASE3/PHASE3_5/PHASE3_6`）未作任何修改，如实保留当时状态。

---

## 7. 验证结果

| 验证项 | 状态 | 说明 |
|---|---|---|
| 标签测试 test_label_consistency.py | **PASS** | 9/9 通过（离线 tokenizer，本地缓存，未下载） |
| 核心测试 test_absa_eval.py | **PASS** | 12/12 通过 |
| Python 语法检查 compileall | **PASS** | 仓库剩余范围（src/experiments/docs/references）全部通过 |
| 核心依赖检查 | **PASS** | 7 类 data_utils、3 情感 SENTIMENT_TAG、9 维头（3 处）、0 处 MELM 引用、11 个 requirements 包 |
| README/文档路径检查 | **PASS** | 更新文档引用路径均存在；无活跃文档指向隔离目录 |
| 正式结果 SHA256 | **PASS** | 429 文件逐行一致 + 聚合 `794d88de…` 一致 |
| 原始工作区只读核验 | **PASS（含限制说明）** | data_utils SHA 仍 `754d28d71f09`、MELM 14 文件完整；全程仅只读命令。**限制**：未建立原始工作区逐文件写入前基线，无法提供逐字节证明 |
| MELM 隔离完整性 | **PASS** | 仓库内已无该目录；隔离区 8 文件、内容与备份逐字节一致 |
| 依赖可用性（torchcrf/fuzzywuzzy 等缺失包） | **NOT RUN** | 部分 import 因环境缺轻量包未逐一执行；不影响上述测试与静态检查结论，详见第 9 节 |

---

## 8. 最终仓库结构（关键目录树）

```
DS2-ABSA-GitHub/
├── README.md, LICENSE(原作者MIT), requirements.txt, .gitignore
├── src/                       # 核心源码（唯一一份）
│   ├── brainstorm_output/     # 领域属性词表（官方 MIT 仓库随代码 release）
│   ├── model/ utils/ postprocess/ prompts/ utils_prompt/ scripts/
│   ├── train_*/infer_*.py, absa_eval.py, test_absa_eval.py
│   └── test_label_consistency.py   # 已修正为正式 7 类测试
├── experiments/               # 三组实验脚本与说明
│   ├── exp1_performance/ exp2_ablation/ exp3_label_quality/
├── configs/ data/ figures/    # 脱敏配置 / 数据获取说明 / 预留图目录
├── results/                   # 三组正式结果（429 文件，SHA 未变）
├── demo/Restaurant-Insight/   # 应用 Demo（非研究主体）
└── docs/                      # method/ reproducibility/ references/ + 各阶段审计报告
```
最终统计：571 文件（含隐藏）/ 570（不含隐藏）；0 权重、0 缓存、0 `.git`、0 数据集原始文件。

README 开篇已覆盖：DS²-ABSA 是什么（§1）、三组实验研究什么（§8–10）、正式代码与结果位置（§12、各实验 README）、复现所需外部数据/模型（§13、data/README）、可直接核对的结果（§8–10、§15）、MELM 复现前置条件（§17、docs/references）。

---

## 9. 尚存问题（实为「需人工核实」，非本阶段可解决）

1. **brainstorm_output 公开许可**：已确认为原作者官方 MIT 仓库随代码 release 的词表（5 文件与官方逐字节一致），可保留；但若追求极致合规，可由作者确认是否在论文 README 中显式列出该目录许可。
2. **figures/ 图片版权/来源**：架构图与实验图来源待人工确认，当前目录为空。
3. **论文 Oral / arXiv**：Oral 仅有官方仓库自述（Anthology 不标注）；arXiv ID 未核实。README 已按严谨口径标注，无需本阶段处理。
4. **运行入口实机验证**：核心训练/推理入口在本阶段未实机跑通（需数据集/权重，按约束不下载）；标记 NOT RUN，留待人工在有数据环境验证。
5. **部分 import 依赖**：`torchcrf`/`fuzzywuzzy` 等轻量包在归档环境缺离线 wheel，`model.BertForSL` 等模块完整 import 未逐一验证；静态语法与 AST 检查均通过。
6. **历史结果中的 MELM 路径**：`results/performance/reports/2pct_INSTRUCTABSA_MELM_官方管线_最终.md` 仍含 `${AUTODL_TMP}/MELM_official` 路径（属正式结果，按要求未改），如公开发布需人工确认是否接受该历史路径表述。

---

## 10. 发布建议

### 当前是否适合公开发布？
**是（就本阶段修复的代码与许可阻塞而言）**。Phase 3.5/3.6 判定的两项实质发布阻塞——测试与实现不一致、MELM 无许可源码混入——均已闭环：测试 9/9 通过且验证的是正式 7 类实现；无可再分发许可的 MELM 源码已整体移出公开仓库；正式结果、正式源码、根 LICENSE、原始工作区均未改动。

### 剩余实质阻塞？
**无代码/许可层面的实质阻塞**。第 9 节的 6 项均为「需人工核实/留待实机验证」类事项，其中 figures 版权与历史报告路径表述建议在发布前由作者确认；这些不构成"仓库内存在未授权第三方源码"或"关键测试失败"级别的阻塞。

### 是否可以进入下一阶段 GitHub 发布准备？
**可以**，但需满足两个前置条件：(1) 人工确认接受第 9 节第 1、6 项的合规口径；(2) 在有数据/权重的环境补做运行入口实机验证（第 9 节第 4 项）。在此之前，本阶段**未执行任何 Git 操作，未推送，未进入 Phase 4**，等待人工验收。
