# DS²-ABSA · Phase 3.6 标签体系溯源与 MELM 隔离方案审计 — 报告

- 仓库目录：`<本机>/Desktop/DS2-ABSA-GitHub/`（整理副本）
- 原始工作区：`<本机>/Desktop/大数据作业/`（只读查阅，未改动）
- 时间：2026-12-11
- 性质：**纯只读审计 + 方案设计**，不修复、不修改源码/测试/配置/结果、不移动或删除 MELM 文件、不改标签体系、不训练、不联网、不 Git 操作
- 证据原则：每条结论均给出具体文件、代码行、日志或实验记录依据；不凭文件名推断

---

## 〇、一句话结论

**三组正式实验实际采用 7 类编码标签体系**（O + B/I×3 情感 = 7 类，模型分类头预留 9 维但 conflict 在编码端被静默跳过）；当前 `test_label_consistency.py` 期望的 9 类来自 2026-12-06 在原数据集主目录做的本地 "label fix"，与实验代码版本不一致——属 Phase 2 整理时的版本混用。**推荐方案 A（保留 7 类为正式实现，修正测试）**。MELM 目录与核心代码零耦合、内部强耦合，建议整体隔离。当前仍不具备公开发布条件，需人工决策后进入修复阶段。

---

## 一、当前 7 类与历史 9 类标签映射对照

### 1. 当前整理仓库（7 类，实际生效）

`src/utils/data_utils.py:5-14`（SHA `211af1ea636f`）：
```
ID 0=O, 1=B-NEG, 2=I-NEG, 3=B-NEU, 4=I-NEU, 5=B-POS, 6=I-POS
```
配套 `src/utils/ABSATokenizer.py:8-12`（SHA `a777f1e50dab`）：`SENTIMENT_TAG = {negative:NEG, neutral:NEU, positive:POS}` —— **无 conflict**。`label_tokens()`（约 147 行）对未知极性 `continue` 静默跳过，故 conflict 方面词被编码为全 O。

但解码与模型头仍是 9：`src/utils/tagging.py:1-6`（SHA `efa4d6695667`）`TAG_SENTIMENT={1:neg,3:neu,5:pos,7:conflict}`；`src/model/BertForSL.py:8,14,17` 默认 `num_labels=9`、`nn.Linear(hidden,9)`、`CRF(9)`；`src/train_tag_bert.py:323`、`src/infer_tag_bert.py:72` 均传 `num_labels=9`。

### 2. 9 类版本（2026-12-06 本地 label fix 后）

`DS2-ABSA-main（原数据集）/utils/data_utils.py`（SHA `754d28d71f09`，时间戳 2026-12-06 09:14）：
```
ID 0=O, 1=B-NEG, 2=I-NEG, 3=B-NEU, 4=I-NEU, 5=B-POS, 6=I-POS, 7=B-CONFLICT, 8=I-CONFLICT
```
配套 `ABSATokenizer.py`（SHA `8e42b88d41c6`，同日）：`SENTIMENT_TAG` 增 `conflict:CONFLICT`，未知极性改为 `raise ValueError`。`tagging.py`（SHA 未变，2026-07-27）与模型头本就是 9 类，无需改。该版本内部自洽。

### 3. 关键辨析（纠正 Phase 3.5 的表述）

Phase 3.5 报告称"7 类来自实验版、9 类是官方原版"——**该判断不准确**。时间戳与 memory 记录证明：
- 2026-07-27 官方原始发布版就是 **7 类**（实验1代码归档 `05_代码` 保留原始时间戳，data_utils/ABSATokenizer 均为 7 类/3 情感）；9 维模型头是原作者"为 conflict 预留"（memory 2026-11-21:19 原文："utils/data_utils.py 只有 7 类标签但 BertForSL num_labels=9（conflict 预留）"）。
- 2026-11-23 实验1诊断文档写"LABEL_LIST 共 9 类、与 num_labels=9 一致"（`03_训练日志/5pct/baselines/tagbert_gap_diagnosis.md:33`）——这是**把模型头维度误当成标签映射数**的错误认知，memory 2026-12-05:42-45 已纠正。
- 2026-12-06 才在原数据集主目录正式把 7 类扩为 9 类，并新增 `test_label_consistency.py`（期望 9 类，SHA `bb5bba9c3b6f`）。

---

## 二、三组实验分别使用的标签体系（含证据）

### 实验一（Performance Comparison）—— 7 类编码，无 conflict 预测

证据链（均指向 7 类）：
1. **代码归档**：`代码合集/实验1 数据增强（总）/05_代码/utils/data_utils.py` = `211af1ea`（7 类）；`ABSATokenizer.py` = `a777f1e5`（3 情感，conflict 计数 0）；`train_tag_bert.py:323` / `infer_tag_bert.py:72` / `model/BertForSL.py:8` = 9 维头。即实验1运行时的代码就是"7 类编码 + 9 维头"混合态。
2. **训练日志**：`03_训练日志/2pct/2pct_tagbert_origin_paperfix_lr5e5_seed123_20261123_223044.log` 显示 `[seed-filter] kept 34/49 gold samples`、`Training samples: 34`、正常跑完多 epoch；无 conflict 标签记录。
3. **推理输出（决定性）**：`04_推理输出/5pct/tagbert/res_all5_gpt-3.5-turbo-0125_mix_iter1.csv` 列名 `ID,sentence,predictions`；全文 "conflict" 仅 9 次且**全部在 sentence（原文）列**，predictions 列极性只有 positive/negative/neutral，**零个 conflict 预测**。与 memory 2026-12-05:30"现有 TAG-BERT 预测 CSV 无 conflict"一致。
4. **gold 数据事实**（memory 2026-12-06:24）：Res14 train 含 conflict 68 条、sample5 含 conflict 3 条、sample2 无 conflict；这些 conflict 样本在 7 类编码下被静默吞为 O。

三骨干是否同体系：Paraphrase、INSTRUCTABSA 是生成式（`aspect is sentiment` 文本串），标签体系由输出文本决定，但共享同一 `data_utils.py`（7 类）与评估算子；实验1结果表（`表2_总表.md`）为 pair-level micro-F1，无 conflict 分类别列，与"3 类为主"口径一致。

### 实验二（Ablation）—— 7 类编码（无 conflict 证据）

1. **代码**：`实验 2消融实验（总）/DS2-ABSA-main/utils/data_utils.py` = `bfce5bdd`（7 类，仅比实验1版多 `raw_labels` 参数）；`ABSATokenizer.py` 3 情感；模型头 9。
2. **配置**：`ablation_res14_2pct_iter1/config.json` 明确 seeds `[123,42,2025]`、5 变体、iterations=1——**与实验一 seeds 123/456/789 不同，勿混淆**。
3. **日志与结果**：`ablation_res14_2pct_iter1.log`、`teacher_scores.csv`、`table4.csv` 中均无 conflict/标签体系记录；结果仅数值 F1，无法从结果反推 conflict 参与与否。结论：代码层面为 7 类编码，与实验一同源。

### 实验三（Label Quality）—— 生成式 4 类可预测，但正式指标用 3 类 macro

1. **评估代码**：`实验 3.../DS2-ABSA-main/utils/evaluation.py:13` `SENTIMENTS=[negative,neutral,positive,conflict]`，即评估器**识别 4 类**；`:118-124` 文档说明同时计算 4 类与 3 类 macro。
2. **预测数据**：整理仓库 `results/label_quality/tables/*.csv`（8 个）preds 列含 conflict 字符串（如 `res_key_iter1.csv` 出现 898 次），说明 InstructABSA 生成式模型**确实产出过 conflict 标签**。
3. **正式口径**：`results/label_quality/tables/report_table5.md:4` 明确 "Senti 口径：仅统计边界被成功召回的 aspect 的 **3 类 macro-F1**（论文 Table 5 条件口径，缺失 aspect 不计入）"；`eval_table5.py:148` 同时打印 4-class 与 3-class，报告采用 3-class。
4. **训练端**：`ABSATokenizer.py` 仍 3 情感，但实验三走生成式分支（`output_type=paraphrase/instruct`，直接用文本 polarity），不经 BIO 编码，故 conflict 以文本形式保留。

结论：实验三预测含 conflict，但正式 Table 5 指标排除 conflict（3 类 macro），与实验一/二"3 类为主口径"一致。

---

## 三、相关源码、脚本、配置、结果证据汇总

| 证据类型 | 文件/位置 | 关键内容 |
|---|---|---|
| 当前标签定义 | `src/utils/data_utils.py:5-14` | 7 类，ID 0-6 |
| 当前编码端 | `src/utils/ABSATokenizer.py:8-12,147` | 3 情感，conflict → `continue` 吞为 O |
| 当前解码端 | `src/utils/tagging.py:1-6` | 含 id7=conflict |
| 模型头 | `src/model/BertForSL.py:8,14,17` | num_labels=9, Linear(9)+CRF(9) |
| 训练/推理入口 | `src/train_tag_bert.py:323`, `infer_tag_bert.py:72` | num_labels=9 |
| 测试文件 | `src/test_label_consistency.py:29-39,52` | 期望 9 类含 B/I-CONFLICT |
| 实验1日志 | `03_训练日志/.../tagbert_origin_paperfix...seed123....log` | 正常训练，无 conflict |
| 实验1推理CSV | `04_推理输出/5pct/tagbert/res_all5_..._mix_iter1.csv` | predictions 列无 conflict（决定性） |
| 实验2配置 | `ablation_res14_2pct_iter1/config.json` | seeds 123/42/2025 |
| 实验3预测CSV | `results/label_quality/tables/res_key_iter1.csv` | preds 含 conflict |
| 实验3口径 | `results/label_quality/tables/report_table5.md:4` | 正式指标 3-class macro |
| 版本演变记录 | `.workbuddy/memory/2026-11-21.md:19`、`2026-12-05.md:42-46`、`2026-12-06.md:4-11` | 7 类原始→9 类修复的完整时间线 |

---

## 四、版本来源 SHA256 映射表

| SHA256(12) | 文件 | 标签体系 |
|---|---|---|
| `211af1ea636f` | 当前 `src/utils/data_utils.py`；实验1 `05_代码/utils/data_utils.py`；实验3 `DS2-ABSA-main/utils/data_utils.py` | 7 类 |
| `bfce5bdd3a31` | 实验2 `DS2-ABSA-main/utils/data_utils.py`（多 raw_labels 参数） | 7 类 |
| `754d28d71f09` | 原数据集主目录 `utils/data_utils.py`（12-06 label fix 后） | 9 类 |
| `a777f1e50dab` | 当前 `src/utils/ABSATokenizer.py`；实验1归档版 | 3 情感（7 类配套） |
| `8e42b88d41c6` | 原数据集主目录 `ABSATokenizer.py`（12-06 后） | 4 情感（9 类配套） |
| `efa4d6695667` | 当前 `src/utils/tagging.py` | 解码含 id7 conflict（两版共用，未变） |
| `bb5bba9c3b6f` | 当前 `src/test_label_consistency.py`；原数据集主目录同名文件 | 9 类测试（12-06 新增） |

**来源映射结论**：Phase 2 整理时，`data_utils.py`/`ABSATokenizer.py` 取自实验1代码归档（7 类），`test_label_consistency.py` 取自原数据集主目录（9 类测试）——两者来自不同时间点的不同版本，混用导致测试失败。这是版本选择问题，不是代码逻辑 bug。

---

## 五、7 类与 9 类兼容性分析

| 维度 | 7 类（当前实验代码） | 9 类（12-06 修复版） |
|---|---|---|
| 编码端 | conflict 静默 → O | conflict → id7/8 |
| 模型头 | 9 维（id7/8 从未被训练，随机初始化） | 9 维（id7/8 可训练） |
| 解码端 | TAG_SENTIMENT 含 id7，但从不产出 | 一致 |
| 与正式结果关系 | 实验一/二/三正式结果基于此（conflict 不参与/被吞/排除） | 12 月独立诊断实验（E0-E3）基于此，非三组正式结果 |
| 与现有 checkpoint | 兼容（权重形状同为 9 维） | 兼容（形状相同），但语义不同：换 9 类需重训才有 conflict 能力 |
| 切换影响 | — | 若强行把 9 类编码套到现有 7 类训练出的 checkpoint，id7/8 行仍是未训练随机值，预测不可信 |

关键点：两版**模型权重形状相同（都是 9）**，故"切换"不会报形状错，但会静默改变语义——这是风险点，不能仅靠"能跑通"判断版本正确。

---

## 六、方案 A/B/C 评估与推荐

**方案 A（保留 7 类为正式实现，修正测试）— 推荐**
- 支持证据：三组正式实验代码全部 7 类（SHA 映射）；实验1推理 CSV predictions 零 conflict（决定性）；实验3正式指标为 3-class macro；官方 2026-07-27 原版即 7 类（9 维头是预留）；9 类测试与 E0-E3 是 12 月独立诊断实验产物。
- 处理：将 `test_label_consistency.py` 对齐 7 类实现（或标注为"9 类扩展测试、不作为正式实验验收项"）；README 明确"正式实验 7 类、conflict 不参与正式指标；9 类为本地扩展"；如需 conflict 能力，另立扩展目录（方案 C）。
- 影响：正式结果/ checkpoint 无需改动，风险最低。

**方案 B（恢复 9 类为正式实现）— 不推荐**
- 前提不成立：无证据表明三组正式实验用 9 类；相反有决定性反证（推理 CSV 无 conflict、diagnosis 文档的错误认知已被 memory 纠正）。9 类版产生于正式实验之后（12-06）。
- 若强行采用：需重训全部 checkpoint、重算三组正式结果，且结果与论文/现有报告不再对应——代价极大且无依据。

**方案 C（区分正式 7 类与扩展 9 类）— 可作为 A 的后续增强**
- 条件成立：conflict 确实是独立扩展/诊断（12 月 E0-E3 实验即为证），与正式实验用途不同。
- 处理：保留 7 类为正式实现；把 9 类相关文件（9 类 data_utils/ABSATokenizer、test_label_consistency、E0-E3 脚本与说明）组织为独立 `extensions/conflict-9class/` 并标注"需重训、不保证与正式 checkpoint 兼容"。
- 影响：需新增目录与文档，但不触碰正式结果。

**推荐：先执行 A（修正测试口径 + 文档说明），再视需要执行 C。** 证据充分，无需等待更多信息即可对"哪套是正式实现"下结论。

---

## 七、MELM 文件来源和依赖关系

### 1. 文件归属

| 文件 | 归属 | 依据 |
|---|---|---|
| `data.py`, `data_gen.py`, `generate.py`, `trainer.py` | 上游 MELM 官方代码的 ABSA 改造版 | 官方仓库有同名文件；本项目版 diff 数百行（NER 标签→ABSA 标签、新增设备/argparse 等），Phase 3.5 已核实 |
| `labels.py` | 本项目编写（ABSA 标签映射+seed words） | 官方仓库无此文件；内容为 ABSA 情感标签 |
| `convert_absa_to_conll.py`, `convert_conll_to_synthetic.py` | 本项目编写的适配脚本 | 官方仓库无此文件；用途为 ABSA JSON↔CoNLL 转换 |
| `README_LICENSE.md` | 本项目 Phase 3.5 新增的说明文档 | 无许可问题 |

### 2. 依赖关系

- **目录内部强耦合**：`labels.py` 被 6 个文件依赖；`trainer.py`→`data.py`→`labels.py`；`generate.py`→`data_gen.py`→`labels.py`；两个 convert 脚本→`labels.py`。采用裸模块名 import（`from labels import ...`），需在该目录内运行。
- **与核心代码零耦合**：全仓库扫描确认，没有任何 `from MELM_official import ...` 或类似代码 import；MELM 是独立数据生成管线，训练/推理主流程不调用它。
- **自编适配代码**：`convert_*.py` 仅依赖 `labels.py`，不 import 上游改造核心（data/data_gen/generate/trainer），技术上可分离；但它们本身是改造版配套产物，单独保留意义有限。实验1其他 MELM 脚本（`make_melm_2pct.py` 等）在实验脚本目录、用 BERT-MLM 自编，不 import MELM 目录内模块，隔离不受影响。

---

## 八、MELM 隔离后的实验复现影响

1. **哪些脚本会失效**：`src/MELM_official/` 内的 trainer/generate/data/data_gen 在隔离后无法运行（它们依赖彼此）。核心训练/推理脚本（`train_*.py`/`infer_*.py`）**不依赖 MELM 目录，不受影响**。
2. **实验一 MELM 基线复现**：实验一 MELM 结果由两类途径产生——(a) 官方 XLM-R MELM 管线（需 `src/MELM_official/`）生成 `all{2,5}_melm_key.json`；(b) 自编 paperfix/v3 变体（实验脚本目录，BERT-MLM，不依赖该目录）。隔离后 (a) 类数据需用户自行获取上游代码生成；(b) 类不受影响。
3. **正式结果保留**：`results/performance/` 中 Origin/MELM/DS²-ABSA 全部 F1 与报告继续保留，不因隔离删除（结果是研究记录，代码可再获取）。
4. **requirements.txt**：`tqdm` 仅被 `MELM_official/trainer.py` 硬 import；若隔离该目录，`tqdm` 可从核心 requirements 移除（或标注"仅 MELM 复现需要"）。其余核心包不受影响。
5. **告知用户方式**：README 与 `data/README.md` 增加"MELM 基线复现前置条件：本仓库不分发 MELM 官方源码及其改造副本；请从 `https://github.com/RandyZhouRan/MELM`（ACL 2022, `2022.acl-long.160`）自行获取并按 `src/MELM_official/README_LICENSE.md` 的说明使用；上游无 LICENSE，使用者需自行判断合规"。

**推荐隔离方式**：整体隔离 `src/MELM_official/`（7 个 py + README_LICENSE.md）到仓库外归档，README 保留链接与引用；不尝试拆分（内部强耦合、拆分后无实际功能）。若后续取得上游书面授权再恢复。

---

## 九、推荐的公开仓库组织方式

1. 正式实现：保留 7 类标签（`data_utils.py`/`ABSATokenizer.py` 现状）；修正或重分类 `test_label_consistency.py`。
2. conflict 扩展（可选，方案 C）：新建 `extensions/conflict-9class/`，收纳 12 月 label fix 版与 E0-E3 诊断脚本，标注"独立扩展、需重训"。
3. MELM：隔离 `src/MELM_official/`；README 保留官方链接、论文引用、结果表；requirements 标注 tqdm 归属。
4. 文档：README 明确标签体系、seeds 口径、Oral 来源、结果—代码版本对应。

---

## 十、README 需要修改的内容（本阶段不修改，仅列出）

| 文件 | 位置 | 建议修改 |
|---|---|---|
| 根 `README.md` | 方法/技术栈段（约 100 行）后 | 新增"标签体系"小节：正式实验 7 类（O+B/I×3），conflict 不参与正式指标；9 类为本地扩展（链接到扩展目录）。 |
| 根 `README.md` | 约 109、131、166 行 | MELM 目录描述改为"已隔离，需用户自取上游代码"；tqdm 标注为 MELM 复现可选依赖；保留结果表不动。 |
| `experiments/exp1_performance/README.md` | 结果表后 | 标注"pair-level micro-F1 为 3 类情感口径；conflict 未参与"；保留 seeds 123/456/789 与单 seed 说明。 |
| `experiments/exp2_ablation/README.md` | 配置说明 | 保留 seeds 123/42/2025；补一句"消融基于 7 类编码、Paraphrase 生成式评估"。 |
| `experiments/exp3_label_quality/README.md` | 第 8 行 | 已写"3 类 macro-F1"，补充"预测 CSV 含 conflict，但正式 Table 5 指标排除，符合论文条件口径"。 |
| `data/README.md` | 第 30 行 XLM-R/MELM | 说明 MELM 上游获取方式与无 LICENSE 现状。 |
| `docs/references/README.md` | MELM 条目 | 已记录许可阻塞；隔离后补"代码已移出公开仓库"。 |
| `src/MELM_official/README_LICENSE.md` | 第四节方案 | 若采用隔离方案，勾选方案①并记录执行日期（由人工执行）。 |

---

## 十一、尚未解决的问题

1. 人工决策：标签方案选 A / A+C / B（本报告推荐 A，再视需要 C）。
2. 人工决策：MELM 是否按推荐整体隔离；隔离后是否需要补 conflict 扩展目录。
3. 若执行修复，需在修改后重跑 `test_label_consistency.py` 与最小验证（本阶段未运行任何测试，遵守只读约束）。
4. 9 类 E0-E3 诊断实验（12 月）产物是否随仓库公开、以何种形式标注，尚未决定。
5. 隔离 MELM 后 `requirements.txt` 中 tqdm 的归类调整需人工确认。

---

## 十二、四个明确回答

**Q1：正式研究代码应采用 7 类还是 9 类？**
→ **7 类**。三组正式实验的代码、推理输出（predictions 无 conflict）、正式指标口径（3-class macro）和官方原始发布版（2026-07-27）全部指向 7 类；9 类是 12 月本地诊断扩展，不是正式实验版本。

**Q2：`test_label_consistency.py` 应如何处理？**
→ 它期望 9 类，与正式 7 类实现不符。推荐将其对齐 7 类（改为断言 7 类映射、移除 conflict 编码断言），或明确标注为"9 类扩展测试、不作为正式实验验收项"并移入扩展目录。本阶段未修改。

**Q3：MELM 是否应从公开仓库隔离？**
→ **是（推荐）**。上游无 LICENSE、无书面授权，不得公开；MELM 目录与核心代码零耦合，整体隔离不影响训练/推理与正式结果保留；需保留官方链接、论文引用与结果表，并告知用户自取上游代码。

**Q4：是否可以进入实际修复阶段？**
→ 需先由人工确认标签方案（A/A+C）与 MELM 隔离方案，之后可进入修复阶段。**在此之前不建议进入**；本阶段已完成全部只读审计与方案设计，等待人工验收。

---

*本阶段全程只读：未修改任何源码、测试、配置、CSV、JSON、实验结果；未移动或删除 MELM 文件；未训练、未联网下载、未调用外部 API；未执行任何 Git 操作。唯一写入为本文档。*
