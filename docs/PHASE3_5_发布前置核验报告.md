# DS²-ABSA · Phase 3.5 发布前版权来源审计与最小运行验证 — 核验报告

- 仓库目录：`<本机>/Desktop/DS2-ABSA-GitHub/`（本阶段唯一操作对象）
- 时间：2026-12-11
- 性质：承接 Phase 1（只读审计）、Phase 2（仓库整合）、Phase 3（代码精简），本阶段仅解决遗留的版权/来源/运行/统计问题，**不进行新一轮大规模整理**
- 边界：原始工作区零改动；未修改任何正式实验指标与结果；未训练、未跑正式实验、未调用任何 GPT/外部模型 API；未上传 GitHub；**未执行任何 Git add/commit/push**（该目录仍非 Git 仓库）
- 结论摘要：**尚不适合公开发布**。存在 2 项实质发布阻塞（MELM 上游无再分发许可、标签一致性测试失败），另有 3 项需人工决策。详见第八、九节。

---

## 〇、开始前基线（只读记录）

| 项目 | 数值 |
|---|---|
| Git 状态 | 非 Git 仓库（`fatal: not a git repository`），无 `.git` 目录 |
| 仓库体积 | 35 MB |
| 文件数（含隐藏） | 577 |
| 文件数（不含隐藏） | 576 |
| 目录数 | 68 |
| results 文件数 | 429 |
| **results 全量指纹**（路径排序后聚合 SHA256） | `794d88de4bfb8b57bff8358eb5fecda6c9ce95bc822b4f02b57b425bf00976db` |

8 个关键正式结果文件 SHA256 前 16 位（与 Phase 3 报告完全一致）：
`表2_总表.md`=7cdc3bf5…、`表2_最终结果与配置_2pct_5pct.md`=41bdc17d…、`table4.csv`=79276ad7…、`teacher_scores.csv`=331202a2…、`config.json`=c73d81a3…、`report_table5.md`=8f387eb8…、`alignment_metrics.jsonl`=d7f03651…、`table5_metrics.jsonl`=f91ce53b…。

---

## 一、brainstorm_output 来源和许可审计（任务一）—— ✅ 已澄清，可保留

### 1. 五个文件的内容

| 文件 | 大小 | 内容性质 |
|---|---:|---|
| `aspects.py` | 10.6 KB | 方面词候选池：laptop 10 类 / restaurant 7 类，每类一组英文方面短语（如 "battery life"、"wait time"） |
| `categories.py` | 340 B | 方面类别名列表（laptop 10 项、restaurant 7 项） |
| `objects.py` | 47 KB | 评论主体（review subject）候选池：**完整英文描述句**（如 "A cozy, family-owned Italian bistro…"），lap 260 条 / res 261 条 |
| `opinions.py` | 18.9 KB | 观点词候选池：按类别组织的 `[词, 极性]` 二元组（positive/negative/neutral） |
| `sentiments.py` | 96 B | 情感模式列表：`a consistent sentiment / mixed sentiments / implicit sentiments` |

它们**不是** Prompt 模板，也不是带 API Key 的生成脚本；`objects.py` 虽然是完整句子而非单词，但用途仍是"随机采样填充 prompt 槽位"的候选属性池。

### 2. 来源（已核实）

- 5 个文件的 SHA256 与原始工作区 `DS2-ABSA-main（原数据集）/brainstorm_output/` **逐字节一致**（aspects=2f30ca3d…, objects=a9538d8e2… 等）。
- 文件时间戳（2026-07-27 00:47）与官方仓库的 `LICENSE`、`README.md` **完全一致**，说明它们是**作者官方仓库随代码一并 release 的候选属性池**，不是本项目开发过程中自行生成的。
- 原始 README 第 31–42 行明确：`brainstorm_output/` 是 coarse-to-fine brainstorming 构建的 "released candidate pools"，供 key-point 合成采样使用。
- Phase 3 报告称其"属 GPT brainstorming 阶段生成"——就内容生成方式而言属实（论文方法用 GPT-3.5 brainstorm 出候选池），但**关键事实是：它已作为官方 MIT 仓库的一部分公开发布**，这一点此前未记录。

### 3. 许可

- 作者官方仓库根 `LICENSE` = **MIT License, Copyright (c) 2025 Hongling Xu et al.**，README 明确 "This project is released under the MIT License"。
- 因此这些词表随官方 MIT 仓库授权分发，本整理副本按字节保留、未改写，**复用根目录 LICENSE 的原作者 MIT 声明即可，无需另立许可**。
- 未发现任何第三方数据集/网站的受限内容，未发现生成脚本或人工整理记录（原始仓库无生成这些词表的脚本）。

### 4. 是否核心必要输入 / 能否外置

- **是核心硬依赖**：`src/utils_prompt/get_keypoint_prompts.py` 第 3–7 行硬 import 这 5 个模块（lap_at/res_at、lap_ac/res_ac、lap_objects/res_objects、lap_opinions/res_opinions、sentiments），用于 key-point 数据合成。移除会导致该模块 import 失败。
- **可外置为 JSON/TXT 且不改调用逻辑**：可把每个 py 的变量序列化为 JSON，再用一个同名 shim 模块 `from json import load` 回填同名变量，调用方零改动。但此改造会引入新文件与加载路径，**属于较大改动，本阶段未执行**。鉴于许可已澄清（官方 MIT），**无需外置，保留现状即可**。

### 5. 处理结论

保留原文件；本阶段未改动词表本身；已在 README 与 references 中如实标注来源。**A 类（已解决）**。

---

## 二、MELM_official 上游来源和许可证审计（任务二）—— ❌ 发布阻塞

### 1. 上游识别与版本

- 上游项目：**MELM**，官方仓库 `https://github.com/RandyZhouRan/MELM`，论文 ACL 2022 `2022.acl-long.160`。
- 官方最新 commit：`662c6dcb7dbed52df45a7036f8cfb14cd8f92a37`（2022-06-18）。

### 2. 许可证核查（已核实）

- GitHub API 显示官方仓库 `license: null`，根目录文件列表为 `.DS_Store / 01_train.sh / 02_generate.sh / README.md / ckpt / data / data.py / data_gen.py / generate.py / trainer.py`，**无任何 LICENSE / NOTICE / COPYING**，README 亦无许可声明。
- 结论：**上游未授予明确再分发许可**。按任务约束，不得擅自认定为 MIT、不得自行编写许可证、不得仅凭公开可访问推定可再分发、不得依赖根 MIT 覆盖。

### 3. 本项目副本的来源与修改程度

- 实际来源：`代码合集/实验1 数据增强（2%）/05_代码脚本/MELM_official/`，7 个文件逐字节一致（Phase 3 报告记为 `DS2-ABSA-main（原数据集）/MELM_official/`，**该记载不准确，已在 README_LICENSE.md 更正**）。
- 与官方源码相比是**实质性改造版**（diff 数百行）：NER 标签（PER/ORG/LOC/MISC）改为 ABSA 情感标签（NEG/NEU/POS/CON）；新增 `labels.py`、`convert_absa_to_conll.py`、`convert_conll_to_synthetic.py`（上游无）；改写 import、新增设备选择/argparse。故既继承上游来源不明问题，又含本项目改造。

### 4. 处理

- 已重写 `src/MELM_official/README_LICENSE.md`（改动前已备份），记录上游地址、commit、许可证结论、修改情况与三种处置方案；**未删除/重命名/改写任何代码文件，未声明为原创，未改根目录 MIT LICENSE**。
- 因上游无许可，**该目录当前不得公开**。三方案供人工决策：①隔离/移除目录仅保留链接引用（推荐，但基线复现需用户自取上游）；②整体删除；③取得作者书面授权后再公开。
- **C 类（发布阻塞）**。

---

## 三、论文与引用信息核查（任务三）—— ✅ 部分已核实

| 项目 | 结果 | 来源 |
|---|---|---|
| Anthology ID | `2025.acl-long.752` ✅ | ACL Anthology 官方页 |
| DOI | `10.18653/v1/2025.acl-long.752` ✅ | ACL Anthology 官方页 |
| 标题/作者/页码 | DS2-ABSA, Xu/Zhang/Wang/Xu, pp.15460–15478, ACL 2025 Long Papers ✅ | ACL Anthology 官方页 |
| arXiv ID | **未核实**：arXiv 官方 API 按精确标题与 "DS2-ABSA" 检索均 0 结果，Anthology 页无 arXiv 链接 | arXiv API + Anthology |
| 是否 Oral | 原作者官方 GitHub README 自述 "ACL 2025 Oral Paper"；**ACL Anthology 页面不标注 Oral/Poster**（该站无此字段）。故 Oral 仅有"官方仓库自述"依据，非 Anthology 官方标注 | 官方仓库 README + Anthology |
| MELM 元数据 | ACL 2022 `2022.acl-long.160`，DOI `10.18653/v1/2022.acl-long.160` ✅ | ACL Anthology 官方页 |

已据此更新 `README.md`（第 7 行、许可段）与 `docs/references/README.md`，只补确认过的信息，未填任何推测 ID。

---

## 四、独立环境最小运行验证（任务四）—— ⚠️ 部分通过 + 发现实质错误

### 环境隔离

- 在仓库**外** `/tmp/ds2absa_p35_venv` 建独立 venv，用 `--system-site-packages` 复用 `aq-chronos2` 已装依赖：torch **2.15.0**、transformers **5.23.0**、numpy、pandas、tqdm。**未升级任何核心依赖**。
- 网络不可用，无法补装缺失的 `torchcrf / fuzzywuzzy / editdistance / nltk / sentencepiece`（本地各环境也没有）。
- 测试产生的 `__pycache__` 已全部清除（9 个目录），仓库文件数恢复 577。

### 验证结果

| 项目 | 结果 | 说明 |
|---|---|---|
| Python 语法编译（`compileall src`） | ✅ 通过 | 全部 .py 无语法错误 |
| 核心模块 import | ⚠️ 9 OK / 4 失败 | 失败 4 项均因缺 `torchcrf`/`fuzzywuzzy`（`BertForSL`/`train_tag_bert`/`infer_tag_bert`/`label_refine`），属依赖缺失，非代码错误；`absa_eval`、`utils.*`、`Seq2Seq`、`prompts.*`、`get_keypoint_prompts` 均 OK |
| 词表模块 import | ✅ 通过 | 5 个模块全部导入成功；lap_objects=260、res_objects=261、sentiments=3 |
| `test_absa_eval.py` | ✅ **12/12 全通过** | 核心评估逻辑正确 |
| `verify_env.py` | ❌ 未在禁权重条件下运行 | 脚本硬依赖本地模型权重（`~/Desktop/复现论文/models/{bert,t5,tk-instruct}`）并加载数据，任务禁止下载权重/数据，故不执行；需在有权重环境人工运行 |
| `test_label_consistency.py` | ❌ **实质失败：7 项中 5 FAIL + 1 ERROR，仅 1 通过** | 详见下 |

### ⚠️ 关键实质错误（非环境问题）

`test_label_consistency.py` 期望 9 类标签（含 `B-CONFLICT`/`I-CONFLICT`），但当前 `src/utils/data_utils.py` 的 `LABEL_LIST["absa"]` 只有 **7 类**（无 CONFLICT）。根因对比：

- 官方原始版 `DS2-ABSA-main（原数据集）/utils/data_utils.py` = **9 类**（含 CONFLICT），与其 `test_label_consistency.py` 一致；
- Phase 2 采用的 canonical 来源 `代码合集/实验1 数据增强（总）/05_代码/utils/data_utils.py` = **7 类**（无 CONFLICT）。

即 **Phase 2 选取源码版本时，data_utils.py 取了 7 类版，而测试文件取了 9 类版，二者不匹配**。这会导致 conflict 情感无法编码（测试 `The food is good but bad.` 期望 `B-CONFLICT` 实际编码为 `[]`）。本阶段按约束**不修改代码/测试/结果**，如实记录为发布阻塞项，**C 类**。需人工决定：将 data_utils.py 对齐官方 9 类版（须评估对训练 `num_labels=9` 与现有结果的影响），或将测试对齐 7 类实现（须评估是否放弃 conflict 类别）。

### 无法完成项的环境与命令（供人工验证）

```
# 有权重/数据、且可联网或已缓存依赖的环境：
cd <repo>/src
python -m pip install torchcrf fuzzywuzzy editdistance nltk sentencepiece
HF_HUB_OFFLINE=0 python verify_env.py          # 需本地 bert/t5/tk-instruct 权重
python -m unittest test_label_consistency -v   # 需先解决 7/9 类标签不一致
```

---

## 五、文件数量核算（任务五）

### 统计口径说明

| 口径问题 | 说明 |
|---|---|
| 是否含隐藏文件 | 分别给出：当前仓库含隐藏 **577**、不含隐藏 **576**（唯一隐藏文件是 `.gitignore`） |
| 是否含审计报告 | Phase 3 已把 `_audit/`（7 个内部核验文件）移到仓库外归档，**不在当前仓库** |
| 是否含目录 | 文件数不含目录；当前目录数 68 |
| 是否含仓库外备份/隔离区 | **不含**。三处均在仓库外：备份 649 文件、隔离区 73 文件、审计归档 11 文件（含本阶段 phase3_5_backup 4 个） |

### 数字关系（实测，含隐藏口径）

以 Phase 3 备份快照（精简前，649 文件）为基准：

```
649 (备份) − 73 (移入 trash) − 7 (_audit 移出) + 8 (新增) = 577 (当前) ✅
```

- 移出 73：= trash 实测文件数 73（0 字节标记 53 + 跨目录重复 md 10 + .DS_Store 5 + exp1 误入 sh 3 + 临时锁 1 + 错放 sh 1）。
- _audit 移出 7：内部审计文件移到仓库外归档。
- 新增 8：brainstorm_output 5 + `PHASE3_代码精简交付报告.md` + `figures/README.md` + `src/MELM_official/README_LICENSE.md`。

### 对 Phase 3 报告 648/576/73/5 的核对

| 报告数字 | 实测核对 | 结论 |
|---|---|---|
| 精简前 648 | 备份快照实测 **649**（含根 `.DS_Store`） | ⚠️ 差 1：报告记 648，实测 649。属记录的口径偏差（可能未计根 `.DS_Store`），**不强行调平** |
| 精简后 576 | 当前不含隐藏文件数 = **576** | ✅ 一致 |
| 移出 73 | trash 实测 = **73** | ✅ 一致 |
| 补回 5 | brainstorm_output 实测 = **5** | ✅ 一致 |

**口径提醒**：648 与 576 不是同一口径（648 含隐藏、576 不含隐藏），因此 `648−73+5≠576` 属口径混用，不能据此判断错误；正确的同口径关系见上式（649→577）。报告中已如实指出，未人为调整数字。

---

## 六、正式实验结果 SHA256 复核

- results 全量指纹：基线 `794d88de…` → 复核 `794d88de…` ✅ 完全一致。
- 8 个关键文件 SHA256 前 16 位均与基线一致（见第〇节）。
- 结论：**本阶段零改动任何正式实验数据/指标**。

---

## 七、本阶段修改文件清单

本阶段共修改 **3 个文档文件**（均在整理副本内，改动前已备份到仓库外 `DS2-ABSA-GitHub_Audit_Archive_20261211/phase3_5_backup/`）：

| # | 文件 | 改动 | 备份 |
|---|---|---|---|
| 1 | `README.md` | 第 7 行补已核实 DOI/页码/Oral 口径/arXiv 未核实；许可段更正 MELM 描述为"上游无 LICENSE、发布阻塞" | `README.md.bak` |
| 2 | `docs/references/README.md` | 补全 DS²-ABSA DOI/作者/Oral 依据/arXiv 未核实；MELM 条目补 ACL 2022 元数据与许可阻塞说明 | `references_README.md.bak` |
| 3 | `src/MELM_official/README_LICENSE.md` | 重写：上游仓库/commit/无 LICENSE 结论/源码改造对比/三处置方案/更正来源路径 | `README_LICENSE.md.bak` |

未改动任何代码文件、任何正式结果、根目录 `LICENSE` 或 `requirements.txt`。新增文档 `docs/PHASE3_5_发布前置核验报告.md`（本文件）。

逐条改动说明见上表与第三、二节。

---

## 八、未解决问题清单（三类）

### A. 已解决

1. brainstorm_output 来源与许可澄清：官方仓库 MIT 随代码 release，可合法保留（第一节）。
2. 论文 DOI/Anthology ID/作者/页码核实并同步 README；MELM 论文元数据核实（第三节）。
3. 语法编译检查通过；test_absa_eval 12/12 通过；词表 import 通过；正式结果 SHA256 复核一致（第四、六节）。
4. 文件数量口径实测并解释，指出 Phase 3 报告 648 的 1 项记录偏差（第五节）。

### B. 需要人工确认

1. **标签体系 7 类 vs 9 类**：是否将 `data_utils.py` 对齐官方 9 类版（含 CONFLICT），还是将测试对齐 7 类实现？影响 conflict 情感支持、训练 num_labels 与现有结果口径（第四节）。
2. **MELM_official 处置方案**：选隔离/移除（推荐）、整体删除，还是取得上游书面授权后保留（第二节）。
3. **Oral 表述**：是否接受"以官方仓库自述为据"在 README 写 Oral（Anthology 无此标注）；arXiv ID 保持"未核实"（第三节）。
4. **verify_env.py 与 test_label_consistency.py 人工复跑**：在含本地权重/完整依赖的环境按第四节命令验证。

### C. 发布阻塞

1. **MELM_official 上游无明确再分发许可**：官方仓库无 LICENSE，`license: null`，不得公开该目录，须人工决策（第二节）。
2. **关键运行验证存在实质性错误**：`test_label_consistency.py` 5 FAIL + 1 ERROR（7/9 类标签不一致），属代码层不一致，非环境问题（第四节）。

---

## 九、是否具备公开发布条件

**结论：当前 DS²-ABSA 仓库不具备公开发布条件。**

尽管核心源码、三组实验正式结果、Demo 与文档已整理完毕且正式数据零改动，但存在两项实质性阻塞：

1. `src/MELM_official/` 第三方代码的上游（ACL 2022 MELM 官方仓库）**无任何再分发许可**，按约束不得公开该目录，且不得擅自认定为 MIT 或依赖根 MIT 覆盖；
2. `test_label_consistency.py` 暴露 **7 类 vs 9 类标签的实现/测试不一致**（conflict 情感无法编码），属关键运行验证的实质性错误。

在此之前**不能给出"可以发布"的结论**。建议顺序：先由人工决策标签体系（B1）与 MELM 处置（B2）→ 修复后重跑最小验证 → 闭环后再进入 Phase 4 发布验收。

本阶段已停止，**未执行任何 Git 操作，未进入 GitHub 发布阶段**，等待人工验收。
