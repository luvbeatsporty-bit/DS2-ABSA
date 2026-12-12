# DS²-ABSA — Phase 3.8 GitHub 公开发布前最终审计报告

- 审计日期：2026-12-11
- 审计对象：`<PROJECT_ROOT>`
- 原始工作区：`<ORIGINAL_WORKSPACE>`（本次未修改）
- 审计性质：**纯只读**。未修改任何源码/测试/配置/文档/LICENSE/结果，未移动删除文件，未联网下载，未安装依赖，未执行任何 Git 写操作。唯一写入为本报告。

---

## 1. 执行摘要

| 结论项 | 结果 |
|---|---|
| 仓库身份与完整性 | ✅ 目录独立、结构符合 Phase 3.7、results=429、MELM 已隔离、备份区存在 |
| 明文密钥/凭据 | ✅ **未发现**（0 高置信密钥、0 凭据文件） |
| 不应公开的个人信息/用户数据 | ⚠️ 无邮箱/手机/身份证/用户上传数据；**但 Phase 3.7 报告含 4 处本机用户名路径** |
| 未授权第三方源码 | ✅ 未发现（MELM 源码已隔离；brainstorm_output 为官方 MIT；适配脚本为自编） |
| 根 LICENSE | ✅ 仍为原作者 MIT，无错误授权范围表述 |
| 正式结果 SHA256 | ✅ 429 文件聚合 `794d88de…`，与 Phase 3.7 基线一致（未改动） |
| Git 状态 | 非 Git 仓库（无 `.git`），未初始化、未做任何 Git 操作 |
| **是否可进入 GitHub 发布操作** | **条件性可进入**：无 BLOCKER；有 3 项 SHOULD FIX 建议在发布前处理（均不涉及正式结果/源码），其中 1 项涉及本机路径泄露应优先处理 |

**总体判断**：仓库不存在发布硬阻塞。发布前建议完成 3 项 SHOULD FIX（尤其 Phase 3.7 报告的本机路径脱敏），之后可进入 Git 初始化与发布准备。

---

## 2. 当前仓库结构与规模

| 指标 | 数值 |
|---|---|
| 文件总数（含隐藏） | 572 |
| 文件总数（不含隐藏） | 571 |
| 目录数 | 67 |
| 仓库总大小 | 35 MB |
| results 文件数 | 429 |
| 顶层结构 | README.md / LICENSE / requirements.txt / .gitignore / configs / data / demo / docs / experiments / figures / results / src |

**与 Phase 3.7 基线清单差异（精确）**：
- 新增 1 个：`docs/PHASE3_7_正式修复与发布前整理报告.md`（该报告在基线统计后写入，预期内）。
- 移除 8 个：原 `src/MELM_official/` 下全部文件（Phase 3.7 已整体隔离，预期内）。
- 无其他增删改。

**最大 20 个文件及用途**（按体积排序，前 20）：
| 文件 | 大小 | 用途 |
|---|---|---|
| `results/label_quality/tables/res_key_iter{0,1}.csv` | 5.5M / 5.4M | 实验三 Key-point 逐样本预测（可复核证据） |
| `results/label_quality/tables/lap_key_iter{0,1}.csv` | 4.2M / 4.2M | 实验三 Lap14 逐样本预测 |
| `results/label_quality/tables/{res,lap}_ins_iter{0,1}.csv` | 各 ~1.2M | 实验三 Instance-driven 逐样本预测 |
| `demo/Restaurant-Insight/screenshots/*.png`（11 张） | 168K–948K | Demo 界面截图（应用展示，非研究数据） |
| `results/performance/2shot/logs/2pct_queue.log` | 168K | 实验一训练队列日志 |

**空目录**：无（`figures/` 含一个说明 README，非空）。**临时/缓存文件**：无 `.tmp/.bak/.swp/.DS_Store/*.pyc`，`__pycache__` 目录数 0。

检查方式：`find` 遍历全部文件 + `du -h | sort -rh` + 与 Phase 3.7 基线清单 `comm` 差集。未凭文件名删除或判定任何文件无用。

---

## 3. 隐私与敏感信息扫描结果

**扫描范围**：全仓所有文本文件（.py/.sh/.md/.json/.jsonl/.csv/.txt/.yaml 等），`grep -rIn` 递归，排除二进制。

| 检查项 | 结果 | 证据 |
|---|---|---|
| 邮箱地址 | 0 处 | 正则 `[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}` 全仓 0 命中 |
| 手机号/身份证/学号 | 0 处 | 正则 `1[3-9][0-9]{9}` / `[0-9]{17}[0-9Xx]` / 关键词"学号/身份证/手机号" 0 命中；唯一 12 位数字命中是 SHA 前缀误报 |
| 真实姓名 | 0 处（正文） | 论文作者 Hongling Xu 等仅出现在 LICENSE 版权行与 references 的论文元数据中，属公开学术信息 |
| **本机用户名路径** | **4 处** | `docs/PHASE3_7_正式修复与发布前整理报告.md` 第 4/5/6/64 行：本机 home 下绝对路径（现以 `<PROJECT_ROOT>` / `<ORIGINAL_WORKSPACE>` / `<BACKUP_ROOT>` 表示，详见第 5 节） |

**个人信息判定**：论文作者姓名、公开 GitHub 用户名（frontend 链接）、论文 DOI/Anthology ID 均为正常学术元数据，不作为隐私泄露。唯一的个人信息暴露是本机用户名字符串（由 Phase 3.7 报告引入）。

---

## 4. 密钥与凭据扫描结果

**扫描方式**：三层正则（高置信 key 前缀 `sk-`/`ghp_`/`AKIA`/`AIza`/`xox` 等；赋值型 `KEY=value` 长字符串；凭据文件枚举），并逐一复核命中语境。

| 检查项 | 结果 | 证据 |
|---|---|---|
| 高置信密钥前缀 | **0 处** | `sk-[A-Za-z0-9]{20,}` / `ghp_` / `AKIA` / `AIza` / `xox[baprs]-` 全仓 0 命中 |
| 赋值型密钥字段 | **0 处** | `(API_KEY\|SECRET\|TOKEN\|PASSWORD)[:=]长串` 0 命中 |
| .env / 凭据文件 | **0 个** | 无 `.env*`、无 `*credential*`/`*secret*`/`id_rsa*`/`*.pem`/`*.key` |
| 含凭据 URL | 0 处 | 无 `://user:pass@` 形式 |

**误报说明（非密钥）**：
- `demo/Restaurant-Insight/backend/test_csv_parser.py:60-61`：`../../etc/passwd` 是路径穿越安全测试用例，`passwd.csv` 是断言期望文件名——安全测试代码，非凭据。
- `results/label_quality/tables/res_key_iter*.csv` 中 60+ 处 "secret password"：是合成餐厅评论文本（speakeasy bar "secret password entrance" 语义），非密钥。
- `src/scripts/generate_synthetic_data.py:34` 的 `export OPENAI_API_KEY=sk-...`：`sk-` 后无字符，是文档占位符示例；`--api_key` 默认值为空字符串；`llm_backends.py` 从环境变量读取——均为标准做法，无硬编码密钥。

**结论**：仓库不存在明文密钥或敏感凭据。

---

## 5. 本机路径扫描结果

**扫描范围**：本机用户目录、卷宗根目录、`/private/tmp/`、`/home/[user]/`、`/mnt/`、`/root/`、`/tmp/` 全类型文件。

| 路径类型 | 结果 | 证据与判定 |
|---|---|---|
| 本机用户目录下的绝对路径 | **4 处，均在 Phase 3.7 报告** | `docs/PHASE3_7_正式修复与发布前整理报告.md` 第 4、5、6、64 行含本机 home 下真实绝对路径（现以 `<PROJECT_ROOT>` / `<ORIGINAL_WORKSPACE>` / `<BACKUP_ROOT>` 表示）。这是本阶段之前的 Phase 3.7 报告（我上一阶段生成）写入的真实本机路径。判定：**SHOULD FIX**——虽为内部工作路径说明而非复现必需，但暴露本机用户名，发布前应脱敏为 `<PROJECT_ROOT>` 或 `${HOME}`。本阶段只读，未修改 |
| 卷宗根目录、`/private/tmp/`、`/home/[user]/`、`/mnt/`、`/root/` | 0 处 | 全仓 0 命中 |
| `/tmp/` | 4 处 | `demo/Restaurant-Insight/backend/test_csv_parser.py` 的测试路径 `/tmp/uploads`（单元测试用临时目录，非个人信息）与数据集说明——可接受 |
| `${AUTODL_TMP}` 等占位符 | 大量（3215 处） | 服务器路径已脱敏为占位符，规范。见第 9 节专项 |
| `results/` 历史报告中的相对路径 | 少量 | 如 `../DS2-ABSA-main/data/res/sample2_all.json`（历史实验相对路径，非本机绝对路径） |

**结论**：除 Phase 3.7 报告的 4 处本机用户名路径外，本机路径已充分脱敏。无会导致公开用户无法复现的硬编码绝对路径（核心脚本用占位符）。

---

## 6. 数据与用户文件检查结果

| 检查项 | 结果 | 证据 |
|---|---|---|
| 用户上传评论/CSV | **0 个** | `demo/` 下无 `app/data/uploads/` 实际目录；Phase 2 已排除 `app/data/`（批次/上传/qa 记录） |
| 未脱敏原始数据集 | 0 个 | `data/` 仅含 README.md；`.gitignore` 排除 `data/*.json` |
| Demo 示例配置 | 合规 | `demo/Restaurant-Insight/config/settings.example.json` 用 `<PROJECT_ROOT>` 占位符，checkpoint 路径指向不发布的 E3-A 权重，无真实凭据 |
| Demo 截图 | 11 张 PNG | 应用界面截图，非用户私人数据；内容为 Demo 展示（基于合成/示例数据），无证据表明含真实用户上传内容 |
| 模型权重/checkpoint | 0 个 | 全仓无 `*.bin/*.pt/*.ckpt` |

**检查方式**：`find` 枚举 `demo/` 全部文件 + `cat` 示例配置 + `file` 查看 PNG 元数据（未凭文件名判断）。提示：截图为视觉内容，本审计未逐张OCR核对文字，但从其归属（Demo screenshots 目录、文件命名、README 描述）判定为应用展示用途；如追求极致合规，可人工目视确认截图中无真实个人信息。

---

## 7. 许可证与第三方来源复核

| 检查项 | 结果 | 证据 |
|---|---|---|
| 根 LICENSE | ✅ 正确 | MIT License, Copyright (c) 2025 Hongling Xu et al.，与官方一致，未改版权归属 |
| brainstorm_output 5 文件 | ✅ 官方 MIT 来源一致 | 5 文件 SHA 与本地原始官方仓库逐字节一致（aspects=2f30ca3d…、categories=f289581c…、objects=a9538d8e…、opinions=825c0997…、sentiments=b8adf7c0…）；Phase 3.5 已核实其为官方 MIT 仓库随代码 release 的候选池，复用根 MIT 声明即可 |
| MELM 源码 | ✅ 完整隔离 | 公开仓库无 `src/MELM_official/`，仓库外隔离区 8 文件完整 |
| MELM 适配脚本 | ✅ 自编，可保留 | `src/scripts/make_melm{fix_v2,fix_v3b,2pct,paperfix}.py`、`check_melmfix_data.py` 用 `transformers.BertForMaskedLM` 自编，不 import 任何已隔离上游模块（已逐一核对 import），非上游残留 |
| 第三方图片/图标/字体 | ✅ 无 | 除 11 张 Demo 截图外，无 `.png/.jpg/.svg/.ico/.woff/.ttf` 等资源 |
| figures/ | ✅ 仅说明文件 | 含 1 个 `README.md` 说明架构图版权待确认，无图片文件；与 Phase 3.7 描述一致 |
| 第三方内容误标为原创 | ✅ 无 | README 明确区分原作者 MIT 代码、第三方模型/数据、自编适配脚本；MELM 明确标注非本仓库分发 |

**注意**：根 MIT LICENSE 不应被解读为所有第三方内容均获 MIT 授权。README 已明确第三方模型（bert/t5/tk-instruct/XLM-R）按各自许可、数据集按 SemEval 条款、MELM 不分发源码——表述正确。

---

## 8. README 和复现说明一致性检查

| 检查点 | 结果 | 证据 |
|---|---|---|
| 项目定位 | ✅ | README §1/§16 明确 DS²-ABSA 是研究项目、Restaurant Insight 是独立 Demo"非研究主体" |
| 7 类标签体系 | ✅ | README 新增 §7、exp1/exp2 README 均明确 7 类 BIO；test_label_consistency.py 9/9 通过 |
| 9 维模型头 | ✅ | 各文档一致表述为"预留结构，不等于 9 类标签" |
| Conflict 不参与正式 BIO | ✅ | README §7、exp1/exp2/exp3 README 一致 |
| 实验三 3-class macro-F1 | ✅ | exp3 README、README §7、report_table5.md 口径一致（预测可含 conflict，正式指标 3 类） |
| 实验一 seeds | ✅ | 6 格 123/456/789、12 格单 123，README 与各实验 README 一致 |
| 实验二 seeds | ✅ | 123/42/2025，明确区别于实验一 |
| local_f1/local_delta | ✅ | 准确标注 paper_only/historical_figure，明确无独立可复核数据 |
| MELM 不分发源码 | ✅ | README/references/data README 均明确源码已隔离、结果保留、需自行获取上游 |
| 上游链接与 DOI | ✅ | `https://github.com/RandyZhouRan/MELM`、DOI `10.18653/v1/2022.acl-long.160` 正确 |
| tqdm 外部依赖说明 | ✅ | requirements 注释 + references 说明一致：已从核心依赖移除，仅 MELM 管线需要 |
| Python 版本 | ⚠️ 可接受 | reproducibility 写 "Python 3.8+"（通用下限）；results 内历史报告写 "3.10"（当时环境）——属历史记录，不矛盾。requirements 版本约束与文件一致 |
| 安装命令 | ✅ | `pip install -r requirements.txt` 与文件一致 |
| 数据/权重获取 | ✅ | data/README 明确外部获取，不入库 |
| 区分可核对结果与需重跑实验 | ✅ | README §15、各实验 README 区分本地结果/论文值/paper_only |
| 避免过度承诺 | ✅ | README 标注"待环境配置后验证"，reproducibility 说明"本仓库未运行任何训练" |

**发现的不一致点（OPTIONAL/SHOULD FIX）**：
1. `docs/reproducibility/README.md` 第 15 行"种子口径：$\S$详见"含残留 LaTeX 转义符 `\S`（排版瑕疵，OPTIONAL）。
2. `docs/references/路径脱敏说明.md` 第 3/20/24 行引用 `_audit/` 目录（含 `_audit/desensitized_files.txt`），但该目录已在 Phase 3 移出公开仓库——公开读者找不到该清单（SHOULD FIX：应说明"_audit 已移出、仅本地留存"）。该文件第 3 行"脱敏后全仓库残留检查为 0"是 Phase 2/3 当时的陈述，Phase 3.7 报告后来引入 4 处本机路径，陈述已过时（历史陈述，非主动错误）。
3. `results/performance/tables/summary_{2pct,5pct}/tagbert_gap_diagnosis.md` 第 8/33 行写 "LABEL_LIST 共 9 类"——与正式 7 类结论矛盾。这是 2026-11-23 历史诊断文档中的旧认知（Phase 3.6 已明确记录"把模型头维度误当标签数"），且属于 `results/`（正式结果，禁止修改）。README §7 已明确澄清正式口径。风险等级 OPTIONAL（历史记录保留），建议发布时以 README 为准，不改结果文件。

---

## 9. MELM 历史路径专项检查

**检查文件**：`results/performance/reports/2pct_INSTRUCTABSA_MELM_官方管线_最终.md`（174 行，SHA `e0a70cf7…`）

| 检查问题 | 结论 | 证据 |
|---|---|---|
| 该路径是否只是历史环境变量 | ✅ 是 | 第 122 行 `cd ${AUTODL_TMP}/MELM_official # 官方 MELM 代码`、第 166 行同路径，均为实验时服务器路径（生成时间 2026-11-24），`${AUTODL_TMP}` 是脱敏占位符 |
| 是否含真实个人路径/用户名/凭据 | ✅ 否 | 无本机绝对路径、无本机用户名字符串、无邮箱/手机号/密钥；服务器主机名 `ds2server` 是环境标识非个人凭据 |
| 是否会让读者误以为仓库仍含 MELM 源码 | ⚠️ 可能 | 第 122/166 行提到 `${AUTODL_TMP}/MELM_official`，孤立阅读可能误解；但 README/references/data README 已明确"源码已隔离、需自行获取上游" |
| 是否与当前 MELM 复现说明矛盾 | ⚠️ 表面张力 | 历史记录写"官方代码在该路径"，当前说明写"本仓库不分发源码"——二者指不同时间点/不同位置，实质不矛盾，但需读者理解语境 |
| 能否用非结果文档解释而不改正式结果 | ✅ 能 | 该文件属 `results/`（禁止修改）。建议：在 README §17 或 references 的 MELM 复现节补一句说明"历史结果报告中的 `${AUTODL_TMP}/MELM_official` 为当时服务器路径，源码未随本仓库分发"，即可消除误解，无需改正式结果 |

**风险等级**：SHOULD FIX（历史路径引起复现误解，但已有其他文档解释，且禁止改正式结果）——建议以非结果文档补充说明。

---

## 10. Git 状态检查

| 检查项 | 结果 |
|---|---|
| 是否 Git 仓库 | **否**（`git rev-parse` 返回 "not a git repository"，无 `.git` 目录） |
| 当前分支 / HEAD commit | 不适用（未初始化） |
| 未提交修改 / 未跟踪文件 | 不适用 |
| remote 名称与 URL | 不适用 |
| 分支与远端关系 | 不适用 |
| Git LFS 配置 | 无（无 `.gitattributes`/`.lfsconfig`） |
| `.gitignore` 覆盖 | ✅ 完备：权重（*.bin/*.pt/*.pth/*.ckpt/*.safetensors/checkpoints）、原始数据（data/*.json 除 README）、依赖产物（node_modules/dist/__pycache__/.venv）、缓存临时文件、内部审计（_audit/.workbuddy）、用户数据（data/uploads、data/results、qa_phase*）、凭据（.env*、*.db）均已覆盖 |

按任务要求：目录尚无 `.git`，如实记录，**未初始化、未联网、未做任何 Git 写操作**。公开发布需由人工在确认后执行 `git init` 等发布操作。

---

## 11. 风险分级清单

### A. BLOCKER（必须修复才能发布）
**无。** 未发现明文密钥、私人数据泄露、未授权第三方源码、严重错误许可证声明、正式结果变化、README 核心事实重大误导。

### B. SHOULD FIX（强烈建议发布前修复）

| # | 问题 | 文件路径 | 证据 | 建议处理 |
|---|---|---|---|---|
| S1 | 本机用户名路径泄露（4 处） | `docs/PHASE3_7_正式修复与发布前整理报告.md` 第 4/5/6/64 行 | 本机 home 下绝对路径（现以 `<PROJECT_ROOT>` / `<ORIGINAL_WORKSPACE>` / `<BACKUP_ROOT>` 表示） | 脱敏为 `<PROJECT_ROOT>` 或 `${HOME}`/`<本机home>`；本阶段只读未改，需在发布前由人工或下一阶段处理 |
| S2 | 路径脱敏说明引用已移出的 `_audit/` | `docs/references/路径脱敏说明.md` 第 3/20/24 行 | `_audit/desensitized_files.txt` 等引用，`_audit/` 已移出公开仓库 | 补充说明"_audit 已移出、仅本地留存"；不修改正式结果 |
| S3 | MELM 历史路径可能引起复现误解 | `results/performance/reports/2pct_INSTRUCTABSA_MELM_官方管线_最终.md` 第 122/166 行（正式结果，不改） | `${AUTODL_TMP}/MELM_official` | 在 README/references 的 MELM 说明中补一句"历史报告路径为当时服务器路径，源码未随仓库分发"；不改正式结果 |

### C. OPTIONAL（可后续优化）

| # | 问题 | 文件路径 | 证据 | 建议 |
|---|---|---|---|---|
| O1 | LaTeX 转义符排版残留 | `docs/reproducibility/README.md` 第 15 行 | "种子口径：$\S$详见" | 改为"详见"，纯排版 |
| O2 | 历史诊断文档的"9 类"旧表述 | `results/performance/tables/summary_{2pct,5pct}/tagbert_gap_diagnosis.md` 第 8/33 行 | "LABEL_LIST 共 9 类" | 属正式结果禁止修改；以 README §7 的 7 类口径为准，保持历史记录原样 |

### D. ACCEPTED LIMITATION（可公开但应说明）

| # | 限制 | 说明 |
|---|---|---|
| L1 | 未在当前环境运行完整训练/推理 | 需数据集与权重，按约束未下载；README 已标注"待环境配置后验证" |
| L2 | 未下载数据集或模型权重 | 仓库按规范不含这些数据，获取方式见 data/README |
| L3 | 部分模块的完整 import 未逐一验证 | `torchcrf`/`fuzzywuzzy` 等轻量包在归档环境缺离线 wheel；静态语法与 AST 检查通过，test_label_consistency（9/9）、test_absa_eval（12/12）通过 |
| L4 | MELM 上游无明确许可证 | 源码已整体隔离，不分发；结果保留不代表源码授权；需用户自行获取并核实 |
| L5 | 部分历史实验仅保留汇总结果 | local_f1/local_delta 标 paper_only/historical_figure，无独立可复核数据 |
| L6 | 原始工作区缺逐阶段全量 SHA256 写入前基线 | 本阶段与各阶段仅对原始工作区执行只读命令，无法提供逐字节未改证明；可用关键文件 SHA（如 data_utils=754d28d71f09）佐证 |
| L7 | 截图未逐张 OCR 核对文字 | 判定为 Demo 展示用途，如追求极致合规可人工目视确认无个人信息 |

**说明**：ACCEPTED LIMITATION 不伪装为 PASS，也未全部升级为 BLOCKER。

---

## 12. 最终发布建议与结论

### 最终结论（逐一回答 12 个问题）

1. **仓库是否存在明文密钥或敏感凭据？** 否。三层密钥扫描 0 命中，无 .env/凭据文件。
2. **是否存在不应公开的个人信息或用户数据？** 无用户数据、无邮箱/手机/身份证；**但 Phase 3.7 报告含 4 处本机用户名路径（S1，SHOULD FIX）**。
3. **是否存在未明确授权的第三方源码？** 否。MELM 源码已整体隔离；brainstorm_output 为官方 MIT；适配脚本自编。
4. **根 LICENSE 是否存在错误授权范围表述？** 否。仍为原作者 MIT，README 明确第三方内容不自动适用。
5. **MELM 隔离是否完整？** 是。公开仓库无该目录，隔离区 8 文件完整，适配脚本不依赖上游模块。
6. **是否有本机路径或历史路径影响公开？** 有 4 处本机路径（S1）与 MELM 历史路径潜在误解（S3），均为 SHOULD FIX，非 BLOCKER。
7. **README 是否准确反映当前仓库结构与正式实验事实？** 是。7 类标签、9 维头、seeds、MELM 隔离、Demo 定位均准确；仅历史结果文档内有旧表述，已由 README 澄清。
8. **当前是否可以进入 GitHub 发布操作？** **技术上可以**（无 BLOCKER），但建议先处理 S1（本机路径脱敏）再发布。
9. **如果不能，剩余必须处理的项目是什么？** 无"必须"处理项（无 BLOCKER）；建议处理 S1/S2/S3 三项 SHOULD FIX，其中 S1 优先。
10. **哪些问题可以作为公开复现限制保留？** L1–L7（未实机训练、未下载数据权重、部分 import 未逐一验证、MELM 无许可、历史汇总结果、原始工作区基线限制、截图未 OCR）均可作为 ACCEPTED LIMITATION 公开说明。

### 发布建议

- **发布门槛**：当前仓库已达到"无发布硬阻塞"状态。发布前**强烈建议**先完成 S1（Phase 3.7 报告本机路径脱敏——这是唯一涉及本机用户名的内容，且是我方生成文档，处理成本最低、收益最高）；S2、S3 建议一并处理（均为非结果文档补充，不触碰正式结果）。
- **发布流程**：本阶段未创建 `.git`、未联网、未 add/commit/push。请人工在确认 S1–S3 处理方式后，自行执行 Git 初始化与推送；本审计工具不代为执行。
- **保持边界**：正式结果（429 文件 SHA `794d88de…`）、正式源码、根 LICENSE、历史审计报告、原始工作区均不得因发布准备而改变。

---

*本报告为 Phase 3.8 只读审计产出。完成即停止，未执行任何 Git 操作，未进入 GitHub 发布操作，所有发现仅记录证据与建议、未直接修复。等待人工验收。*
