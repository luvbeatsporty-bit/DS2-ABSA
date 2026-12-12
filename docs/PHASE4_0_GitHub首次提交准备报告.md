# DS²-ABSA — Phase 4.0 GitHub 首次提交准备报告

- 执行日期：2026-12-11
- 性质：承接 Phase 3.10 的发布前准备；**仅执行只读检查 + 一次 `git init`**。
- 操作目录：公开仓库整理副本 `<PROJECT_ROOT>/`。
- 原始工作区、Phase 3.7 隔离备份区及其他目录：全程只读。
- Git 写操作范围：仅执行一次 `git init`；**未执行** `git add`、`git commit`、`git push`、`git remote add`，未配置 user.name/user.email，未创建 GitHub 远端仓库。

---

## 1. 阶段目标

1. 对最终仓库做发布前文件清单检查。
2. 检查 `.gitignore`、LICENSE、README 与目录结构。
3. 初始化本地 Git 仓库。
4. 建立首次提交候选文件清单。
5. 检查是否存在不应纳入首次提交的文件。
6. 输出首次提交准备报告与风险分级。

---

## 2. 初始化前只读检查结果

### 2.1 仓库结构与文件数量

| 项目 | 结果 |
|---|---|
| Git 初始化前 `.git` | 不存在 |
| 文件总数（含隐藏） | 575 |
| 目录数 | 67 |
| 文件清单 SHA256 | `efd235a648db2f4f72e55a43decfd8b97997c1c046da5bfa5316c3d2b390c3a8` |
| 顶层结构 | `.gitignore / LICENSE / README.md / configs / data / demo / docs / experiments / figures / requirements.txt / results / src` |
| 意外新增目录 | 无 |
| 缓存/临时文件 | 0（无 `.tmp/.bak/.swp/.DS_Store/*.pyc/__pycache__`） |

顶层结构与任务要求完全一致，无额外目录或隐藏文件（`.git` 在初始化后才出现）。

### 2.2 正式结果完整性

| 检查项 | 结果 |
|---|---|
| `results/` 文件数量 | 429 |
| `results/` 聚合 SHA256 | `794d88de4bfb8b57bff8358eb5fecda6c9ce95bc822b4f02b57b425bf00976db` |

与 Phase 3.8/3.9/3.10 记录的基线完全一致。该条件通过后才允许执行 `git init`。

### 2.3 隐私与凭据扫描

| 检查项 | 结果 |
|---|---|
| 本机用户名字符串 | 0 |
| 本机 home / 用户目录绝对路径 | 0 |
| 卷宗绝对路径 | 0 |
| 邮箱 | 0 |
| 手机号/身份证号/学号 | 未发现真实个人信息；数字正则命中均为 SHA 前缀、浮点指标或 seed 片段 |
| 高置信密钥前缀 | 0（`sk-*[20+]`、`ghp_*`、`AKIA*`、`AIza*`、`xox*` 均无有效命中） |
| 赋值型凭据字段 | 0；唯一文本命中是 Phase 3.8 报告中的“无 `://user:pass@` 形式”审计结论 |
| `.env` / 凭据文件 | 0 |
| 用户上传目录 | 0（`uploads/`、`user_data/`、`app/data/` 均不存在） |
| 本机个人配置 | 0（`*.local.*`、`config.local.*`、`.DS_Store` 无命中） |

结论：未发现真实隐私或凭据，不触发停止条件。

### 2.4 模型、数据与缓存文件

| 检查项 | 结果 |
|---|---|
| 权重文件（`.bin/.pt/.pth/.ckpt/.safetensors`） | 0 |
| Python 缓存（`.pyc/__pycache__`） | 0 |
| `node_modules` / `.venv` / `venv` / `dist` | 0 |
| 原始数据文件 | `data/` 下仅 `README.md`；`configs/` 下仅 `ablation_config.json`（配置文件，非数据集） |
| GPT 合成数据集 | 未发现；`results/` 中为正式结果 CSV/JSONL/日志，不是原始合成数据池 |
| checkpoint / 训练缓存 | 0 |
| 临时文件 | 0 |

未仅凭扩展名删除任何文件；本阶段也没有删除任何文件。

### 2.5 许可证与第三方来源

| 检查项 | 结果 |
|---|---|
| 根 LICENSE | MIT License，`Copyright (c) 2025 Hongling Xu et al.`，未改版权归属 |
| MELM 源码 | `src/MELM_official/` 不存在；未重新进入公开仓库 |
| brainstorm_output | 5 个 `.py` 文件仍在 `src/brainstorm_output/`，SHA256 与 Phase 3.8 基线一致（`2f30ca3d…` 等） |
| 第三方模型/数据/引用说明 | README 与 docs/references 未改动，仍明确按各自许可 |
| 错误 MIT 扩大化 | 无；README 明确第三方内容不自动适用本仓库 MIT |

### 2.6 README 口径检查

已确认 README 首页/正文清楚表达：

- DS²-ABSA 是研究项目，`demo/Restaurant-Insight/` 是应用展示 Demo、**非研究主体**（§1、§16）。
- 三组正式实验：主性能对比（§8）、消融分析（§9）、标签质量分析（§10）。
- 正式 BIO 标签体系为 7 类，ID 0–6（§7）。
- 模型输出头 9 维是预留结构，**不等于使用 9 类标签**（§7）。
- 实验一 seeds 为 123/456/789 与单 seed 123；实验二为 123/42/2025，口径不同且已区分（§8、§9）。
- MELM 源码不随仓库分发，结果保留不代表源码授权（§17）。
- 数据集、模型权重与 API Key 需自行准备，仓库不打包（§13、§17）。
- 安装与运行命令标记为“待环境配置后验证”，未在新环境实际执行安装/训练（§13）；`docs/reproducibility/README.md` 亦声明本仓库未运行任何训练。

未为美化 README 改写任何研究事实；README 文件哈希与 Phase 3.10 一致。

### 2.7 `.gitignore` 检查

`.gitignore` 未修改。规则覆盖：模型权重、原始数据、依赖构建产物、Python/系统缓存、内部审计目录、用户上传数据、`.env` 凭据，以及注释保留正式结果明细。

`git check-ignore` 实测：

| 路径类型 | 预期 | 实测 |
|---|---|---|
| `data/raw.json`、`data/uploads/x.json` | 忽略 | IGNORED |
| `.env`、`.env.local` | 忽略 | IGNORED |
| `model.pt`、`ckpt/p.ckpt` | 忽略 | IGNORED |
| `__pycache__/x.pyc`、`node_modules/x.js`、`.venv/x` | 忽略 | IGNORED |
| `_audit/x.txt`、`backups/a.backup`、`.workbuddy/memory/x.md` | 忽略 | IGNORED |
| `results/performance/tables/表2_总表.md` | 保留 | INCLUDED |
| `README.md / LICENSE / requirements.txt / .gitignore / src/... / docs/PHASE3_10... / demo/...` | 保留 | INCLUDED |

结论：`.gitignore` 正确，未发现问题，无需修改。

---

## 3. Git 初始化结果

执行命令：`git init`（仅在 `<PROJECT_ROOT>/` 根目录执行一次）。

| 项目 | 结果 |
|---|---|
| 初始化输出 | `Initialized empty Git repository in <PROJECT_ROOT>/.git/` |
| `.git` 位置 | 仓库根目录，`git rev-parse --git-dir` 返回 `.git` |
| 默认分支 | `main` |
| 提交数 | 0 |
| 已跟踪文件数（`git ls-files`） | 0 |
| user.name / user.email | 均未配置（空） |
| remote | 无 |
| 初始化后文件清单（排除 `.git`） | `efd235a648db2f4f72e55a43decfd8b97997c1c046da5bfa5316c3d2b390c3a8`，与初始化前一致 |
| 初始化后 `results/` SHA256 | `794d88de4bfb8b57bff8358eb5fecda6c9ce95bc822b4f02b57b425bf00976db`，未变 |

除生成 `.git/` 外，没有发生其他文件修改、删除、移动或重命名。

---

## 4. 首次提交候选清单（写入本报告前统计）

统计口径：`git ls-files --others --exclude-standard`（未执行 `git add`）。

| 指标 | 数值 |
|---|---:|
| 候选文件数 | 575 |
| 候选文件精确总大小 | 35,749,140 bytes（约 34.1 MiB；`du` 按磁盘块计 36M） |
| 已跟踪文件数 | 0 |
| 被忽略文件数 | 0 |
| `!!` 忽略条目 | 0 |

### 4.1 顶层分布

| 路径 | 文件数 |
|---|---:|
| `results/` | 429 |
| `src/` | 53 |
| `experiments/` | 43 |
| `demo/` | 30 |
| `docs/` | 13 |
| `configs/` | 1 |
| `data/` | 1 |
| `figures/` | 1 |
| `README.md` | 1 |
| `LICENSE` | 1 |
| `requirements.txt` | 1 |
| `.gitignore` | 1 |
| **合计** | **575** |

`results/` 未被整体排除，429 个正式结果文件全部在候选清单内。

### 4.2 排除项核验

候选清单中未发现：原始数据集、GPT 合成数据池、模型权重、checkpoint、缓存、`.env`、凭据、用户上传数据、内部临时审计文件、仓库外备份、本机个人配置、无授权第三方源码（MELM）。

### 4.3 大文件检查

| 文件 | 大小 |
|---|---:|
| `results/label_quality/tables/res_key_iter1.csv` | 5.52 MiB |
| `results/label_quality/tables/res_key_iter0.csv` | 5.40 MiB |
| `results/label_quality/tables/lap_key_iter0.csv` | 4.18 MiB |
| `results/label_quality/tables/lap_key_iter1.csv` | 4.16 MiB |
| `results/label_quality/tables/res_ins_iter1.csv` | 1.22 MiB |
| `results/label_quality/tables/res_ins_iter0.csv` | 1.21 MiB |
| `results/label_quality/tables/lap_ins_iter1.csv` | 1.19 MiB |
| `results/label_quality/tables/lap_ins_iter0.csv` | 1.19 MiB |
| `demo/Restaurant-Insight/screenshots/review-explorer.png` | 0.93 MiB |
| `demo/Restaurant-Insight/screenshots/review-explorer-aspect-filter.png` | 0.92 MiB |

最大文件 5.52 MiB，远低于 GitHub 普通 Git 单文件 100 MiB 警告线；**不需要 Git LFS**。未安装 LFS，未修改大文件。

---

## 5. 风险分级

### A. BLOCKER（必须修复，不能提交）
**无。** 隐私、凭据、正式结果完整性、许可证边界与 `.gitignore` 均未发现阻塞问题。

### B. SHOULD FIX（建议提交前修复）
**无。** 本阶段未发现必须人工先修复的发布前问题。

### C. OPTIONAL（可后续优化）

| # | 事项 | 说明 |
|---|---|---|
| O1 | README §13 表述为“未在新环境实际执行安装/训练”，未逐字写出“推理” | 结合 `docs/reproducibility/README.md` 的“本仓库未运行任何训练”与“待环境配置后验证”，已能表达训练/推理未在发布环境完整实机验证；如需极致明确可由人工后续润色。本阶段禁止改 README，未修改 |
| O2 | 默认分支为 `main` | Git 初始化默认值，未创建额外结构；若团队规范要求其他分支名，提交前由人工决定 |
| O3 | 候选清单含 429 个正式结果文件、总体 36M | 属研究项目必要证据，体积可接受；不建议排除 `results/` |

### D. ACCEPTED LIMITATION（允许公开但需说明）

沿用 Phase 3.8/3.9/3.10 已记录的限制：未在发布环境实机跑通完整训练/推理；数据集与权重未下载；部分模块完整 import 未逐一验证；MELM 上游无明确许可且源码不分发；`results/` 中历史“9 类”旧表述与 MELM 历史路径保留；`local_f1/local_delta` 为 `paper_only/historical_figure`；原始工作区缺早期逐阶段基线；Demo 截图未逐张 OCR；`figures/` 图片来源、Oral/arXiv 元数据、brainstorm_output 极致合规确认仍需人工判断。

Phase 3.8 报告中“S1/S2/S3 为 SHOULD FIX、本阶段只读未修改”等文字是历史审计记录，实际修复状态以 Phase 3.9/3.10 为准。

---

## 6. 是否建议进入首次 `git add` 与提交阶段

**建议：可以进入首次 `git add` 与提交准备阶段，由人工执行。**

理由：

1. 初始化前所有停止条件均未触发；`results/` 429 文件与聚合 SHA256 完全一致。
2. 全仓无真实隐私、凭据、用户上传数据或未授权第三方源码。
3. `.gitignore` 已覆盖主要风险类型，且正式结果文件未被误忽略。
4. 最大文件 5.52 MiB，无需 LFS；候选清单完整且可控。
5. 本地 Git 已初始化，分支 `main`，0 提交、0 跟踪文件、无远端、无用户身份配置。
6. 本阶段未执行 `git add/commit/push`，发布动作仍完全由人工掌握。

### 写入本报告后的最终候选复核

写入本报告后复核：候选文件数 **576**，精确总大小 **35,760,332 bytes**（约 34.1 MiB）。新增的唯一文件为本报告（11,192 bytes），`docs/` 文件数由 13 增至 14；`results/` 聚合 SHA256 仍为 `794d88de4bfb8b57bff8358eb5fecda6c9ce95bc822b4f02b57b425bf00976db`。已跟踪文件数仍为 0，被忽略文件数仍为 0。

---

**本阶段到此停止。** 未创建 GitHub 仓库，未设置 remote，未配置 Git 身份，未 add/commit/push，等待人工验收。
