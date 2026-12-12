# Restaurant Insight — 餐厅评论智能分析平台

Restaurant Insight 是一个**本地运行**的餐厅评论智能分析平台。它使用本机冻结的 TAG-BERT E3-A 模型分析英文餐厅顾客评论，输出「方面词（aspect）+ 情感（sentiment）」结构化结果，并通过八个模块把顾客反馈转化为可执行的改进动作。

Restaurant Insight is an AI-powered restaurant review intelligence platform that helps restaurant managers analyze customer reviews, identify recurring issues, understand dining experiences, and manage improvement actions.

本系统专门用于餐厅评论分析，面向餐厅管理者与餐厅经营场景；系统不自动识别行业，也不建立其他行业的专属分类体系。模型基于餐厅评论数据训练，目前未提供酒店、民宿等其他行业的模型验证。

这是一个**已经完成并验收**的本地产品工程（`app/`），与研究实验工程（`DS2-ABSA-main（原数据集）/`）相互隔离：产品只做推理，不做训练，只读引用历史模型资产，绝不写回研究目录。

当前已实现的八个模块：

1. **Overview** — 评论与方面总体概览
2. **Aspect Analysis** — 方面词聚合与情感排名
3. **Review Explorer** — 原始评论浏览、筛选与搜索
4. **Issue Alerts** — 负面反馈问题提醒
5. **Action Tracking** — 改进任务创建与处理跟踪
6. **Reports** — 报告生成与 PDF 导出
7. **Customer Insights** — 评论级情感模式与方面共现
8. **Data Management** — CSV 上传、分析与批次管理

---

## 1. Project Overview

- **产品工程目录**：`app/`
- **工作区根**：`app/` 的上一级目录
- **定位**：面向餐厅管理者与餐厅经营场景的离线餐厅评论智能分析工具（主要用于英文餐厅顾客评论）
- **状态**：八个模块全部开发完成，端到端流程与自动化测试已通过；系统处于功能冻结状态

能力边界（务必如实理解）：

- 方面词是模型从评论原文中抽取的**自由文本 target**，不是标准 Food / Service / Ambience / Price 分类体系。系统提供的是**近似分类（approximate）**映射，界面已明确标注。
- 模型**不输出置信度（confidence）**，系统不会显示任何概率值。
- **Conflict（冲突）情感识别能力有限**，不应作为可靠的预警信号。
- 系统主要适用于**英文评论**。

---

## 2. System Architecture

| 层次 | 技术 | 说明 |
|---|---|---|
| Frontend | React + TypeScript + Vite | 八个页面模块，开发端口 5173 |
| Backend | FastAPI + Uvicorn | 服务端口 8000，提供 `/api` 接口 |
| Model | 冻结的 TAG-BERT E3-A checkpoint | 本地只读加载，不做训练 |
| Inference | 本地推理 | 使用本地缓存的 `bert-base-uncased`，完全离线 |
| Storage | 浏览器 localStorage + 后端本地文件 | 任务/提醒/批次历史在当前浏览器；上传 CSV 与结果 JSON 在本地后端目录 |
| Charts | Recharts | 概览与洞察图表 |

前端通过 `/api` 与后端通信（同源开发由 Vite 代理到 `http://127.0.0.1:8000`）。

**系统不包含云端服务、账号体系或多人协作 API。** 所有数据与推理都留在当前这台机器与当前浏览器内。

---

## 3. Environment Requirements

以下是**本项目实测通过**的环境（Phase 4 验收环境），记录用于复现：

| 组件 | 实测版本 |
|---|---|
| macOS | Apple Silicon（M 系列） |
| Python | 3.10.22 |
| Node.js | v22.23.4 |
| npm | 10.9.9 |
| PyTorch | 2.5.1 |
| Transformers | 4.46.3 |
| FastAPI | 0.115.6 |
| Uvicorn | 0.34.0 |

说明：

- 上表是**实测环境**，不是"唯一可用版本"的硬性声明。后端依赖的具体版本约束以 `backend/requirements.txt` 为准；前端依赖以 `frontend/package.json` 为准。
- 后端依赖清单固定了一组彼此兼容的版本（含 `pydantic==2.9.2`、`anyio==4.4.0`、`python-multipart==0.0.20`、`numpy==1.26.4`、`pandas==2.2.3`、`pytorch-crf==0.7.2`）。安装时应以该文件为准，避免直接升级到最新版导致依赖冲突。原因见 `backend/requirements.txt` 内的版本说明。
- 设备管理：MPS 可用时使用 MPS，否则回退 CPU（由 `config` 的 `device` 项控制）。

---

## 4. Model Requirements

冻结模型 checkpoint 位于**研究工程目录**（不在 `app/` 内）：

```
DS2-ABSA-main（原数据集）/outputs/res14_e3a_oversample_20261206/checkpoints/best_dev_four_class.bin
```

预期 SHA-256：

```
953772f8dc5aa82cda3d72ba128e3ab8f8c5df5d33d890c8bcb3a2a71a91bc83
```

- `app/` **直接只读引用**这个已有 checkpoint，**不需要重新训练，也不需要复制模型文件**。
- 必须保证模型路径配置正确。配置读取逻辑在 `shared/config.py`：默认读取 `config/settings.json`，若不存在则回退到 `config/settings.example.json`，其中 `checkpoint_path` 的 `<PROJECT_ROOT>` 占位符会解析为研究工程根。
- 研究工程根默认按工作区结构推导；若目录结构变化导致无法定位，可设置环境变量 `RI_PROJECT_ROOT` 指向该目录。
- 若 checkpoint 缺失或路径错误，后端启动/健康检查会明确报错（详见 Troubleshooting）。

---

## 5. Installation

### 5.1 后端依赖

后端依赖清单是 **`backend/requirements.txt`**（不要使用空的 `app/requirements.txt`）。在当前已验证的 conda 环境 `ai_env` 中安装：

```bash
conda activate ai_env
python -m pip install -r backend/requirements.txt
```

> 实测中，服务依赖通过国内镜像安装以避免网络问题：
> ```bash
> python -m pip install "fastapi==0.115.6" "pydantic==2.9.2" \
>   "uvicorn==0.34.0" "python-multipart==0.0.20" "anyio==4.4.0" \
>   -i https://pypi.tuna.tsinghua.edu.cn/simple
> ```
> 核心模型库（torch / transformers / pytorch-crf / numpy / pandas）复用环境中已装版本，不做升级。

### 5.2 前端依赖

前端依赖定义在 `frontend/package.json`。进入前端目录安装：

```bash
cd app/frontend
npm install
```

若 `node_modules` 已存在，可跳过此步。

---

## 6. Start Backend

打开**终端 A**，运行（命令在工作区根执行）：

```bash
cd "${WORKSPACE}"

export PYTHONPATH="${WORKSPACE}/.venv_pkgs:${WORKSPACE}:${WORKSPACE}/DS2-ABSA-main（原数据集）"

export HF_HUB_OFFLINE=1

${CONDA_PREFIX}/envs/ai_env/bin/python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

说明：

- 后端运行在 **8000** 端口；启动后**不要关闭终端 A**。
- 健康检查地址：<http://127.0.0.1:8000/api/health>
- `PYTHONPATH` 中各路径的作用（顺序不可随意颠倒）：
  1. `.venv_pkgs`：工作区根下的依赖兼容层（训练环境遗留，`typing_extensions` 等），需优先加载。
  2. 工作区根：使 uvicorn 能以 `app.backend.main:app` 模块路径导入产品后端。
  3. `DS2-ABSA-main（原数据集）`：使历史模型代码 `model.*` / `utils.*` 可被只读引用。
- `HF_HUB_OFFLINE=1`：强制离线，BERT 权重使用本地缓存，不发起联网请求。
- **如果项目目录位置发生变化，上述所有绝对路径都要同步更新**，否则导入或模型加载会失败。也可按需改用 `RI_PROJECT_ROOT` 指定研究工程根，但启动入口 `app.backend.main:app` 保持不变。

---

## 7. Start Frontend

打开**终端 B**，运行：

```bash
cd "${WORKSPACE}/app/frontend"
npm run dev
```

说明：

- 前端运行在 **5173** 端口；启动后**不要关闭终端 B**。
- 访问地址：<http://127.0.0.1:5173/data>（Data Management 页面，从这里开始上传）。
- **前后端必须同时运行**：只启动其中一方，页面会显示后端未连接或请求失败。

---

## 8. User Guide

完整业务流程：

1. 打开 **Data Management**（<http://127.0.0.1:5173/data>）。
2. 阅读页面中的 **CSV 上传指南**（Supported Format / Current System Limits），必要时下载 CSV 模板。
3. 选择一份英文评论 CSV 文件。
4. 查看**上传前预览**，确认 `review_id` 与 `text` 等列被正确识别。
5. 点击 **Upload CSV**，上传并启动真实 TAG-BERT 模型分析。
6. 等待分析完成，确认出现批次 ID 与评论数量，并将该批次设为**当前批次**。
7. 进入 **Overview** 查看总体情况（评论数、方面实例数、情感分布）。
8. 进入 **Aspect Analysis** 查看方面词表现与正负排名。
9. 进入 **Review Explorer** 查看原始评论与方面/情感标注。
10. 进入 **Issue Alerts** 查看需要关注的问题。
11. 从提醒创建 **Action Task**，填写负责人、优先级、处理方案，并记录状态与处理结果（完成时需填写 Resolution）。
12. 进入 **Customer Insights** 查看评论级情感模式与方面共现。
13. 进入 **Reports** 生成报告，并通过 **Export PDF** 导出（调用浏览器打印，选择"另存为 PDF"）。

批次切换：在 Data Management 的批次列表中使用"设为当前"即可改变全局当前批次，其它模块会同步切换；刷新页面后当前批次会恢复。

---

## 9. CSV Requirements

以真实后端实现（`backend/csv_parser.py`）为准：

- 文件扩展名：`.csv`
- 编码：`UTF-8` 或 `UTF-8-SIG`（带 BOM 也可正确识别）
- 文件大小：最大 **10 MB**
- 数据行数：最多 **20,000** 行
- 单条评论长度：最多 **4,000** 字符（超长行会被跳过并计数）
- 单个单元格长度：最多 **8,000** 字符（防止 CSV 炸弹）
- **支持的文本列名称**（按优先级匹配）：`text`、`review`、`comment`、`content`、`review_text`、`body`、`评论`、`文本`
- **支持的 ID 列名称**：`review_id`、`id`、`reviewid`、`评论id`、`编号`
- 缺少 ID 列时，由**后端自动生成** `review_id`
- 至少需要一个受支持的文本列，否则无法解析

系统主要用于**英文餐厅顾客评论**；中文等其它语言的方面抽取效果未经验证。

---

## 10. Data Storage and Privacy

- 上传的 CSV 与分析结果 JSON 存储在**本地后端目录**（`app/data/uploads/`、`app/data/results/`）。
- 批次历史（`ri.batches.v1`）与当前批次（`ri.currentBatch.v1`）保存在**当前浏览器的 localStorage**。
- Action Tracking 任务（`ri.actionTasks.v1`）与 Issue Alerts 状态（`ri.alertStatus.v1`）也保存在**当前浏览器**的 localStorage。
- **当前没有云端存储，也没有多人同步**。换浏览器或清理浏览器数据会导致本地历史与状态丢失。
- **本地"移除记录"只删除浏览器里的历史条目，不会删除后端服务器上的文件**。
- 建议上传前删除评论中不必要的个人信息（姓名、电话、邮箱等）。
- 系统**不提供**自动脱敏、加密存储或云端安全存储；请勿假设存在这类能力。

---

## 11. Known Limitations

请保留并正确理解以下限制，系统当前版本**没有**实现下列功能：

- 模型基于餐厅评论数据训练，主要适用于**英文评论**，其它语言效果未验证。
- `max_length=128`，**长评论可能被截断**。
- 模型**不输出 confidence（置信度）**，系统不显示概率值。
- **Conflict（冲突）情感识别能力有限**，不应作为可靠预警信号。
- 方面词是自由文本抽取，四大类映射为**近似分类（approximate）**，并非标准分类体系。
- **不支持顾客身份画像、忠诚度或流失预测**。
- **没有云端多人协作**。
- 后端**没有批次列表 API**；批次列表来自当前浏览器 localStorage。
- 后端**没有批次删除 API**。
- 后端**没有原始 CSV 下载 API**。
- **本地历史移除不会删除服务器文件**。
- 部分**畸形 CSV 可能返回 HTTP 500**（而非友好的 400 提示）。
- `/api/analyze-csv` 为**同步接口**，不提供真实百分比进度；前端显示的是等待状态，不是真实进度条。

---

## 12. Troubleshooting

| 现象 | 排查方向 |
|---|---|
| **后端无法启动** | 确认在终端 A 使用上面给出的完整命令；检查 `PYTHONPATH` 三段路径是否都存在且与当前目录一致；确认 `conda activate ai_env` 后依赖齐全；查看终端报错堆栈（常见为模块导入失败或 checkpoint 不存在）。 |
| **前端无法连接后端 / 页面显示服务未连接** | 确认终端 A（后端 8000）与终端 B（前端 5173）**同时运行**；确认使用 `http://127.0.0.1:5173/data` 访问；查看浏览器控制台与后端终端日志。 |
| **`/api/health` 不可用** | 在浏览器或 `curl` 打开 <http://127.0.0.1:8000/api/health>；若无响应，说明后端未监听 8000 或已被关闭；若返回模型加载错误，见下一条。 |
| **模型文件缺失** | 检查冻结 checkpoint 是否存在且 SHA-256 与第 4 节一致；确认 `config/settings.json`（或 `settings.example.json`）中 `checkpoint_path` 的 `<PROJECT_ROOT>` 能解析到研究工程根；必要时设置 `RI_PROJECT_ROOT`。 |
| **HF_HUB_OFFLINE 配置问题** | 推理必须设置 `export HF_HUB_OFFLINE=1`，否则可能尝试联网拉取 `bert-base-uncased` 而失败；同时确认本地已有 BERT 缓存。 |
| **CSV 上传失败** | 检查扩展名、编码（UTF-8 / UTF-8-SIG）、大小（≤10 MB）、行数（≤20,000）；确认存在受支持的文本列；参考页面上传指南与第 9 节。 |
| **分析失败** | 查看批次状态是否变为 `failed` 及错误信息；确认后端与模型正常（见 `/api/health`）；使用符合规范的英文 CSV 重试；注意部分畸形 CSV 会返回 500。 |
| **浏览器历史记录丢失** | 批次历史、任务与提醒状态只在当前浏览器 localStorage；清理浏览器数据或换浏览器会导致丢失。后端的文件仍在，但前端历史需重新上传生成。 |
| **localStorage 写入失败** | 浏览器隐私模式或存储配额耗尽可能导致写入失败；检查控制台提示，退出隐私模式或清理空间后重试。 |
| **PDF 打印异常** | Export PDF 调用浏览器打印对话框，请选择"另存为 PDF"；若标题或样式异常，刷新页面后重试；确认使用的是支持打印的现代浏览器。 |

---

## 相关文档

- `docs/frozen_assets.md` — 冻结资产清单与 SHA-256
- `docs/phase3_api_contract.md` — API 契约
- `docs/phase4_final_acceptance_report.md` — Phase 4 最终验收报告
- `docs/config_guide.md` — 配置说明
