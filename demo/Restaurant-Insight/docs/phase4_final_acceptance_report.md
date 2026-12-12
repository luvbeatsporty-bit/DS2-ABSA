# Restaurant Insight — Phase 4 最终整体验收与交付审计报告

## 1. 最终项目结构

审计对象：`${WORKSPACE}/app/`

### 1.1 结构清单

- `backend/`：`main.py`、`inference.py`、`csv_parser.py`、`schemas.py`、`stats.py` 及后端测试；唯一服务入口为 `app.backend.main:app`。
- `frontend/`：Vite + React + TypeScript 工程；页面位于 `src/pages/`，状态与统计纯函数位于 `src/state/`，API 封装位于 `src/api/`。
- `shared/config.py`：配置读取、路径解析、checkpoint 存在性检查。
- `config/settings.example.json`：无本机绝对路径的示例配置，使用 `<PROJECT_ROOT>` / `<APP_ROOT>` 占位符。
- `data/qa_phase3b*` 与 `data/qa_phase3b9`：历阶段自制 QA CSV，全部保留；`data/results/`、`data/uploads/` 为真实推理产物。
- `docs/`：API contract、冻结资产清单、各阶段报告及本报告。
- `requirements.txt`：空文件；实际后端依赖清单在 `backend/requirements.txt`。未删除，按「不确定用途文件保留」原则保留。
- `frontend/vite.config.js` 与 `vite.config.d.ts`：由 `tsc -b` 从 `vite.config.ts` 生成的产物，内容与 `.ts` 语义一致；不构成冲突入口，但属于冗余生成物。

### 1.2 结构审计结论

| 检查项 | 结论 |
| --- | --- |
| 多个互相冲突的启动入口 | 无。后端唯一 uvicorn 入口；前端唯一 Vite 配置来源为 `vite.config.ts` |
| 废弃但仍被引用的文件 | 未发现影响运行的引用；`ManualAction` 为未使用的占位类型，未改动 |
| 无用临时文件 | 仅有 `vite.config.js/.d.ts` 生成物与空 `app/requirements.txt`，均无功能影响；未删除 |
| 硬编码绝对路径 | `backend/`、`shared/`、`frontend/src/` 中无 `${HOME}`；文档中的路径为说明性记录 |
| 依赖缺失 | 当前环境齐备：Python 3.10.22（`ai_env`）、Node v22.23.4、npm 10.9.9；前端 `node_modules/` 存在 |
| 端口配置一致性 | 后端 8000、前端 5173；Vite proxy 与 CORS 白名单一致 |
| 模型路径 | `settings.example.json` 占位符解析到冻结 E3-A checkpoint；`/api/health` 返回正确 SHA-256 |
| 手动启动但文档缺失 | 存在：README 未说明 `PYTHONPATH`、`HF_HUB_OFFLINE`、双终端启动与健康检查地址 |
| 当前 Mac 可运行性 | 实测可运行，真实 MPS 推理成功 |

---

## 2. 八个模块验收结果

| 模块 | 结论 | 关键口径与真实数据来源 |
| --- | --- | --- |
| Overview | PASS | `results.length` 为总评论数；有/无 aspect 评论分开；Aspect 实例数 `Σaspects.length`；四类 sentiment 独立；Conflict 单独展示；规则近似标注为 approximate |
| Aspect Analysis | PASS | 原始 aspect 字符串精确聚合，不合并大小写/同义词；四类独立；Negative 排名排除 Conflict；证据来自真实 `results` |
| Review Explorer | PASS | 评论正文与 aspect 来自 `/result`；关键词仅搜 `text`；No Aspect 精确筛选；分页正常；批次切换显示对应评论 |
| Issue Alerts | PASS | 仅 Negative 触发；同一原始 aspect ≥2 条不同 `review_id`；按 `review_id` 去重；Conflict 不进入；状态按 `batch_id + aspect` 隔离 |
| Action Tracking | PASS | 支持创建/编辑/删除；来源为 `issue_alert/review/aspect/manual`；Completed 必须填 Resolution；任务状态与提醒状态独立；证据失效时显示 unavailable |
| Reports | PASS | 评论数与 Aspect 实例数分离；任务按 `batchId` 严格过滤；提醒状态来自 `ri.alertStatus.v1`；证据来自真实评论；PDF 打印路径通过 |
| Customer Insights | PASS | 评论级六类互斥；Mixed = 同一评论 ≥2 种 sentiment；Conflict 独立且交叉统计；共现按评论内 aspect 去重、无序两两组合；无顾客画像/忠诚度/流失预测 |
| Data Management | PASS | 真实上传/分析接口；状态来自 `/jobs/{id}`；后端不可用时保留可靠状态；批次列表仅本地；本地移除明示不删服务器数据；损坏/保存失败有提示 |

---

## 3. 端到端业务流程验收

使用真实后端、冻结 E3-A 与自制 QA CSV；未读取 Test 数据，未训练模型。

### 流程 A：首次使用

- QA CSV：`data/qa_phase3b4/alerts_mixed_20261206.csv`。
- 生成真实批次 `csv_310edeebe8c8`：8 条评论、7 条有 aspect、1 条无 aspect、13 个 aspect 实例。
- 完成：后端健康 → Data Management → 指南/模板 → 文件预览 → 真实上传 → 自动分析 → batch_id/评论数确认 → 设为当前批次。
- 上传成功与分析完成明确区分；batch_id 写入 `ri.batches.v1` 与 `ri.currentBatch.v1`。

### 流程 B：分析结果查看

- 同一 `batch_id=csv_310edeebe8c8` 依次打开 Overview、Aspect Analysis、Review Explorer、Issue Alerts、Customer Insights、Reports。
- 六个页面均显示同一批次，评论数均为 8；Reports 与 Aspect Analysis 的 Aspect 实例数均为 13。
- Customer Insights 可生成洞察；Reports 可生成报告；未出现静态 demo 数据或跨批次混用。

### 流程 C：经营问题处理

- Issue Alerts 基于真实结果生成 3 项提醒。
- 从提醒点击 `Create Action`：任务保留 `sourceType=issue_alert`、正确 `batchId`、来源 aspect 与至少 2 条来源 review_id。
- 填写负责人、优先级、处理方案后保存；状态 `todo → in_progress → completed`，Completed 前填写 Resolution。
- 将提醒状态改为 resolved 后，任务仍为 completed，证明两套状态独立。
- Reports 中可看到关联任务与提醒状态。

### 流程 D：批次管理

- 第二批次 `csv_9606add37fd7` 来自无 aspect QA CSV。
- 切换当前批次后，Overview 使用新批次；刷新后恢复。
- 批次详情显示真实 `results.length`、有/无 aspect 评论与 Aspect 实例数口径。
- 本地历史移除经过二次确认；移除后后端 `/jobs/{id}` 仍为 200，Action Task 与 Alert Status 未被删除；当前批次已清理或切换。

**端到端合计：60/60 检查通过，浏览器运行时错误 0 条。**

---

## 4. 数据一致性检查

基准批次 `csv_310edeebe8c8` 的真实结果：

| 指标 | 后端 `/result` 计算 | 页面展示 |
| --- | --- | --- |
| 评论总数 | 8 | Overview / Aspect Analysis / Review Explorer / Issue Alerts / Reports / Customer Insights 均为 8 |
| Aspect 实例数 | 13 | Aspect Analysis = 13；Reports = 13 |
| Positive | 4（30.8%） | Overview = 4（30.8%）；Reports = 4（30.8%）；Aspect Analysis 表格求和 = 4 |
| Negative | 9（69.2%） | Overview = 9（69.2%）；Reports = 9（69.2%）；Aspect Analysis 表格求和 = 9 |
| Neutral | 0 | Overview / Reports = 0；Aspect Analysis 表格求和 = 0 |
| Conflict | 0 | Overview / Reports = 0；Aspect Analysis 表格求和 = 0；未并入 Negative |

补充核对：

- Overview 与 Reports 使用相同情感占比口径：情感 aspect 实例数 / Aspect 实例总数。
- Customer Insights 使用评论级互斥分类，分母为 `review_id` 去重后的评论数；与 aspect 实例占比口径不同，页面已明确说明。
- Conflict 独立展示，未参与 Negative 预警排名。
- 所有页面无 confidence 字段或虚构顾客画像。

---

## 5. 自动化测试结果

### 5.1 单元测试

| 脚本 | 结果 |
| --- | --- |
| `test:stats` | PASS，5/5 |
| `test:reviews` | PASS，12/12 |
| `test:alerts` | PASS，16/16 |
| `test:aspects` | PASS，13/13 |
| `test:actions` | PASS，34/34 |
| `test:actions:store` | PASS，16/16 |
| `test:reports` | PASS，27/27 |
| `test:insights` | PASS，48/48 |
| `test:data` | PASS，18/18 |
| `test:batches` | PASS，17/17 |
| `test:upload` | PASS，10/10 |

合计 **216/216 PASS，0 FAIL**。

### 5.2 真实批次 verify 脚本

| 脚本 | 结果 |
| --- | --- |
| `verify:overview` | PASS（全部断言通过，exit 0） |
| `verify:reviews` | PASS |
| `verify:alerts` | PASS |
| `verify:aspects` | PASS |
| `verify:actions` | PASS |
| `verify:reports` | PASS |
| `verify:insights` | PASS |
| `verify:data` | PASS |

全部 exit 0；真实推理仅使用项目自制 QA CSV。

### 5.3 其它自动化验收

- 端到端业务流程：60/60 PASS。
- 浏览器八路由审计：54/54 非溢出/非空白/连接/按钮链接/刷新检查通过；运行时错误 0。
- PDF 打印路径：8/8 PASS，包含打印调用、标题含 batch_id、5 个 `no-print` 元素隐藏、正文保留、标题恢复。

---

## 6. 浏览器验收结果

### 6.1 桌面端

- 八个路由全部正常打开、非空白、后端连接正常、无横向溢出。
- 八页均使用同一 batch_id；无空按钮、无 `href="#"` 或空链接。
- 刷新后当前批次恢复。
- 浏览器运行时错误 0 条。

### 6.2 390px 窄屏

- 八个路由均非空白；运行时错误 0 条。
- Issue Alerts、Reports、Customer Insights、Data Management 无横向溢出。
- **发现 4 项横向溢出（P3，详见第 11 节）**：
  - Overview：65px
  - Aspect Analysis：65px
  - Review Explorer：33px
  - Action Tracking：27px

### 6.3 PDF / Print

- `Export PDF` 真实调用 `window.print()`。
- 打印时 `document.title = Restaurant_Insight_Report_<batch_id>`，结束后恢复。
- `print` 媒体下 5 个 `no-print` 元素全部隐藏，报告正文保留。

---

## 7. TypeScript 和 Build 结果

- `npm run typecheck`：exit 0，无错误。
- `npm run build`：exit 0，`vite v5.4.21`，2221 modules transformed，`✓ built in 1.16s`。
- 产物：`dist/index.html` 0.49 kB、`dist/assets/index-2u4kfN8g.css` 45.73 kB、`dist/assets/index-DK3JI43Q.js` 751.08 kB。
- Warning：主 JS chunk >500 kB（既有体积提示，不影响构建成功）。

---

## 8. 启动方式

### 8.1 环境要求（实测）

| 项 | 版本 / 位置 |
| --- | --- |
| 系统 | macOS |
| Python | 3.10.22（conda 环境 `ai_env`） |
| 核心模型依赖 | torch 2.5.1、transformers 4.46.3、pytorch-crf 0.7.2、numpy 1.26.4、pandas 2.2.3 |
| 服务依赖 | fastapi 0.115.6、uvicorn 0.34.0、python-multipart 0.0.20、pydantic 2.9.2、anyio 4.4.0 |
| Node.js | v22.23.4 |
| npm | 10.9.9 |
| 前端依赖 | `/app/frontend/node_modules/` 已安装；缺失时 `npm install` |
| 冻结模型 | `DS2-ABSA-main（原数据集）/outputs/res14_e3a_oversample_20261206/checkpoints/best_dev_four_class.bin` |
| 环境变量 | `PYTHONPATH` 需含工作区根、`app/` 父级与 `.venv_pkgs`；`HF_HUB_OFFLINE=1` |

### 8.2 终端 A — 启动后端

```bash
cd ${WORKSPACE}
export PYTHONPATH="${WORKSPACE}/.venv_pkgs:${WORKSPACE}:${WORKSPACE}/DS2-ABSA-main（原数据集）"
export HF_HUB_OFFLINE=1
${CONDA_PREFIX}/envs/ai_env/bin/python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

健康检查：`http://127.0.0.1:8000/api/health`

### 8.3 终端 B — 启动前端

```bash
cd ${WORKSPACE}/app/frontend
npm run dev
```

访问：`http://127.0.0.1:5173/data`

前端端口固定为 5173，因为后端 CORS 白名单仅包含 `localhost:5173` 与 `127.0.0.1:5173`。

### 8.4 使用流程

1. 打开 Data Management，阅读上传指南。
2. 选择或拖拽英文评论 CSV，检查预览。
3. 点击 Upload CSV，等待真实分析完成。
4. 在 Overview / Aspect Analysis / Review Explorer 查看反馈。
5. 在 Issue Alerts 查看重复负面问题并设置处理状态。
6. 从提醒创建 Action Task，填写负责人、方案与 Resolution。
7. 在 Customer Insights 查看评论级反馈模式。
8. 在 Reports 生成报告并导出 PDF。

---

## 9. README 状态

**结论：README 未达到最终交付说明要求，记为 P1。**

`app/README.md` 仍停留在 Phase 1：

- 第 10 行写明「当前状态：Phase 1 仅完成工程初始化，尚未实现模型推理、API、前端页面」。
- 第 74–79 行将推理服务、八模块、端到端验收列为「未完成」。
- 第 100 行写「当前不要自动进入 Phase 2」。
- 缺少 Python/Node 版本、依赖安装、PYTHONPATH/HF_HUB_OFFLINE、双终端启动命令、健康检查地址、使用步骤、常见问题和完整系统局限。

本阶段按保护规则**未修改 README**。建议人工授权后先备份，再按第 8 节内容重写；不得直接覆盖而不留备份。

---

## 10. 已知限制

1. 模型主要适用于英文评论，`max_length=128`，长评论可能截断。
2. 模型不输出 confidence；页面不显示置信度。
3. E3-A 的 Conflict 识别能力有限（Dev F1=0.0667），不作可靠预警。
4. 无顾客身份画像、忠诚度或流失预测。
5. 无云端多人协作；任务与提醒状态保存在当前浏览器 localStorage。
6. 后端无批次列表、服务端删除、原始 CSV 下载 API。
7. 本地历史移除不删除服务器文件与分析结果。
8. 部分畸形 CSV 由后端返回 500 纯文本 `Internal Server Error`；前端如实展示，但不能给出细粒度原因。
9. Build 存在主 chunk >500 kB 的既有提示。
10. `vite.config.js/.d.ts` 为生成物，`app/requirements.txt` 为空；均未删除。

---

## 11. 发现的问题及严重程度

| 编号 | 等级 | 问题 | 位置 / 复现 | 影响 | 建议修复 | 本阶段处理 |
| --- | --- | --- | --- | --- | --- | --- |
| P1-1 | **P1** | README 停留在 Phase 1，缺少最终启动和使用说明 | `app/README.md` 第 10、64–100 行 | 最终用户无法按文档独立启动；作为独立交付包不合格 | 备份后按第 8 节重写 README，补充 FAQ 与系统局限 | 未修改，等待人工授权 |
| P3-1 | P3 | 390px 窄屏横向溢出 | 载入真实批次 `csv_310edeebe8c8` 后，Overview 65px、Aspect Analysis 65px、Review Explorer 33px、Action Tracking 27px | 仅窄屏体验；桌面端与核心流程不受影响 | 在 `frontend/src/styles/global.css` 的 700px 媒体查询中收敛 `.metric-grid`、`.page-header__actions`、`.batch-code` 与表格容器宽度 | 未修改，等待人工授权 |
| P3-2 | P3 | 后端对部分畸形 CSV 返回 500 纯文本 | 空文件、缺列、非法编码 QA 文件经 `/api/upload-csv` | 前端已有上传前检查，错误可见但原因不细 | 如需细粒度错误，须改后端异常映射；本阶段禁止修改后端 | 记录，未修改 |
| P3-3 | P3 | Vite 主 chunk >500 kB | `npm run build` warning | 非阻断，仅体积提示 | 可选代码拆分；非本阶段范围 | 记录，未修改 |
| P3-4 | P3 | 冗余生成文件与空依赖文件 | `frontend/vite.config.js`、`vite.config.d.ts`、`app/requirements.txt` | 目录整洁性/潜在配置误读，无功能影响 | 人工确认后再决定是否清理 | 保留，未删除 |

**P0：无。P2：无。**

---

## 12. 资产保护检查

- 审计前建立 210 个文件的 SHA-256 基线；审计结束复核 **0 个文件发生变化**。
- 未修改：backend、shared、config、已验收模块核心逻辑、API contract、模型推理流程、标签体系、统计口径、数据存储结构。
- 未修改研究目录、旧版 Demo、历史训练代码、训练/验证/测试数据。
- 未读取 `test_all.json` 内容；仅记录其元数据 `size=326938, mtime=Jul 27 00:47:53 2026`，与审计前一致。
- 未训练模型、未复制 checkpoint。
- 冻结 E3-A checkpoint SHA-256 保持一致：
  `953772f8dc5aa82cda3d72ba128e3ab8f8c5df5d33d890c8bcb3a2a71a91bc83`
- 未删除 QA 数据、日志或不确定用途文件。
- 本阶段唯一新增文件为 `docs/phase4_final_acceptance_report.md`。

---

## 13. 最终是否建议交付

**功能层面：建议交付演示。** 八个模块、端到端业务流程、真实模型推理、跨模块数据一致性、任务/提醒协作、报告生成与批次管理均通过验收，未发现 P0/P2 问题。

**交付包层面：有条件交付。** P1-1（README 停留在 Phase 1）会直接影响最终用户独立启动，建议在正式交付前获得授权并更新 README。P3 窄屏溢出不阻断桌面演示，可排在后续样式修复。

**结论：系统本体可交付；文档必须先处理 P1 后，才能作为无需口头补充的完整独立交付包。**

---

## 14. 停止条件

- 本阶段未进入新开发阶段，未自动修复任何问题。
- 临时后端（8000）、前端（5173）与无头浏览器（9227/9228）均已停止。
- 最终端口检查：8000、5173、9227、9228 全部释放。
- `pgrep` 检查：无相关残留进程。
- 等待人工确认是否授权处理 P1 README 与 P3 窄屏样式问题。
