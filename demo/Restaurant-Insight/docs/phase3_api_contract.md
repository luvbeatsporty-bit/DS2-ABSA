# Restaurant Insight — Phase 3 前端 API 对接契约

- 日期：2026-12-06
- 性质：**只读检查**产物。基于 `app/backend/` 现有实现逐行核对，未修改任何后端代码、未训练、未读 Test、未改历史研究目录。
- 对照源码：`main.py`、`inference.py`、`csv_parser.py`、`schemas.py`、`stats.py`、`shared/config.py`、4 个测试文件、`settings.example.json`。
- 服务版本：`FastAPI title="Restaurant Insight API" version="0.2.0"`（`main.py:31`）。
- 状态：这是**当前实现的客观契约**，不是理想设计。所有已知缺口见 `phase2_frontend_readiness_report.md`。

---

## 0. 通用约定

| 项 | 值 / 说明 |
|---|---|
| Base URL | `http://127.0.0.1:8000`（uvicorn 启动端口，可配） |
| 数据格式 | 请求/响应均为 `application/json`；仅上传接口为 `multipart/form-data` |
| 字符编码 | 所有 JSON 落盘与响应均为 UTF-8（`ensure_ascii=False`） |
| CORS 白名单 | **仅** `http://localhost:5173` 与 `http://127.0.0.1:5173`（`main.py:34`），方法 `*`、头 `*`。前端 dev server 端口必须为 5173，否则浏览器跨域被拒。 |
| batch_id 格式 | `csv_<12位hex>` 或 `inline_<12位hex>`；客户端可自定义但仅允许 `[A-Za-z0-9_-]{1,64}`（`csv_parser.safe_batch_id`） |
| 任务标识 | 全流程靠 `batch_id` 贯穿；**没有**独立的 job id / request id |
| 时间戳字段 | `created_at` / `started_at` / `completed_at` 为 Unix 秒浮点（`time.time()`），前端需自行格式化 |
| 错误格式 | 所有异常为 FastAPI 标准 `{"detail": "<中文说明>"}`，HTTP 400/404/409/500 |
| 能力边界 | 无 confidence 字段；Conflict 不可作预警；aspect 为自由文本非标准分类；max_length=128 长评论截断 |

---

## 1. 接口总览（9 个，OpenAPI 实测路径）

| # | 方法 | 路径 | 用途 | 成功码 |
|---|---|---|---|---|
| 1 | GET | `/api/health` | 服务/模型状态、设备、checkpoint 标识 | 200 |
| 2 | POST | `/api/analyze` | 单条或多条评论内联推理（同步） | 200 |
| 3 | POST | `/api/upload-csv` | 上传 CSV，解析并建 batch（pending） | 200 |
| 4 | POST | `/api/analyze-csv/{batch_id}` | 对已上传 CSV 批次启动推理（同步） | 200 |
| 5 | GET | `/api/jobs/{batch_id}` | 查询任务状态与元信息 | 200 |
| 6 | GET | `/api/jobs/{batch_id}/result` | 获取完整推理结果 | 200 |
| 7 | GET | `/api/stats/{batch_id}` | 批次统计 | 200 |
| 8 | GET | `/api/reviews/{batch_id}` | 评论浏览 + 筛选 | 200 |
| 9 | GET | `/api/report/export/{batch_id}` | CSV 报告导出 | 200 |

> 注：`docs/` 中若未见 `/api/upload-csv` 之外的独立“开始分析”接口，请用 #4 `/api/analyze-csv/{batch_id}`。

---

## 2. 接口逐个契约

### 2.1 GET `/api/health`

**请求**：无参数。

**响应 200（模型正常）** — 来自 `main.py:100-112`：
```json
{
  "status": "ok",
  "model_loaded": true,
  "device": "mps",
  "checkpoint": {
    "path": "<checkpoint 绝对路径>",
    "experiment": "E3-A (res14_e3a_oversample_20261206)",
    "sha256": "953772f8dc5aa82cda3d72ba128e3ab8f8c5df5d33d890c8bcb3a2a71a91bc83",
    "strict_load": true,
    "num_labels": 9
  },
  "notes": ["模型无 confidence 输出", "Conflict 不可靠(Dev F1=0.0667)", "max_length=128 长评论会截断"]
}
```

**响应 200（模型加载失败，注意仍是 200）** — `main.py:94-99`：
```json
{
  "status": "degraded",
  "model_loaded": false,
  "error": "<异常字符串>",
  "checkpoint_path": "<配置中的路径>"
}
```
> ⚠️ 前端必须按 `status` 分支渲染：`degraded` 时**没有** `device` / `checkpoint` / `notes`，且 `checkpoint_path` 是顶层字符串而非对象。

**前端用途**：进入页面时探活；产品页脚展示模型标识与三条能力边界。

---

### 2.2 POST `/api/analyze`（内联评论推理，同步阻塞）

**请求体** — `AnalyzeRequest`（`main.py:79-81`）：
```json
{
  "reviews": [
    {"review_id": "R001", "text": "The food was delicious but the service was slow."},
    {"text": "缺 review_id 时自动按行号生成 R0001"}
  ],
  "batch_id": "可选，自定义；省略则生成 inline_<hex>"
}
```
- `reviews` 必填，非空，最多 **2000** 条（`main.py:122`）；每条必须有 `text` 字段，否则 400。
- `review_id` 可选，缺省 `R{i+1:04d}`；`text` 会被 `str()` 强转。

**响应 200**（`main.py:158-163`）：
```json
{
  "batch_id": "inline_xxxxxxxxxxxx",
  "status": "completed",
  "count": 2,
  "inference_stats": {
    "total": 2, "analyzed": 2, "empty": 0, "failed": 0,
    "batches": 1, "elapsed_seconds": 0.31
  }
}
```
> ⚠️ **此接口响应中不含 `results` 数组**。要拿结果必须再调 `GET /api/jobs/{batch_id}/result`。这是前端最容易踩的坑。

**失败**：`status` 落盘为 `failed` 且写 `error`，同时 HTTP 500 `{"detail":"推理失败: ..."}`。

---

### 2.3 POST `/api/upload-csv`（CSV 上传）

**请求**：`multipart/form-data`，字段名固定为 `file`（`main.py:167` `File(...)`）。
```
POST /api/upload-csv
Content-Type: multipart/form-data
file: reviews.csv
```

**响应 200**（`main.py:190-194`）：
```json
{
  "batch_id": "csv_xxxxxxxxxxxx",
  "status": "pending",
  "parsed": {
    "total_rows": 10,
    "parsed": 10,
    "skipped_empty": 0,
    "skipped_long": 0,
    "text_column": "text",
    "id_column": "review_id"
  }
}
```
- 原始 CSV 落盘 `app/data/uploads/<安全化文件名>`；解析后的评论与 `parse` 统计落入 `app/data/results/<batch_id>.json`，状态 `pending`。
- 解析错误（空文件 / 编码不支持 / 无文本列 / 超限）抛 `CSVParseError`，FastAPI 返回 400 `{"detail":"..."}`（ValueError 子类由 FastAPI 默认处理为 500 还是 400 取决于版本，前端应对非 2xx 统一展示 `detail`）。

**支持列**（`csv_parser.py:27-28`）：
- 文本列：`text / review / comment / content / review_text / body / 评论 / 文本`
- ID 列：`review_id / id / reviewid / 评论id / 编号`；无则按行号 `R0001` 起。

**限制**：10 MB / 20000 行 / 单条 4000 字符（超长与超单元格计入 `skipped_long`）。

---

### 2.4 POST `/api/analyze-csv/{batch_id}`（开始分析，同步阻塞）

**请求**：路径参数 `batch_id`，无请求体（`main.py:197-198`）。

**前置条件**：`job.source == "csv"` 且 `status == "pending"`，否则 400 `{"detail":"批次不是待分析的 CSV 批次"}`（`main.py:202-203`）。

**响应 200**（`main.py:224`）：
```json
{"batch_id": "csv_xxxxxxxxxxxx", "status": "completed", "count": 10}
```

> ⚠️ **关键行为**：这是同步接口——推理在本次 HTTP 请求内完成，请求期间状态先落盘 `running`，完成后落盘 `completed`。前端 `await` 该请求即可拿到完成结果；**不要**预期它立即返回 `running` 再靠轮询推进度。轮询 `running` 仅在并发调用时才有机会观察到。

---

### 2.5 GET `/api/jobs/{batch_id}`（状态查询）

**响应 200**（`main.py:230-241`）：
```json
{
  "batch_id": "csv_xxxxxxxxxxxx",
  "status": "completed",
  "source": "csv",
  "total": 10,
  "parse": {"total_rows":10,"parsed":10,"skipped_empty":0,"skipped_long":0,"text_column":"text","id_column":"review_id"},
  "inference_stats": {"total":10,"analyzed":9,"empty":0,"failed":0,"batches":1,"elapsed_seconds":0.53},
  "error": null,
  "created_at": 1765000000.0,
  "started_at": 1765000001.0,
  "completed_at": 1765000002.0
}
```
- `status ∈ {pending, running, completed, failed}`。
- **失败时** `error` 为非空字符串，前端可展示；未失败为 `null`。
- `batch_id` 不存在 → 404 `{"detail":"batch_id 不存在: ..."}`。

---

### 2.6 GET `/api/jobs/{batch_id}/result`（结果查询）

**响应 200**（`main.py:249`）：
```json
{
  "batch_id": "csv_xxxxxxxxxxxx",
  "results": [
    {
      "review_id": "R001",
      "text": "The food was delicious but the service was slow.",
      "aspects": [
        {"aspect":"food","sentiment":"positive","start_offset":4,"end_offset":8},
        {"aspect":"service","sentiment":"negative","start_offset":31,"end_offset":38}
      ]
    }
  ]
}
```
- `sentiment ∈ {positive, negative, neutral, conflict}`。
- `text[start_offset:end_offset] == aspect` 已由后端强校验（`schemas.validate_review_dict`）。
- 无 aspect 的评论：`"aspects": []`。
- 未完成 → 409 `{"detail":"批次尚未完成: <status>"}`。

---

### 2.7 GET `/api/stats/{batch_id}`（统计查询）

**响应 200** — `stats.compute_stats`（`main.py:257`、`stats.py:91-107`）：
```json
{
  "batch_id": "csv_xxxxxxxxxxxx",
  "stats": {
    "basic": {
      "total_reviews": 10,
      "analyzed_reviews": 9,
      "no_aspect_reviews": 1,
      "total_aspects": 10
    },
    "sentiments": {
      "positive": {"count": 6, "ratio": 0.6},
      "negative": {"count": 3, "ratio": 0.3},
      "neutral":  {"count": 1, "ratio": 0.1},
      "conflict": {"count": 0, "ratio": 0.0}
    },
    "top_aspects": [
      {"aspect":"food","count":3,"approx_category":"food","category_source":"rule_based_approx"}
    ],
    "aspect_distribution": [
      {"aspect":"food","count":3,"sentiments":{"positive":3,"negative":0,"neutral":0,"conflict":0},
       "approx_category":"food","category_source":"rule_based_approx"}
    ],
    "top_negative_aspects": [{"aspect":"service","negative_count":3}],
    "notes": ["aspect 为模型抽取的自由文本...", "模型无经认证的置信度...", "Conflict 识别不可靠..."]
  }
}
```
- **ratio 分母是 `total_aspects`（aspect 总数），不是评论数**（`stats.py:56-57`）。前端展示占比时需注明口径。
- `top_aspects` / `aspect_distribution` 最多 20 项，`top_negative_aspects` 最多 20 项。
- `approx_category ∈ {food, service, ambience, price, other}`，**规则近似**，非模型标准分类；前端必须标注 `category_source`。
- 未完成 → 409。

---

### 2.8 GET `/api/reviews/{batch_id}`（评论筛选）

**查询参数**（`main.py:261`）：
| 参数 | 类型 | 说明 |
|---|---|---|
| `sentiment` | string，可选 | 精确匹配 `positive/negative/neutral/conflict`；非法值返回空列表（不报错） |
| `aspect` | string，可选 | 对原始 aspect 做**大小写不敏感子串**匹配（`stats.py:124-125`） |

**响应 200**（`main.py:266`）：
```json
{
  "batch_id": "csv_xxxxxxxxxxxx",
  "count": 5,
  "reviews": [
    {
      "review_id": "R002",
      "text": "Service was slow.",
      "aspects": [{"aspect":"Service","sentiment":"negative","start_offset":0,"end_offset":7}]
    }
  ]
}
```
> ⚠️ 筛选命中的评论，其 `aspects` 数组**只保留匹配到的 aspect**（`stats.py:119-129` 先过滤再赋回），不是原始全部 aspect。前端若要做“整条评论高亮全部方面”，应改从 `/result` 取全量后本地过滤。

**调用示例**：
```
GET /api/reviews/csv_x?sentiment=negative
GET /api/reviews/csv_x?aspect=service
GET /api/reviews/csv_x?sentiment=negative&aspect=service
```

---

### 2.9 GET `/api/report/export/{batch_id}`（报告导出）

**响应 200**（`main.py:288-294`）：
```json
{
  "batch_id": "csv_xxxxxxxxxxxx",
  "format": "csv",
  "filename": "csv_xxxxxxxxxxxx_report.csv",
  "content": "review_id,text,aspect,sentiment,start_offset,end_offset,approx_category\nR001,...\n",
  "note": "approx_category 为规则近似归类，非模型标准分类；Conflict 不可靠，不作预警。"
}
```
> ⚠️ **返回的是 JSON 内嵌 CSV 字符串，不是文件下载流**（无 `Content-Disposition`、无 `StreamingResponse`）。前端需自行 `new Blob([content], {type:'text/csv;charset=utf-8'})` + `URL.createObjectURL` + `<a download>` 触发下载；若要中文 Excel 不乱码需加 BOM `\ufeff`。
> CSV 表头固定 7 列；无 aspect 的评论也会输出一行，aspect 相关列为空。

未完成 → 409。

---

## 3. 完整业务流程调用顺序

### 3.1 CSV 上传—分析—展示—筛选—导出（主流程）

```
1) POST /api/upload-csv      (multipart file=xxx.csv)
      ← batch_id, status=pending, parsed
2) POST /api/analyze-csv/{batch_id}       ← 同步等待；返回 status=completed, count
   （可选）期间轮询 GET /api/jobs/{batch_id} 观察 status；失败时读 error
3) GET /api/jobs/{batch_id}               ← 状态、耗时、inference_stats
4) GET /api/jobs/{batch_id}/result        ← 全量结构化结果（含所有 aspects）
5) GET /api/stats/{batch_id}              ← 经营概览 / 方面分析 / 情感分布
6) GET /api/reviews/{batch_id}?...        ← 评论浏览与筛选
7) GET /api/report/export/{batch_id}      ← 取 JSON.content，前端 Blob 下载
```

### 3.2 内联单条/多条评论（无需 CSV）

```
POST /api/analyze  {reviews:[...]}  ← batch_id, status=completed, count
GET  /api/jobs/{batch_id}/result    ← 取结果（/analyze 响应本身不含 results）
```

### 3.3 失败处理

- 同步接口（`/api/analyze`、`/api/analyze-csv`）失败：**HTTP 500** `{"detail":"推理失败: ..."}`；同时 job 落盘 `status=failed` + `error`。
- 前端应同时处理：请求层非 2xx 的 `detail` 展示 + 轮询 jobs 的 `error` 兜底展示。
- 前置条件类失败是 400/404/409，均带 `detail`。

---

## 4. 数据结构字典（前端 TS 建议）

```ts
type Sentiment = 'positive' | 'negative' | 'neutral' | 'conflict';
interface AspectResult { aspect: string; sentiment: Sentiment; start_offset: number; end_offset: number; }
interface ReviewResult { review_id: string; text: string; aspects: AspectResult[]; }
interface InferStats { total:number; analyzed:number; empty:number; failed:number; batches:number; elapsed_seconds:number; }
type JobStatus = 'pending' | 'running' | 'completed' | 'failed';
interface Job {
  batch_id: string; status: JobStatus; source: 'csv'|'inline'; total: number;
  parse?: ParseStat; inference_stats?: InferStats; error: string|null;
  created_at: number; started_at?: number; completed_at?: number;
}
interface StatBlob {
  basic: {total_reviews:number; analyzed_reviews:number; no_aspect_reviews:number; total_aspects:number};
  sentiments: Record<Sentiment, {count:number; ratio:number}>;
  top_aspects: Array<{aspect:string; count:number; approx_category:string; category_source:string}>;
  aspect_distribution: Array<{aspect:string; count:number; sentiments:Record<Sentiment,number>; approx_category:string; category_source:string}>;
  top_negative_aspects: Array<{aspect:string; negative_count:number}>;
  notes: string[];
}
```
> **禁止**在这些类型中加入 `confidence` 字段（后端 schema 明确拒绝，模型也无此输出）。

---

## 5. 与旧前端 demo 的字段映射（迁移必读）

旧 `前端 demo/src/lib/data.ts` 的类型与新 API **命名不同**，不能直接复用：

| 语义 | 旧 demo（`data.ts`） | 新 API | 需转换 |
|---|---|---|---|
| 评论 ID | `Review.id` | `ReviewResult.review_id` | ✅ |
| 方面词 | `Aspect.term` | `AspectResult.aspect` | ✅ |
| 情感 | `Aspect.polarity` | `AspectResult.sentiment` | ✅ |
| 起点 | `Aspect.from` | `AspectResult.start_offset` | ✅ |
| 终点 | `Aspect.to` | `AspectResult.end_offset` | ✅ |
| 数据源 | 静态 `app-data.json` | 真实 API / 批次 JSON | ✅ |

旧 demo 的 `POLARITY` 配色表（positive 绿 / negative 红 / neutral 灰蓝 / conflict 紫）可直接复用；但注意项目全局规范要求**涨红跌绿**仅用于金融场景，情感配色沿用 demo 即可。

---

## 6. 能力边界（前端必须如实呈现）

1. 无 confidence，禁止显示置信度条/百分比。
2. Conflict Dev F1=0.0667、P=0.143，**不得**做自动预警或高亮告警。
3. aspect 为模型抽取的自由文本；`approx_category` 是规则近似（food/service/ambience/price/other），标注 `category_source=rule_based_approx`，不得冒充训练好的标准四分类。
4. `max_length=128`，长评论截断，后段 aspect 可能漏检。
5. E3-A 未经 Test 评估，不宣称最终泛化指标；health 的 notes 已写明。

---

## 7. 前端不可从 API 获得的字段（产品需求缺口）

| 产品模块（README 八模块） | API 支撑 | 说明 |
|---|---|---|
| 经营概览 / 方面分析 / 评论浏览 / 报告中心 | ✅ 由 `stats` + `result` + `reviews` + `export` 支撑 | 数值真实 |
| 顾客洞察（顾客画像/消费水平） | ❌ 无字段 | 需前端基于 aspect 自行推导并明确标注“规则推导”，不可伪造画像 |
| 问题预警 | ⚠️ `top_negative_aspects` 可作参考 | Conflict 禁用；无专用预警 API |
| 改进任务 | ❌ 无字段 | 无任务生成/存储接口，只能前端临时展示 |
| 数据管理（批次列表/删除） | ❌ 无 API | 只有单 batch 查询，无列所有批次、无删除接口 |

前端不得硬编码上述缺失数据冒充真实模型结果；如需展示应标注“规则推导/暂未接入”。

---

## 8. 只读核对证据

- 重启可查：新 Python 进程直接调 `get_job/get_job_result/get_stats/get_reviews/export_report` 读历史 `csv_4a03a5383ea6`，全部成功（status=completed，results=10 条，basic 一致，导出 CSV 正常）。证明状态完全来自磁盘 JSON，服务重启后历史 batch_id 可查。
- CSV 中文：BOM + 中文列名 `评论/评论ID` 解析为 `text_column=评论`、`id_column=评论ID`，中文文本原文保留。
- 空行：2 行空/纯空格被跳过，`skipped_empty=2`。
- 重复评论：3 行相同文本全部保留（无去重）。
- 中文文件名：`顾客评论.csv → csv.csv`、`我的 评论 2026.csv → 2026.csv`（正则清洗丢中文）。
- 本检查未启动服务、未加载模型、未写任何 `app/data/` 文件、未读 Test 数据、未改历史研究目录。
