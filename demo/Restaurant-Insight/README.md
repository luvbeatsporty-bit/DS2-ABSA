# Restaurant Insight（应用 Demo）

> **定位说明**：Restaurant Insight 是基于 DS²-ABSA 相关模型及推理能力开发的**前端应用 Demo**，不是 DS²-ABSA 的研究主体。仓库主体请见根目录 README。

## 它与核心研究的关系（依据代码确认，非推测）

| 项 | 事实 |
|---|---|
| 是否复用核心模型代码 | **是**。后端 `backend/inference.py` 直接 `from model.BertForSL import BertForSequenceLabeling`、`from utils.ABSATokenizer import Tokenizer4ABSA`、`from utils.tagging import TAG_SENTIMENT, decode_tag_spans`，即复用仓库 `src/` 下的 TAG-BERT 序列标注结构与 BIO/情感解码逻辑 |
| 使用哪份权重 | **独立训练的 E3-A 四分类 checkpoint**（原始路径 `outputs/res14_e3a_oversample_20261206/checkpoints/best_dev_four_class.bin`，SHA256 `953772f8dc5aa82cda3d72ba128e3ab8f8c5df5d33d890c8bcb3a2a71a91bc83`）。该权重不随本仓库发布，需按 `config/settings.example.json` 指向自行准备 |
| 是否调用三组正式实验 | **否**。Demo 仅做单模型前向 + 标签解码，不执行实验一/二/三的训练、消融或精炼流程 |
| 推理结果定位 | 应用展示用，**不作为三组研究实验结果** |

## 目录

| 路径 | 内容 |
|---|---|
| `backend/` | FastAPI 后端（main / inference / csv_parser / stats / schemas）+ 单测 |
| `shared/` | 配置读取模块（原始 `app/shared`） |
| `config/settings.example.json` | 配置示例（checkpoint 路径、device、seed、上传/结果目录） |
| `screenshots/` | 11 张真实前端截图（overview / aspect-analysis / review-explorer / issue-alerts / action-tracking / reports 等） |
| `docs/` | 原始 app README、配置说明、API 契约、最终验收报告 |
| 前端源码 | **不随本仓库分发**，见下方公开仓库链接 |

## 前端公开仓库

前端已独立发布，未在此重复复制源码，也未修改其历史提交：

**https://github.com/luvbeatsporty-bit/restaurant-insight-frontend**

## 运行说明（本地，需自行准备权重）

后端源码内部使用 `from app.backend import ...` / `from app.shared import ...` 的包结构。两种等价运行方式：

1. 将本目录的 `backend/` 与 `shared/` 置于一个名为 `app/` 的 Python 包下（保持原始的 `app.backend` / `app.shared` 导入路径），并在 `app/config/settings.json` 填写 checkpoint 路径；
2. 或设置 `PYTHONPATH` 使 `app` 包可被解析，再执行 `uvicorn app.backend.main:app --reload --port 8000`。

- 配置：`config/settings.example.json` 为模板；checkpoint 路径用 `<PROJECT_ROOT>` 占位符指向核心工程 `outputs/` 下的本地权重（权重不入库）。
- 设备：`resolve_device()` 优先 Apple MPS，回退 CPU。
- CORS：默认白名单为 `http://localhost:5173` / `http://127.0.0.1:5173`（本地开发用）。
- 依赖：`backend/requirements.txt`（FastAPI / uvicorn / torch / transformers 等）。
- 测试：`backend/test_*.py`（原始单测，未改动）。

> 本目录仅为 Demo 后端与集成说明；前端请 clone 上述公开仓库后按其中 README 启动（Vite dev server 默认 5173）。
