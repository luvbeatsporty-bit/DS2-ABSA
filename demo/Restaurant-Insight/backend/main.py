"""Restaurant Insight FastAPI 后端（Phase 2）。

只使用真实 E3-A 模型推理；不训练、不读 Test、不伪造进度/confidence。
结果落盘 app/data/results/，上传落盘 app/data/uploads/，以 batch_id 区分。

启动（工作区根执行）：
  export PYTHONPATH="<.venv_pkgs>:<项目根>:<工作区根>" HF_HUB_OFFLINE=1
  uvicorn app.backend.main:app --reload --port 8000
"""
from __future__ import annotations

import csv
import io
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.backend import csv_parser, inference, stats as stats_module
from app.backend.schemas import validate_review_dict
from app.shared import config as app_config

LOGGER = logging.getLogger("restaurant_insight.main")

app = FastAPI(title="Restaurant Insight API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_SETTINGS: Optional[Dict[str, Any]] = None


def get_settings() -> Dict[str, Any]:
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = app_config.load_settings()
    return _SETTINGS


def results_dir() -> Path:
    return Path(get_settings()["result_dir"])


def upload_dir() -> Path:
    return Path(get_settings()["upload_dir"])


def _job_path(batch_id: str) -> Path:
    return results_dir() / f"{csv_parser.safe_batch_id(batch_id)}.json"


def _load_job(batch_id: str) -> Dict[str, Any]:
    path = _job_path(batch_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"batch_id 不存在: {batch_id}")
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _save_job(job: Dict[str, Any]) -> None:
    path = _job_path(job["batch_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(job, handle, ensure_ascii=False, indent=2)
    tmp.replace(path)


# ---- 请求模型 ----
class AnalyzeRequest(BaseModel):
    reviews: List[Dict[str, Any]] = Field(..., description="[{review_id?, text}]")
    batch_id: Optional[str] = None


# ---- 接口 ----
@app.get("/api/health")
def health():
    settings = get_settings()
    try:
        engine = inference.get_engine(settings)
        loaded = engine.model.training is False
        info = engine.load_info
    except Exception as exc:  # 加载失败如实报告
        LOGGER.exception("模型加载失败")
        return {
            "status": "degraded",
            "model_loaded": False,
            "error": str(exc),
            "checkpoint_path": settings["checkpoint_path"],
        }
    return {
        "status": "ok",
        "model_loaded": loaded,
        "device": info["device"],
        "checkpoint": {
            "path": info["checkpoint_path"],
            "experiment": "E3-A (res14_e3a_oversample_20261206)",
            "sha256": "953772f8dc5aa82cda3d72ba128e3ab8f8c5df5d33d890c8bcb3a2a71a91bc83",
            "strict_load": info["strict_load"],
            "num_labels": info["num_labels"],
        },
        "notes": ["模型无 confidence 输出", "Conflict 不可靠(Dev F1=0.0667)", "max_length=128 长评论会截断"],
    }


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest):
    settings = get_settings()
    batch_id = csv_parser.safe_batch_id(req.batch_id or f"inline_{uuid.uuid4().hex[:12]}")
    reviews = req.reviews
    if not reviews:
        raise HTTPException(status_code=400, detail="reviews 不能为空")
    if len(reviews) > 2000:
        raise HTTPException(status_code=400, detail="单次最多 2000 条评论")

    # 逐条基本校验
    cleaned: List[Dict[str, str]] = []
    for i, item in enumerate(reviews):
        if not isinstance(item, dict) or "text" not in item:
            raise HTTPException(status_code=400, detail=f"第 {i + 1} 条缺少 text 字段")
        cleaned.append({"review_id": str(item.get("review_id", f"R{i + 1:04d}")), "text": str(item["text"])})

    job: Dict[str, Any] = {
        "batch_id": batch_id,
        "status": "running",
        "source": "inline",
        "created_at": time.time(),
        "total": len(cleaned),
    }
    _save_job(job)
    try:
        engine = inference.get_engine(settings)
        results, run_stats = engine.predict_batch(cleaned)
        for row in results:
            validate_review_dict(row)
        job.update(
            status="completed",
            results=results,
            inference_stats=run_stats.as_dict(),
            completed_at=time.time(),
        )
        _save_job(job)
    except Exception as exc:
        LOGGER.exception("analyze 失败 batch_id=%s", batch_id)
        job.update(status="failed", error=str(exc), completed_at=time.time())
        _save_job(job)
        raise HTTPException(status_code=500, detail=f"推理失败: {exc}")

    return {
        "batch_id": batch_id,
        "status": "completed",
        "count": len(results),
        "inference_stats": run_stats.as_dict(),
    }


@app.post("/api/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    settings = get_settings()
    raw = await file.read()
    parsed = csv_parser.parse_csv_bytes(raw)
    batch_id = f"csv_{uuid.uuid4().hex[:12]}"

    # 上传文件只存 app/data/uploads/，文件名安全化
    target = csv_parser.safe_upload_path(upload_dir(), file.filename or "upload.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "wb") as handle:
        handle.write(raw)

    job: Dict[str, Any] = {
        "batch_id": batch_id,
        "status": "pending",
        "source": "csv",
        "filename": target.name,
        "created_at": time.time(),
        "total": len(parsed.reviews),
        "parse": parsed.as_dict(),
        "reviews": parsed.reviews,
    }
    _save_job(job)
    return {
        "batch_id": batch_id,
        "status": "pending",
        "parsed": parsed.as_dict(),
    }


@app.post("/api/analyze-csv/{batch_id}")
def analyze_csv(batch_id: str):
    """对已上传的 CSV 批次启动推理（真实状态迁移 pending→running→completed/failed）。"""
    settings = get_settings()
    job = _load_job(batch_id)
    if job.get("source") != "csv" or job.get("status") != "pending":
        raise HTTPException(status_code=400, detail="批次不是待分析的 CSV 批次")
    reviews = job.get("reviews", [])
    job.update(status="running", started_at=time.time())
    _save_job(job)
    try:
        engine = inference.get_engine(settings)
        results, run_stats = engine.predict_batch(reviews)
        for row in results:
            validate_review_dict(row)
        job.update(
            status="completed",
            results=results,
            inference_stats=run_stats.as_dict(),
            completed_at=time.time(),
        )
        _save_job(job)
    except Exception as exc:
        LOGGER.exception("analyze-csv 失败 batch_id=%s", batch_id)
        job.update(status="failed", error=str(exc), completed_at=time.time())
        _save_job(job)
        raise HTTPException(status_code=500, detail=f"推理失败: {exc}")
    return {"batch_id": batch_id, "status": "completed", "count": len(results)}


@app.get("/api/jobs/{batch_id}")
def get_job(batch_id: str):
    job = _load_job(batch_id)
    return {
        "batch_id": job["batch_id"],
        "status": job["status"],
        "source": job.get("source"),
        "total": job.get("total"),
        "parse": job.get("parse"),
        "inference_stats": job.get("inference_stats"),
        "error": job.get("error"),
        "created_at": job.get("created_at"),
        "started_at": job.get("started_at"),
        "completed_at": job.get("completed_at"),
    }


@app.get("/api/jobs/{batch_id}/result")
def get_job_result(batch_id: str):
    job = _load_job(batch_id)
    if job.get("status") != "completed":
        raise HTTPException(status_code=409, detail=f"批次尚未完成: {job.get('status')}")
    return {"batch_id": batch_id, "results": job.get("results", [])}


@app.get("/api/stats/{batch_id}")
def get_stats(batch_id: str):
    job = _load_job(batch_id)
    if job.get("status") != "completed":
        raise HTTPException(status_code=409, detail=f"批次尚未完成: {job.get('status')}")
    return {"batch_id": batch_id, "stats": stats_module.compute_stats(job.get("results", []))}


@app.get("/api/reviews/{batch_id}")
def get_reviews(batch_id: str, sentiment: Optional[str] = None, aspect: Optional[str] = None):
    job = _load_job(batch_id)
    if job.get("status") != "completed":
        raise HTTPException(status_code=409, detail=f"批次尚未完成: {job.get('status')}")
    rows = stats_module.filter_reviews(job.get("results", []), sentiment=sentiment, aspect=aspect)
    return {"batch_id": batch_id, "count": len(rows), "reviews": rows}


@app.get("/api/report/export/{batch_id}")
def export_report(batch_id: str):
    """优先 CSV 导出：逐 aspect 一行，原始 aspect 完整保留。"""
    job = _load_job(batch_id)
    if job.get("status") != "completed":
        raise HTTPException(status_code=409, detail=f"批次尚未完成: {job.get('status')}")
    results = job.get("results", [])
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["review_id", "text", "aspect", "sentiment", "start_offset", "end_offset", "approx_category"])
    for row in results:
        aspects = row.get("aspects", [])
        if not aspects:
            writer.writerow([row["review_id"], row["text"], "", "", "", "", ""])
        for a in aspects:
            writer.writerow([
                row["review_id"], row["text"], a["aspect"], a["sentiment"],
                a["start_offset"], a["end_offset"], stats_module.approximate_category(a["aspect"]),
            ])
    return {
        "batch_id": batch_id,
        "format": "csv",
        "filename": f"{batch_id}_report.csv",
        "content": output.getvalue(),
        "note": "approx_category 为规则近似归类，非模型标准分类；Conflict 不可靠，不作预警。",
    }
