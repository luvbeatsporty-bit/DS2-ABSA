"""配置读取与路径解析（Phase 2 实现）。

只做配置加载与路径解析，不加载模型、不做推理、不训练。
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

APP_ROOT = Path(__file__).resolve().parents[1]          # app/
WORKSPACE_ROOT = APP_ROOT.parent                        # 工作区根
DEFAULT_PROJECT_NAME = "DS2-ABSA-main（原数据集）"

REQUIRED_KEYS = (
    "checkpoint_path",
    "bert_model_path",
    "device",
    "max_length",
    "random_seed",
    "upload_dir",
    "result_dir",
)


def default_project_root() -> Path:
    """研究项目根：优先环境变量 RI_PROJECT_ROOT，否则按工作区结构推导。"""
    env = os.environ.get("RI_PROJECT_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    candidate = WORKSPACE_ROOT / DEFAULT_PROJECT_NAME
    if candidate.is_dir():
        return candidate
    # 兜底：工作区根下唯一含 outputs/ 的目录
    for child in WORKSPACE_ROOT.iterdir():
        if child.is_dir() and (child / "outputs").is_dir():
            return child
    raise FileNotFoundError("无法定位研究项目根，请设置 RI_PROJECT_ROOT")


def ensure_project_on_path(project_root: Path | None = None) -> Path:
    """把研究项目根加入 sys.path，以便 import model.* / utils.*（历史代码只读引用）。"""
    root = (project_root or default_project_root()).resolve()
    text = str(root)
    if text not in sys.path:
        sys.path.insert(0, text)
    return root


def _resolve(value: str, project_root: Path) -> str:
    text = str(value)
    text = text.replace("<PROJECT_ROOT>", str(project_root))
    text = text.replace("<APP_ROOT>", str(APP_ROOT))
    text = os.path.expanduser(text)
    path = Path(text)
    if not path.is_absolute():
        path = APP_ROOT / path
    return str(path.resolve())


def load_settings(path: str | os.PathLike | None = None) -> Dict[str, Any]:
    """读取配置，解析占位符/相对路径，校验必填键与 checkpoint 存在性（仅 stat）。"""
    cfg_path = Path(path) if path else (APP_ROOT / "config" / "settings.json")
    using_example = False
    if not cfg_path.exists():
        cfg_path = APP_ROOT / "config" / "settings.example.json"
        using_example = True
    with open(cfg_path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)

    missing = [key for key in REQUIRED_KEYS if key not in raw]
    if missing:
        raise ValueError(f"配置缺少必填项: {missing}（来源 {cfg_path}）")

    project_root = default_project_root()
    cfg = copy.deepcopy(raw)
    for key in ("checkpoint_path", "upload_dir", "result_dir"):
        cfg[key] = _resolve(cfg[key], project_root)
    cfg["_project_root"] = str(project_root)
    cfg["_app_root"] = str(APP_ROOT)
    cfg["_source"] = str(cfg_path)
    cfg["_using_example"] = using_example

    ckpt = Path(cfg["checkpoint_path"])
    if not ckpt.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {ckpt}")

    # 目录存在性只确保上传/结果目录可创建，不在此处写入
    for key in ("upload_dir", "result_dir"):
        Path(cfg[key]).mkdir(parents=True, exist_ok=True)

    return cfg
