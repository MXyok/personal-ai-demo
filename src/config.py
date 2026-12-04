"""配置加载：YAML + 环境变量 + 命令行覆盖。"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as exc:  # pragma: no cover - 环境缺少 PyYAML 时给出明确提示
    raise SystemExit("缺少依赖 PyYAML，请先安装：pip install PyYAML") from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"

_DEFAULTS: dict[str, Any] = {
    "paths": {
        "raw_img": "data/raw_img",
        "ocr_result": "data/ocr_result",
        "vlm_result": "data/vlm_result",
        "manifest": "data/processing_manifest.jsonl",
        "log": "logs/process.log",
        "prompt": "prompts/vlm_knowledge_extraction.md",
    },
    "ocr": {
        "engine": "ppocrv5_http",
        "endpoint": "http://192.168.0.215:11433",
        "scale": 1.0,
        "jpeg_quality": 90,
        "include_polygons": True,
        "max_side": 0,
        "timeout": 120,
        "max_retries": 3,
        "retry_backoff": 2.0,
        "max_concurrency": 4,
    },
    "vlm": {
        "engine": "ollama_qwen3vl",
        "endpoint": "http://192.168.0.215:11434",
        "model": "qwen3-vl-8b-local:latest",
        "scale": 0.5,
        "jpeg_quality": 90,
        "max_side": 0,
        "timeout": 300,
        "max_retries": 3,
        "retry_backoff": 3.0,
        "max_concurrency": 4,
        "temperature": 0.2,
        "top_p": 0.9,
        "repeat_penalty": 1.05,
        "num_predict": 300,
        "num_ctx": 8192,
        "keep_alive": "30m",
    },
    "pipeline": {
        "recursive": True,
        "resume": True,
        "batch_size": 1,
        "save_after_each_image": True,
        "limit": 0,
        "progress": "auto",
    },
    "filter": {
        "reference": "data/截图参考.jpg",
        "threshold": 0.48,
        "action": "delete",              # delete | move | dry-run
        "destination": "data/filtered_lockscreen",
        "scores_csv": "data/ssim_result/ssim_scores.csv",
        "reuse_scores": True,
        "report": "data/filter_report.json",
        "removed_csv": "data/filter_removed.csv",
        "scale": 1.0,
        "jobs": 8,
        "window": 11,
        "sigma": 1.5,
        "color": False,
        "recursive": False,
    },
    "events": {
        # 原型片段回归入口（--event-set/--clip）；正式实现使用下方 store 配置。
        "clips": "data/event_annotations/clips",
        "output": "data/event_results",
        "prompt": "prompts/event_aggregation.md",
        "temperature": 0.0,
        "max_tokens": 640,
        "repair_retries": 2,
        "recent_events": 10,
        # 正式事件聚合。
        "store": "data/event_store/events.sqlite3",
        "evidence_root": "data/event_store/evidence",
        "derived_root": "data/event_store/derived",
        "export_root": "data/event_store/exports",
        "aggregation_prompt": "prompts/event_aggregation_v2.md",
        "summary_prompt": "prompts/event_summary_v2.md",
        "image_scale": 0.5,
        "image_quality": 90,
        "max_images_per_request": 2,
        "pending_changed_threshold": 10,
        "default_timezone": "Asia/Shanghai",
        "context": {
            "core_facts": 12,
            "recent_facts": 8,
            "history_candidates": 5,
            "pending_trajectory": 24,
            "num_ctx": 8192,
            "max_chars": 5000,
            "summary_max_chars": 3500,
        },
        "inference": {
            "max_output_tokens": 1200,
            "temperature": 0.0,
            "transport_retries": 3,
            "format_repair_retries": 2,
            "total_calls_per_step": 6,
            "timeout_seconds": 300,
        },
        "evidence": {"app_adapters": [], "outgoing_bubbles": True},
        "database": {
            "journal_mode": "DELETE",
            "busy_timeout_ms": 5000,
            "lease_seconds": 120,
        },
        "export": {"flush_on_event_close": True, "open_event_batch_frames": 100},
        "summary": {"max_sentences": 3},
    },
    "event_validation": {
        "clips": "data/event_validation/clips",
        "output": "data/event_validation/results",
    },
    "layered": {
        "pirf_window_size": 10,
        "formal_watch": {
            "enabled": False,
            "manifest_dir": "data/live_capture/manifests",
            "input_root": "data/live_capture/live_input",
            "stream_id": "live-default",
            "device_id": "live-default",
            "frames_per_poll": 16,
        },
        "live_ingest": {
            "enabled": False,
            "incoming_dir": "data/live_capture/incoming",
            "filter_lockscreen": True,
            "dedupe_sha256": True,
            "max_upload_mb": 20,
            "sync_wait_timeout_seconds": 0,
        },
    },
    "output": {"language": "zh-CN", "format": "markdown", "comment_footer": True},
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class Settings:
    """项目配置，支持 ``cfg.get("vlm.timeout")`` 这种点号取值。"""

    def __init__(self, data: dict[str, Any], *, root: Path | str = PROJECT_ROOT,
                 source: Path | None = None) -> None:
        self._data = data
        self.root = Path(root).resolve()
        self.source = source

    # ------------------------------------------------------------------ 构造
    @classmethod
    def load(cls, path: str | Path | None = None, *, root: str | Path | None = None) -> "Settings":
        config_path = Path(path).resolve() if path else DEFAULT_CONFIG
        raw: dict[str, Any] = {}
        if config_path.is_file():
            loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
            if not isinstance(loaded, dict):
                raise SystemExit(f"配置文件格式错误（顶层必须是映射）：{config_path}")
            raw = loaded
        elif path is not None:
            raise SystemExit(f"配置文件不存在：{config_path}")
        merged = _deep_merge(_DEFAULTS, raw)
        settings = cls(merged, root=root or PROJECT_ROOT, source=config_path if config_path.is_file() else None)
        settings._apply_env()
        return settings

    def _apply_env(self) -> None:
        for section in ("ocr", "vlm"):
            env_key = self.get(f"{section}.endpoint_env")
            if env_key and os.environ.get(env_key):
                self._data[section]["endpoint"] = os.environ[env_key]
        model_env = self.get("vlm.model_env")
        if model_env and os.environ.get(model_env):
            self._data["vlm"]["model"] = os.environ[model_env]

    # ------------------------------------------------------------------ 访问
    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node = self._data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"配置路径冲突：{dotted}")
        node[parts[-1]] = value

    def section(self, name: str) -> dict[str, Any]:
        value = self.get(name, {})
        return value if isinstance(value, dict) else {}

    def select_event_set(self, name: str) -> None:
        if name == "validation":
            self.set("events.clips", self.get("event_validation.clips", "data/event_validation/clips"))
            self.set("events.output", self.get("event_validation.output", "data/event_validation/results"))
        elif name != "development":
            raise ValueError(f"未知事件片段集：{name}")

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    # ------------------------------------------------------------------ 路径
    def path(self, dotted: str, default: Any = None) -> Path:
        value = self.get(dotted, default)
        if value is None or str(value).strip() == "":
            raise ValueError(f"配置项为空：{dotted}")
        candidate = Path(str(value))
        return candidate if candidate.is_absolute() else (self.root / candidate)

    def __repr__(self) -> str:  # pragma: no cover - 调试辅助
        return f"Settings(root={self.root}, source={self.source})"
