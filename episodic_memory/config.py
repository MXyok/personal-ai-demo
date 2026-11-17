"""v2 情景记忆系统配置（多索引 + 多轮检索 + 事件重建）。

配置来源与现有项目一致：``config/config.yaml`` 的 ``episodic`` 段 + 环境变量。
所有相对路径相对项目根目录解析，不依赖当前工作目录。
"""

from __future__ import annotations

import copy
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from src.config import PROJECT_ROOT, Settings

DEFAULTS: dict[str, Any] = {
    "db": "data/episodic/episodic.sqlite3",
    "screenshots_root": "data/raw_img",
    "ocr_root": "data/ocr_result",
    "description_root": "data/vlm_result",
    "device_id": "phone-01",
    "timezone": "Asia/Shanghai",
    "log": "logs/episodic.log",
    "prompts_dir": "prompts/episodic",
    "llm": {
        "base_url": "http://192.168.0.215:11434",
        "api_key": "",
        "model": "qwen3-vl-8b-local:latest",
        "api_style": "ollama",  # ollama | openai
        "timeout": 300,
        "max_retries": 2,
        "backoff": 1.5,
        "keep_alive": "30m",
        "temperature": 0.0,
        "num_ctx": 8192,
        "max_output_tokens": 1800,
        "format_repair_retries": 2,
    },
    "vision": {
        "base_url": "http://192.168.0.215:11434",
        "api_key": "",
        "model": "qwen3-vl-8b-local:latest",
        "api_style": "ollama",  # ollama | openai
        "timeout": 300,
        "max_retries": 2,
        "backoff": 1.5,
        "image_scale": 0.5,
        "image_quality": 90,
        "num_predict": 900,
        "num_ctx": 8192,
        "keep_alive": "30m",
        "temperature": 0.0,
    },
    "embedding": {
        "mode": "local",  # local | http | disabled
        "base_url": "",
        "api_key": "",
        "model": "Qwen/Qwen3-Embedding-0.6B",
        "batch_size": 8,
        "timeout": 60,
    },
    "ingestion": {
        "structure_existing": False,
        "structure_limit": 0,
        "max_ocr_chars": 2000,
    },
    "retrieval": {
        "max_rounds": 5,
        "max_queries_per_round": 8,
        "top_k_per_query": 20,
        "max_total_candidates": 500,
        "max_stalled_rounds": 2,
        "max_repeated_queries": 2,
        "rrf_k": 60,
        "semantic_min_score": 0.25,
        "evidence_prompt_limit": 30,
        "sufficiency_threshold": 0.75,
    },
    "temporal": {
        "expansion_seconds": 15,
        "second_hop": True,
        "second_hop_seconds": 60,
        "second_hop_min_overlap": 0.5,
        "expansion_min_overlap": 0.2,
        "expansion_max_anchors": 20,
        "expansion_max_per_round": 120,
        "expansion_neighbors_per_hit": 6,
        "default_range_hours": 24,
        "window_minutes": 120,
        "max_windows": 8,
        "representatives_per_window": 3,
    },
    "events": {
        "enabled": True,
        "boundary_threshold": 0.42,
        "borderline_low": 0.30,
        "borderline_high": 0.62,
        "weights": {"semantic": 0.35, "entity": 0.3, "activity": 0.15, "temporal": 0.2},
        "temporal_tau_seconds": 180,
        "max_screenshots": 200,
        "max_core_hits": 120,
        "max_expansion_context": 80,
        "persist_min_confidence": 0.7,
        "persist_min_screenshots": 2,
        "related_min_shared_entities": 2,
        "related_min_similarity": 0.5,
        "max_events_for_grouping": 12,
    },
    "evaluation": {
        "output_dir": "data/episodic/reports",
    },
    "web": {
        "host": "0.0.0.0",
        "port": 8770,
    },
}

_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)\}")

ENV_OVERRIDES = {
    "llm.base_url": "LLM_BASE_URL",
    "llm.api_key": "LLM_API_KEY",
    "llm.model": "LLM_MODEL",
    "vision.base_url": "VISION_BASE_URL",
    "vision.api_key": "VISION_API_KEY",
    "vision.model": "VISION_MODEL",
    "embedding.base_url": "EMBEDDING_BASE_URL",
    "embedding.api_key": "EMBEDDING_API_KEY",
    "embedding.model": "EMBEDDING_MODEL",
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _expand_env(value: Any, env: dict[str, str]) -> Any:
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda match: env.get(match.group(1), ""), value)
    if isinstance(value, dict):
        return {key: _expand_env(item, env) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item, env) for item in value]
    return value


@dataclass
class EpisodicConfig:
    """v2 配置视图。"""

    settings: Settings
    data: dict[str, Any]

    # ------------------------------------------------------------------ 构造
    @classmethod
    def load(cls, path: str | Path | None = None) -> "EpisodicConfig":
        settings = Settings.load(path)
        raw = settings.section("episodic")
        merged = _deep_merge(DEFAULTS, raw)
        merged = _expand_env(merged, dict(os.environ))
        for dotted, env_key in ENV_OVERRIDES.items():
            value = os.environ.get(env_key)
            if value:
                cls._set(merged, dotted, value)
        return cls(settings=settings, data=merged)

    @staticmethod
    def _set(data: dict[str, Any], dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node = data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"配置路径冲突：{dotted}")
        node[parts[-1]] = value

    # ------------------------------------------------------------------ 访问
    @property
    def root(self) -> Path:
        return self.settings.root

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(str(self.get("timezone", "Asia/Shanghai")))

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def section(self, name: str) -> dict[str, Any]:
        value = self.get(name)
        return value if isinstance(value, dict) else {}

    def path(self, dotted: str, default: Any = None) -> Path:
        value = self.get(dotted, default)
        if value is None or str(value).strip() == "":
            raise ValueError(f"配置项为空：{dotted}")
        candidate = Path(str(value))
        return candidate if candidate.is_absolute() else (self.root / candidate)

    @property
    def db_path(self) -> Path:
        return self.path("db")

    @property
    def screenshots_root(self) -> Path:
        return self.path("screenshots_root")

    @property
    def ocr_root(self) -> Path:
        return self.path("ocr_root")

    @property
    def description_root(self) -> Path:
        return self.path("description_root")

    @property
    def prompts_dir(self) -> Path:
        return self.path("prompts_dir")

    def public(self) -> dict[str, Any]:
        """可安全写日志/报告的配置摘要（不含 API Key）。"""
        return {
            "db": str(self.db_path),
            "screenshots_root": str(self.screenshots_root),
            "device_id": self.get("device_id"),
            "timezone": self.get("timezone"),
            "llm_model": self.get("llm.model"),
            "llm_base_url": self.get("llm.base_url"),
            "vision_model": self.get("vision.model"),
            "embedding_mode": self.get("embedding.mode"),
            "max_rounds": self.get("retrieval.max_rounds"),
        }


__all__ = ["DEFAULTS", "EpisodicConfig", "PROJECT_ROOT"]
