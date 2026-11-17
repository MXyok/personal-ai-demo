"""检索问答配置读取。

复用项目 ``src.config.Settings``（YAML + 默认值），只新增 ``retrieval`` /
``scheduler`` / ``web`` 段。所有相对路径都相对项目根目录解析，不依赖当前工作目录。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from src.config import PROJECT_ROOT, Settings


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class RetrievalConfig:
    root: Path
    source_db: Path
    source_label: str
    is_acceptance_fixture: bool
    state_db: Path
    thumbnails_dir: Path
    timezone: str
    default_device_id: str | None
    source_run_id: str | None
    default_recent_hours: int
    just_now_minutes: int
    page_size: int
    lexical_top_k: int
    vector_top_k: int
    rrf_rank_constant: int
    min_semantic_score: float
    strong_semantic_score: float
    latest_semantic_score: float
    min_lexical_overlap: float
    max_cards: int
    index_poll_seconds: float
    first_cards_target_seconds: float
    complete_answer_target_seconds: float
    answer_timeout_seconds: float
    embedding: dict[str, Any] = field(default_factory=dict)
    vlm: dict[str, Any] = field(default_factory=dict)
    scheduler: dict[str, Any] = field(default_factory=dict)
    web: dict[str, Any] = field(default_factory=dict)
    profile: dict[str, Any] = field(default_factory=dict)
    raw: Settings | None = None

    # ------------------------------------------------------------------ 构造
    @classmethod
    def load(cls, path: str | Path | None = None) -> "RetrievalConfig":
        settings = Settings.load(path)
        root = settings.root
        cfg = settings.section("retrieval")
        if not cfg:
            raise SystemExit("配置缺少 retrieval 段（见 config/config.yaml）")
        emb = dict(cfg.get("embedding") or {})
        vlm = dict(cfg.get("vlm") or {})
        # 未在 retrieval.vlm 覆盖时沿用上游顶层 vlm 段，避免模型身份分叉。
        top_vlm = settings.section("vlm")
        for key, target in (
            ("model", "model"),
            ("base_url", "endpoint"),
            ("num_ctx", "num_ctx"),
            ("temperature", "temperature"),
            ("image_scale", "scale"),
            ("image_quality", "jpeg_quality"),
        ):
            if not vlm.get(target) and top_vlm.get(key) is not None:
                vlm[target] = top_vlm.get(key)
        return cls(
            root=root,
            source_db=settings.path("retrieval.source_db"),
            source_label=str(cfg.get("source_label") or ""),
            is_acceptance_fixture=_as_bool(cfg.get("is_acceptance_fixture")),
            state_db=settings.path("retrieval.state_db"),
            thumbnails_dir=settings.path("retrieval.thumbnails_dir"),
            timezone=str(cfg.get("timezone") or "Asia/Shanghai"),
            default_device_id=(str(cfg["default_device_id"]) if cfg.get("default_device_id") else None),
            source_run_id=(str(cfg["source_run_id"]) if cfg.get("source_run_id") else None),
            default_recent_hours=int(cfg.get("default_recent_hours", 24)),
            just_now_minutes=int(cfg.get("just_now_minutes", 30)),
            page_size=int(cfg.get("page_size", 10)),
            lexical_top_k=int(cfg.get("lexical_top_k", 1000)),
            vector_top_k=int(cfg.get("vector_top_k", 1000)),
            rrf_rank_constant=int(cfg.get("rrf_rank_constant", 60)),
            min_semantic_score=float(cfg.get("min_semantic_score", 0.30)),
            strong_semantic_score=float(cfg.get("strong_semantic_score", 0.52)),
            latest_semantic_score=float(cfg.get("latest_semantic_score", 0.92)),
            min_lexical_overlap=float(cfg.get("min_lexical_overlap", 0.5)),
            max_cards=int(cfg.get("max_cards", 500)),
            index_poll_seconds=float(cfg.get("index_poll_seconds", 2)),
            first_cards_target_seconds=float(cfg.get("first_cards_target_seconds", 3)),
            complete_answer_target_seconds=float(cfg.get("complete_answer_target_seconds", 15)),
            answer_timeout_seconds=float(cfg.get("answer_timeout_seconds", 60)),
            embedding=emb,
            vlm=vlm,
            scheduler=dict(settings.section("scheduler")),
            web=dict(settings.section("web")),
            profile=dict(settings.section("profile")),
            raw=settings,
        )

    # ------------------------------------------------------------------ 辅助
    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    @property
    def embedding_model_path(self) -> Path:
        value = self.embedding.get("model_path") or "models/Qwen3-Embedding-0.6B"
        path = Path(str(value))
        return path if path.is_absolute() else (self.root / path)

    @property
    def scheduler_url(self) -> str:
        return str(self.web.get("scheduler_url") or "http://127.0.0.1:8766").rstrip("/")

    @property
    def vlm_model(self) -> str:
        return str(self.vlm.get("model") or "qwen3-vl-8b-local:latest")

    @property
    def vlm_endpoint(self) -> str:
        return str(self.vlm.get("base_url") or "http://192.168.0.215:11434").rstrip("/")

    def ensure_dirs(self) -> None:
        self.state_db.parent.mkdir(parents=True, exist_ok=True)
        self.thumbnails_dir.mkdir(parents=True, exist_ok=True)

    def public_dict(self) -> dict[str, Any]:
        """可安全返回给页面的配置摘要（不含完整模型路径以外的敏感信息）。"""
        return {
            "timezone": self.timezone,
            "default_device_id": self.default_device_id,
            "source_run_id": self.source_run_id,
            "default_recent_hours": self.default_recent_hours,
            "just_now_minutes": self.just_now_minutes,
            "page_size": self.page_size,
            "source_db": str(self.source_db),
            "source_label": self.source_label,
            "is_acceptance_fixture": self.is_acceptance_fixture,
            "vlm_model": self.vlm_model,
            "vlm_endpoint": self.vlm_endpoint,
            "embedding_model": self.embedding.get("model", ""),
            "embedding_path": str(self.embedding_model_path),
            "scheduler_url": self.scheduler_url,
        }


__all__ = ["RetrievalConfig", "PROJECT_ROOT"]
