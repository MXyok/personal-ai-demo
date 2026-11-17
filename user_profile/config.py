"""画像配置：读取 ``profile`` 段，复用检索的时间/设备/模型身份。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from retrieval.config import RetrievalConfig


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class ProfileConfig:
    enabled: bool
    root: Path
    rules_version: str
    dedupe_window_minutes: int
    thresholds: dict[str, int]
    verification_enabled: bool
    verify_max_units: int
    verify_max_images: int
    verification_timeout_seconds: float
    cluster_label_enabled: bool
    intent_inference_enabled: bool
    vlm_num_ctx: int
    vlm_num_predict: int
    vlm_temperature: float
    job_poll_seconds: float
    job_max_retries: int
    watcher_seconds: float
    auto_build: bool
    initial_preset: str
    on_demand_max_cards: int
    on_demand_max_images: int
    on_demand_timeout_seconds: float
    answer_prompt_path: Path
    feature_prompt_path: Path
    intent_prompt_path: Path
    verify_prompt_path: Path
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, retrieval: RetrievalConfig) -> "ProfileConfig":
        cfg = dict(retrieval.profile or {})
        root = retrieval.root
        thresholds = {"interest": 3, "preference": 3, "pattern": 3, "intent": 1}
        thresholds.update({str(k): int(v) for k, v in (cfg.get("thresholds") or {}).items()})
        verification = dict(cfg.get("verification") or {})
        vlm = dict(cfg.get("vlm") or {})
        jobs = dict(cfg.get("jobs") or {})
        on_demand = dict(cfg.get("on_demand") or {})

        def path_of(value: str | None, default: str) -> Path:
            path = Path(str(value or default))
            return path if path.is_absolute() else (root / path)

        return cls(
            enabled=_as_bool(cfg.get("enabled"), True),
            root=root,
            rules_version=str(cfg.get("rules_version") or "profile-rules-v1"),
            dedupe_window_minutes=int(cfg.get("dedupe_window_minutes", 30)),
            thresholds=thresholds,
            verification_enabled=_as_bool(verification.get("enabled"), True),
            verify_max_units=int(verification.get("max_units", 3)),
            verify_max_images=min(2, int(verification.get("max_images", 2))),
            verification_timeout_seconds=float(verification.get("timeout_seconds", 120)),
            cluster_label_enabled=_as_bool(vlm.get("cluster_label"), True),
            intent_inference_enabled=_as_bool(vlm.get("intent_inference"), True),
            vlm_num_ctx=int(vlm.get("num_ctx", 8192)),
            vlm_num_predict=int(vlm.get("num_predict", 700)),
            vlm_temperature=float(vlm.get("temperature", 0.0)),
            job_poll_seconds=float(jobs.get("poll_seconds", 2)),
            job_max_retries=int(jobs.get("max_retries", 2)),
            watcher_seconds=float(jobs.get("watcher_seconds", 15)),
            auto_build=_as_bool(jobs.get("auto_build"), True),
            initial_preset=str(jobs.get("initial_preset") or "all"),
            on_demand_max_cards=int(on_demand.get("max_cards", 8)),
            on_demand_max_images=min(2, int(on_demand.get("max_images", 2))),
            on_demand_timeout_seconds=float(on_demand.get("timeout_seconds", 60)),
            answer_prompt_path=path_of(cfg.get("answer_prompt"), "prompts/retrieval_answer_v2.md"),
            feature_prompt_path=path_of(cfg.get("feature_prompt"), "prompts/profile_feature_v1.md"),
            intent_prompt_path=path_of(cfg.get("intent_prompt"), "prompts/profile_intent_v1.md"),
            verify_prompt_path=path_of(cfg.get("verify_prompt"), "prompts/profile_verify_v2.md"),
            raw=cfg,
        )

    @property
    def answer_prompt_version(self) -> str:
        return self.answer_prompt_path.stem

    @property
    def feature_prompt_version(self) -> str:
        return self.feature_prompt_path.stem

    @property
    def intent_prompt_version(self) -> str:
        return self.intent_prompt_path.stem

    @property
    def verify_prompt_version(self) -> str:
        return self.verify_prompt_path.stem

    def public_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "rules_version": self.rules_version,
            "dedupe_window_minutes": self.dedupe_window_minutes,
            "thresholds": dict(self.thresholds),
            "verification": {
                "enabled": self.verification_enabled,
                "max_units": self.verify_max_units,
                "max_images": self.verify_max_images,
            },
            "prompt_versions": {
                "feature": self.feature_prompt_version,
                "intent": self.intent_prompt_version,
                "verify": self.verify_prompt_version,
                "answer": self.answer_prompt_version,
            },
        }


__all__ = ["ProfileConfig"]
