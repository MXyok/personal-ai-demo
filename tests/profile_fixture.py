"""画像确定性测试夹具：临时事件库 + 假 VLM + 临时检索/画像库。"""

from __future__ import annotations

import dataclasses
import uuid
from pathlib import Path
from typing import Any

from user_profile.config import ProfileConfig
from user_profile.service import ProfileService
from user_profile.store import ProfileStore
from retrieval.config import RetrievalConfig
from retrieval.source import SourceReader
from tests.retrieval_fixture import CST, build_fixture, make_config


class FakeProfileVLM:
    def __init__(self, *, verdict: str = "supports", label_names: dict[str, str] | None = None,
                 intent_text: str | None = None) -> None:
        self.verdict = verdict
        self.label_names = label_names or {}
        self.intent_text = intent_text
        self.verify_calls = 0
        self.label_calls = 0
        self.intent_calls = 0
        self.frames_per_call: list[int] = []

    def available(self) -> bool:
        return True

    def model_identity(self) -> dict[str, Any]:
        return {"name": "fake-qwen3-vl", "digest": "fake-digest", "details": {"parameter_size": "8B"}}

    def label_concepts(self, clusters: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        self.label_calls += 1
        return {
            item["key"]: {
                "name": self.label_names.get(item["key"], item.get("rule_name") or item["key"]),
                "aliases": [],
                "confidence": "high",
            }
            for item in clusters
        }

    def verify(self, *, assertion_text: str, fact_text: str,
               frames: list[dict[str, Any]]) -> dict[str, Any] | None:
        self.verify_calls += 1
        self.frames_per_call.append(len(frames))
        return {
            "verdict": self.verdict,
            "reason": "fake verification",
            "key_observation": "fake",
            "images": len(frames),
            "used_frame_ids": [frame.get("frame_id") for frame in frames],
        }

    def infer_intent(self, evidence: str) -> dict[str, Any] | None:
        self.intent_calls += 1
        if self.intent_text is None:
            return None
        return {"text": self.intent_text, "alternatives": ["fake alternative"],
                "evidence_note": "fake"}


def make_profile_config(root: Path, db: Path, **overrides: Any) -> RetrievalConfig:
    cfg = make_config(root, db, **overrides)
    cfg.profile = {
        "enabled": True,
        "rules_version": "profile-rules-v1",
        "dedupe_window_minutes": 30,
        "thresholds": {"interest": 3, "preference": 3, "pattern": 3, "intent": 1},
        "verification": {"enabled": True, "max_units": 3, "max_images": 2},
        "vlm": {"cluster_label": True, "intent_inference": True},
        "jobs": {"auto_build": False, "watcher_seconds": 0},
        "answer_prompt": "prompts/retrieval_answer_v2.md",
        "feature_prompt": "prompts/profile_feature_v1.md",
        "intent_prompt": "prompts/profile_intent_v1.md",
        "verify_prompt": "prompts/profile_verify_v2.md",
    }
    return cfg


def event(event_id: str, time: str, summary: str, *, action: str = "查看",
          obj: str = "短视频平台的视频详情页", result: str = "",
          app: str = "抖音", last_seen: str | None = None,
          continues_from: str | None = None, status: str = "closed",
          frames: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "event_id": event_id,
        "summary": summary,
        "app": app,
        "object": obj,
        "status": status,
        "last_seen": last_seen,
        "continues_from": continues_from,
        "frames": frames or [{"time": time, "desc": summary, "ocr": summary}],
        "facts": [{
            "fact_id": f"{event_id}-f1", "subject": "机主", "action": action,
            "object": obj, "result": result, "evidence_index": 0,
        }],
    }


def build_profile(root: Path, events: list[dict[str, Any]], *,
                  vlm: FakeProfileVLM | None = None,
                  cfg: RetrievalConfig | None = None):
    # 每个测试用例独立目录，避免核验缓存/旧版本跨用例污染。
    case_root = Path(root) / f"case-{uuid.uuid4().hex[:10]}"
    case_root.mkdir(parents=True, exist_ok=True)
    db = build_fixture(case_root, events)
    if cfg is None:
        cfg = make_profile_config(case_root, db)
    source = SourceReader(
        cfg.source_db, evidence_root=cfg.source_db.parent / "evidence",
        configured_device_id=cfg.default_device_id, configured_run_id=cfg.source_run_id,
    )
    profile_config = ProfileConfig.load(cfg)
    store = ProfileStore(cfg, profile_config)
    fake = vlm or FakeProfileVLM()
    service = ProfileService(cfg, profile_config, source, store, vlm=fake)
    return cfg, source, store, service, fake


__all__ = ["FakeProfileVLM", "make_profile_config", "event", "build_profile", "CST"]
