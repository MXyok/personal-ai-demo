"""事件正式实现的确定性测试夹具。"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from src.config import Settings


class ScriptedJudge:
    """按 seq 返回预设动作，并像真实客户端一样调用 verify。"""

    def __init__(self) -> None:
        self.actions: dict[int, str] = {}
        self.starts: dict[int, Callable[[dict[str, Any]], str]] = {}
        self.facts: dict[int, Callable[[dict[str, Any], str], list[dict[str, Any]]]] = {}
        self.continues: dict[int, str] = {}
        self.lookback_action = "same"
        self.lookback_start: Callable[[dict[str, Any]], str] | None = None
        self.summary_override: str = ""
        self.seen: list[int] = []
        self.init_calls = 0
        self.lookback_calls = 0
        self.summary_calls = 0

    def identity(self) -> dict[str, Any]:
        return {"name": "scripted-model", "digest": "scripted-digest", "endpoint": "fake"}

    def ensure_available(self) -> dict[str, Any]:
        return self.identity()

    def effective_config(self) -> dict[str, Any]:
        return {"judge": "scripted", "threshold": 10}

    def prompt_hash(self) -> str:
        return "scripted-prompt"

    def semantic_fingerprint(self, identity: dict[str, Any]) -> str:
        return "scripted-fp-" + str(identity.get("digest"))

    def _default_fact(self, context: dict[str, Any], action: str,
                      scope: str | None = None) -> list[dict[str, Any]]:
        current = context["current"]
        object_name = current.get("description") or f"页面{current['seq']}"
        return [{
            "op": "add", "scope": scope or ("current" if action != "new" else "new"),
            "target_fact_id": "",
            "fact": {"subject": "机主", "action": "查看",
                     "object": object_name[:24], "result": "内容显示"},
            "evidence_frame_ids": [current["frame_id"]],
        }]

    def initialize(self, store, *, run_id, logical_step_key, expected_state_version,
                   images, context, verify=None):
        self.init_calls += 1
        answer = {
            "basis": "首帧可见具体页面内容",
            "previous_app": "", "previous_page": "unknown", "previous_object": "",
            "current_app": "应用A", "current_page": "content",
            "current_object": (context.get("frame", {}).get("description") or "首屏")[:24],
            "content_subject": "", "owner_action": "查看",
            "fact_changes": [{
                "op": "add", "scope": "current", "target_fact_id": "",
                "fact": {"subject": "机主", "action": "查看",
                         "object": (context.get("frame", {}).get("description") or "首屏")[:24],
                         "result": "内容显示"},
                "evidence_frame_ids": [images[0].frame_id],
            }],
            "uncertainty_reason": "", "ocr_query": "",
        }
        if verify:
            verify(answer)
        return {"answer": answer, "call_ids": [], "raw_responses": [], "ocr_used": False,
                "elapsed_s": 0.0}

    def decide(self, store, *, run_id, logical_step_key, expected_state_version,
               images, context, verify=None):
        seq = int(context["current"]["seq"])
        self.seen.append(seq)
        action = self.actions.get(seq, "same")
        if action == "new":
            if seq in self.starts:
                start = self.starts[seq](context)
            else:
                start = context["current"]["frame_id"]
        else:
            start = ""
        scope = "new" if action == "new" else "current"
        factory = self.facts.get(seq)
        changes = factory(context, action) if factory else self._default_fact(
            context, action, scope
        )
        answer = {
            "action": action,
            "basis": "当前界面目标已改变" if action == "new" else (
                "导航画面归属尚不明确" if action == "defer" else "同一对象继续操作"
            ),
            "previous_app": "应用A", "previous_page": "content",
            "previous_object": (context["previous"].get("description") or "")[:24],
            "current_app": "应用A", "current_page": "content",
            "current_object": (context["current"].get("description") or "")[:24],
            "content_subject": "", "owner_action": "查看",
            "new_event_start_frame_id": start,
            "continues_from": self.continues.get(seq, ""),
            "fact_changes": changes if action != "defer" else [],
            "uncertainty_reason": "需确认目标" if action == "defer" else "",
            "ocr_query": "",
        }
        if verify:
            verify(answer)
        return {"answer": answer, "call_ids": [], "raw_responses": [], "ocr_used": False,
                "elapsed_s": 0.0}

    def lookback(self, store, *, run_id, logical_step_key, expected_state_version,
                 images, context, verify=None):
        self.lookback_calls += 1
        action = self.lookback_action
        if action == "new":
            start = (self.lookback_start(context) if self.lookback_start else
                     context["pending"]["trajectory"][0]["frame_id"])
        else:
            start = ""
        answer = {
            "action": action,
            "basis": "回看待定区间仍无法确定目标" if action == "defer" else "回看确认同一目标",
            "previous_app": "应用A", "previous_page": "content",
            "previous_object": "待定起点", "current_app": "应用A",
            "current_page": "content", "current_object": "待定目标",
            "content_subject": "", "owner_action": "查看",
            "new_event_start_frame_id": start, "continues_from": "",
            "fact_changes": [] if action == "defer" else self._default_fact(
                context, action, "current" if action == "same" else "new"
            ),
            "uncertainty_reason": "目标仍不明确" if action == "defer" else "",
            "ocr_query": "",
        }
        if verify:
            verify(answer)
        return {"answer": answer, "call_ids": [], "raw_responses": [], "ocr_used": False,
                "elapsed_s": 0.0}

    def render_summary(self, store, *, run_id, logical_step_key, expected_state_version,
                       images, context, facts, verify=None):
        self.summary_calls += 1
        if self.summary_override:
            text = self.summary_override
        else:
            objects = [f["object"] for f in facts if f.get("object")]
            text = "查看" + ("、".join(dict.fromkeys(objects[-3:])) or "页面") + "。"
        answer = {"summary": text}
        if verify:
            verify(answer)
        return {"answer": answer, "call_ids": [], "raw_responses": [], "ocr_used": False,
                "elapsed_s": 0.0}


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_settings(root: Path, **event_overrides: Any) -> Settings:
    events = {
        "store": str(root / "store/events.sqlite3"),
        "evidence_root": str(root / "store/evidence"),
        "derived_root": str(root / "store/derived"),
        "export_root": str(root / "store/exports"),
        "aggregation_prompt": str(PROJECT_ROOT / "prompts/event_aggregation_v2.md"),
        "summary_prompt": str(PROJECT_ROOT / "prompts/event_summary_v2.md"),
        "default_timezone": "Asia/Shanghai",
        "pending_changed_threshold": 10,
        "database": {"journal_mode": "DELETE", "busy_timeout_ms": 5000, "lease_seconds": 60},
        "context": {"max_chars": 8000, "summary_max_chars": 3500},
        "inference": {"transport_retries": 0, "format_repair_retries": 2,
                      "total_calls_per_step": 6},
    }
    for key, value in event_overrides.items():
        if isinstance(value, dict) and isinstance(events.get(key), dict):
            events[key].update(value)
        else:
            events[key] = value
    return Settings({
        "paths": {
            "ocr_result": str(root / "ocr"),
            "vlm_result": str(root / "desc"),
        },
        "vlm": {"endpoint": "http://fake", "model": "fake-model", "scale": 0.5,
                "jpeg_quality": 90, "num_ctx": 8192, "timeout": 10,
                "retry_backoff": 0.0},
        "events": events,
    }, root=root)


def make_deterministic_data(
    root: Path,
    frames: list[dict[str, Any]],
    *,
    missing_ocr: set[int] | None = None,
    missing_description: set[int] | None = None,
) -> Path:
    """frames 每项：name/capture_time/color/description；返回 manifest 路径。"""
    input_dir = root / "in"
    ocr_dir = root / "ocr"
    desc_dir = root / "desc"
    for directory in (input_dir, ocr_dir, desc_dir):
        directory.mkdir(parents=True, exist_ok=True)
    missing_ocr = missing_ocr or set()
    missing_description = missing_description or set()
    rows = []
    for index, item in enumerate(frames, 1):
        name = item.get("name") or f"shot_{index}.jpg"
        path = input_dir / name
        color = item.get("color") or (index * 17, index * 29 % 255, index * 41 % 255)
        Image.new("RGB", (80, 120), color).save(path)
        description = item.get("description") or f"页面{index}"
        ocr_path = ocr_dir / f"{path.stem}.md"
        desc_path = desc_dir / f"{path.stem}.md"
        if index not in missing_ocr:
            ocr_path.write_text(
                "## Complete OCR Text\n\n" + (item.get("ocr") or f"页面{index} 文字") +
                "\n\n## Text Blocks\n", encoding="utf-8")
        if index not in missing_description:
            desc_path.write_text(description, encoding="utf-8")
        rows.append({
            "source_key": item.get("source_key") or f"src-{index}",
            "capture_time": item.get("capture_time") or
            f"2026-11-10T09:00:{index:02d}+08:00",
            "image": str(path),
            "ocr": str(ocr_path) if index not in missing_ocr else "",
            "description": str(desc_path) if index not in missing_description else "",
        })
    manifest = root / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                        encoding="utf-8")
    return manifest
