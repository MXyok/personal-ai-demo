"""把只读源快照转换为可审计的观测与事件特征。

观测以 active 事实为最小单位；同一事件的多条事实仍共享事件摘要/截图，支持
计数时按事件或接续链去重（见 :mod:`user_profile.grouping`）。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from user_profile import taxonomy
from user_profile.entry import trace_entry
from user_profile.layout import side_for_text
from user_profile.scope import AnalysisScope
from retrieval.source import SourceData

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Observation:
    run_id: str
    event_id: str
    fact_id: str
    subject: str
    action: str
    object_label: str
    result: str
    observed_time: str
    observed_ts: float
    event_first_seen: str
    event_last_seen: str
    summary: str
    text: str
    app: str
    scene: str
    concepts: list[dict[str, Any]] = field(default_factory=list)
    object_key: str = ""
    chat_partner: str = ""
    creators: list[str] = field(default_factory=list)
    frame_ids: list[str] = field(default_factory=list)
    primary_frame_id: str = ""
    primary_sha256: str = ""
    content_hash: str = ""
    fact_hash: str = ""
    source_key: str = ""
    speaker_side: str = "unknown"
    speaker_evidence: dict[str, Any] = field(default_factory=dict)
    attribution_conflict: bool = False
    source_subject: str = ""
    chain_root: str = ""
    action_kind: str = "other"
    self_authored: bool = False
    disclaimer: bool = False
    completion: bool = False
    abandon: bool = False
    comparison_dimensions: list[str] = field(default_factory=list)
    has_comparison: bool = False
    has_choice: bool = False
    entry: dict[str, Any] | None = None
    intent: dict[str, Any] | None = None

    def public(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "fact_id": self.fact_id,
            "subject": self.subject,
            "action": self.action,
            "object": self.object_label,
            "result": self.result,
            "observed_time": self.observed_time,
            "app": self.app,
            "scene": self.scene,
            "concepts": [item["key"] for item in self.concepts],
            "action_kind": self.action_kind,
            "self_authored": self.self_authored,
            "speaker_side": self.speaker_side,
            "attribution_conflict": self.attribution_conflict,
            "disclaimer": self.disclaimer,
            "completion": self.completion,
            "comparison_dimensions": self.comparison_dimensions,
            "entry": self.entry,
            "intent": self.intent,
        }


def parse_ts(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def event_text(data: SourceData, event: dict[str, Any],
               facts: list[dict[str, Any]]) -> str:
    parts: list[str] = [str(event.get("summary") or "")]
    for fact in facts:
        payload = fact.get("fact") or {}
        parts.append(
            f"{payload.get('subject') or ''}{payload.get('action') or ''}"
            f"{payload.get('object') or ''} {payload.get('result') or ''}"
        )
    # 证据截图 OCR/描述：只取有界长度，避免把整页 UI 噪声当成语义。
    seen: set[str] = set()
    ocr_parts: list[str] = []
    desc_parts: list[str] = []
    for fact in facts:
        for frame_id in fact.get("frame_ids") or data.fact_frame_ids.get(fact["fact_id"], []):
            if frame_id in seen:
                continue
            seen.add(frame_id)
            item = data.evidence_text.get(str(frame_id)) or {}
            if item.get("description"):
                desc_parts.append(str(item["description"])[:300])
            if item.get("ocr"):
                ocr_parts.append(str(item["ocr"])[:1200])
    if desc_parts:
        parts.append("截图描述：" + " ".join(desc_parts[:4]))
    if ocr_parts:
        parts.append("截图文字：" + " ".join(ocr_parts[:5]))
    return "\n".join(part for part in parts if part).strip()


def content_hash(text: str, facts: list[dict[str, Any]], frame_ids: list[str],
                 shas: list[str]) -> str:
    payload = {
        "text": text,
        "facts": [
            {
                "fact_id": fact["fact_id"],
                "status": fact.get("status"),
                "fact": fact.get("fact") or {},
            }
            for fact in sorted(facts, key=lambda item: item["fact_id"])
        ],
        "frames": sorted(frame_ids),
        "shas": sorted(shas),
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def build_observations(data: SourceData, scope: AnalysisScope) -> list[Observation]:
    """按范围/设备过滤 active 事实，生成观测（不写库）。"""
    frames = data.frames
    chain_roots = _chain_roots(data)
    device_ok = (not scope.device_ids) or (data.snapshot.device_id in scope.device_ids) or scope.all_devices
    if not device_ok:
        return []
    observations: list[Observation] = []
    for event in data.event_rows:
        event_id = str(event["event_id"])
        facts = data.facts_by_event.get(event_id) or []
        if not facts:
            continue
        members = data.event_members.get(event_id, [])
        positions = {fid: i for i, fid in enumerate(members)}
        text = event_text(data, event, facts)
        for fact in facts:
            payload = fact.get("fact") or {}
            subject = str(payload.get("subject") or "未知")
            action = str(payload.get("action") or "")
            object_label = str(payload.get("object") or "")
            result = str(payload.get("result") or "")
            frame_ids = list(dict.fromkeys(
                list(fact.get("frame_ids") or []) + data.fact_frame_ids.get(str(fact["fact_id"]), [])
            ))
            frames_meta = [frames.get(fid) or {} for fid in frame_ids]
            primary = (
                frames.get(str(fact.get("observed_frame_id"))) or {}
                if fact.get("observed_frame_id") else (frames_meta[0] if frames_meta else {})
            )
            observed_time = str(primary.get("capture_time") or event.get("first_seen") or "")
            observed_ts = parse_ts(observed_time)
            if observed_ts is None or not scope.contains_ts(observed_ts):
                continue
            concepts = taxonomy.match_interest_concepts(text)
            app = taxonomy.detect_app(text, object_label)
            scene = taxonomy.detect_scene(text, object_label)
            partner = taxonomy.extract_chat_partner(text)
            creators = taxonomy.extract_creators(text)
            action_kind = taxonomy.action_class(action)
            self_authored = action_kind in {"input", "send", "complete"}
            # “帮别人”等否定必须是机主自己的文字/事实，不能从页面按钮或他人评论里取。
            disclaimer = taxonomy.has_disclaimer(" ".join([result, object_label])) or (
                self_authored and taxonomy.has_disclaimer(text)
            )
            source_key = Path(str(primary.get("source_path") or "")).stem
            speaker = {"side": "unknown", "bubble_color": "unknown"}
            chat_like = any(
                word in object_label or word in str(event.get("summary") or "")
                for word in ("聊天", "对话", "客服", "旗舰店", "消息")
            )
            if chat_like and action_kind in {"send", "input", "view"}:
                image_path = (
                    (data.blobs.get(str(primary.get("sha256") or "")) or {}).get("evidence_path")
                    or (PROJECT_ROOT / "data" / "raw_img" / str(primary.get("source_path") or ""))
                )
                probe = result or ("" if "输入框" in object_label else object_label)
                if action_kind == "view" and any(
                    word in object_label for word in ("客服", "聊天页面")
                ):
                    import re as _re
                    match = _re.search(
                        r"(请问[^\n。]{0,60}|跟他合作[^\n。]{0,50})", text
                    )
                    if match:
                        probe = match.group(1)
                if probe:
                    speaker = side_for_text(
                        source_key, probe, image_path=image_path,
                    )
            attribution_conflict = bool(
                subject == "机主" and action_kind == "send"
                and speaker.get("side") == "left"
            )
            if attribution_conflict:
                # 截图显示消息在对方一侧：源事实的“机主发送”不可作为自主动作。
                self_authored = False
            # 完成证据只从机主本人事实/摘要取，不从截图 OCR 里别人的话取；
            # 否则“那我买完了”会被误算成机主完成。
            self_completion_text = " ".join([
                str(event.get("summary") or ""), result, object_label,
            ])
            completion = bool(self_authored) and taxonomy.has_completion(self_completion_text)
            abandon = taxonomy.has_abandon(text)
            dims = taxonomy.comparison_dimensions(text)
            intent = taxonomy.extract_intent_target(
                text, action=action, object_label=object_label, result=result,
                summary=str(event.get("summary") or ""),
                attribution_conflict=attribution_conflict,
                speaker_side=str(speaker.get("side") or "unknown"),
            )
            primary_id = primary.get("frame_id")
            entry = None
            if subject == "机主" and action_kind in {"open", "view"} and primary_id in positions:
                entry = trace_entry(data, members, positions[primary_id], object_label, scope)
            if entry:
                if entry["source"] == "search":
                    title = entry["title"]
                    intent = {
                        "key": "search_read_" + hashlib.sha256(title.encode()).hexdigest()[:20],
                        "label": f"从搜索结果查阅《{title}》", "scene": scene,
                        "goal_hit": True, "entry": entry,
                    }
                    if entry["frame_id"] not in frame_ids:
                        frame_ids.append(entry["frame_id"])
                        frames_meta.append(frames[entry["frame_id"]])
                    abandon = False
                else:
                    intent = None
            elif action_kind in {"open", "view"} and not chat_like:
                # 保留事实自身的显式计划，屏幕内其他人的计划不计入本次动作。
                intent = taxonomy.extract_intent_target(
                    "", action="查看", object_label=object_label, result=result, summary="",
                ) if result else None
            if subject != "机主":
                intent = None
            shas = [str(item.get("sha256") or "") for item in frames_meta if item.get("sha256")]
            obs = Observation(
                run_id=str(event["run_id"]),
                event_id=event_id,
                fact_id=str(fact["fact_id"]),
                subject=subject,
                action=action,
                object_label=object_label,
                result=result,
                observed_time=observed_time,
                observed_ts=observed_ts,
                event_first_seen=str(event.get("first_seen") or ""),
                event_last_seen=str(event.get("last_seen") or ""),
                summary=str(event.get("summary") or ""),
                text=text,
                app=app,
                scene=scene,
                concepts=concepts,
                object_key=taxonomy.object_key(text, object_label, app),
                chat_partner=partner,
                creators=creators,
                frame_ids=frame_ids,
                primary_frame_id=str(primary.get("frame_id") or (frame_ids[0] if frame_ids else "")),
                primary_sha256=str(primary.get("sha256") or (shas[0] if shas else "")),
                content_hash=content_hash(text, facts, frame_ids, shas),
                fact_hash=hashlib.sha256(
                    json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
                ).hexdigest(),
                source_key=source_key,
                speaker_side=str(speaker.get("side") or "unknown"),
                speaker_evidence=speaker,
                attribution_conflict=attribution_conflict,
                source_subject=subject,
                chain_root=chain_roots.get(event_id, event_id),
                action_kind=action_kind,
                self_authored=self_authored,
                disclaimer=disclaimer,
                completion=completion,
                abandon=abandon,
                comparison_dimensions=dims,
                has_comparison=taxonomy.has_comparison(text),
                has_choice=taxonomy.has_choice(text),
                entry=entry,
                intent=intent,
            )
            observations.append(obs)
    observations.sort(key=lambda item: (item.observed_ts, item.event_id, item.fact_id))
    return observations


def _chain_roots(data: SourceData) -> dict[str, str]:
    parent = {
        str(row["event_id"]): str(row["continues_from"])
        for row in data.event_rows if row.get("continues_from")
    }
    cache: dict[str, str] = {}

    def root(event_id: str) -> str:
        if event_id in cache:
            return cache[event_id]
        seen: list[str] = []
        current = event_id
        guard = 0
        while current in parent and guard < 50:
            seen.append(current)
            current = parent[current]
            guard += 1
        for item in seen:
            cache[item] = current
        cache[event_id] = current
        return current

    return {
        str(row["event_id"]): str(row["event_id"]) for row in data.event_rows
    } | {event_id: root(event_id) for event_id in parent}


def event_feature_payload(observation: Observation) -> dict[str, Any]:
    """事件级可缓存特征（不含 fact 级动作/结果）。"""
    return {
        "event_id": observation.event_id,
        "summary": observation.summary,
        "text_hash": hashlib.sha256(observation.text.encode("utf-8")).hexdigest(),
        "content_hash": observation.content_hash,
        "app": observation.app,
        "scene": observation.scene,
        "concepts": observation.concepts,
        "object_key": observation.object_key,
        "chat_partner": observation.chat_partner,
        "creators": observation.creators,
        "disclaimer": observation.disclaimer,
        "comparison_dimensions": observation.comparison_dimensions,
        "has_comparison": observation.has_comparison,
        "has_choice": observation.has_choice,
        "chain_root": observation.chain_root,
        "entry": observation.entry,
        "rules_version": taxonomy.RULES_VERSION,
    }


__all__ = [
    "Observation",
    "build_observations",
    "event_text",
    "event_feature_payload",
    "parse_ts",
    "content_hash",
]
