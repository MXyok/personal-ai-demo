"""事件动态重建：连续性分割、边界复核、摘要、层次关系、长期记忆。"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from episodic_memory.api import EmbeddingClient, LLMClient, SchemaError, load_prompt
from episodic_memory.config import EpisodicConfig
from episodic_memory.indexing import IndexManager
from episodic_memory.storage import Repository
from episodic_memory.util import (cosine_scores, format_ts, json_dumps, new_id,
                                  normalize_entity, now_iso, to_epoch, truncate)
from retrieval.tokenize import overlap_ratio, tokenize_document

LOGGER = logging.getLogger("episodic.events")

SUMMARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["title", "summary", "activities", "confidence"],
    "properties": {
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "activities": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
    },
}

BOUNDARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["boundaries"],
    "properties": {
        "boundaries": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["pair", "boundary"],
                "properties": {"pair": {"type": "integer"},
                               "boundary": {"type": "boolean"},
                               "reason": {"type": "string"}},
            },
        },
    },
}

GROUP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["groups"],
    "properties": {
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["title", "summary", "event_ids"],
                "properties": {"title": {"type": "string"},
                               "summary": {"type": "string"},
                               "event_ids": {"type": "array",
                                             "items": {"type": "string"}}},
            },
        },
    },
}


@dataclass
class Segment:
    shots: list[dict[str, Any]]
    scores: list[dict[str, float]] = field(default_factory=list)
    boundary_reasons: list[str] = field(default_factory=list)


class EventSegmenter:
    """基于语义/实体/活动/时间连续性的分割，LLM 只复核歧义边界。"""

    def __init__(self, config: EpisodicConfig, repo: Repository,
                 embedding: EmbeddingClient | None = None,
                 llm: LLMClient | None = None) -> None:
        self.config = config
        self.repo = repo
        self.embedding = embedding
        self.llm = llm
        self.weights = dict(self.config.get("events.weights") or {})
        self._vectors: dict[str, np.ndarray] = {}
        self._prompt = None

    # ------------------------------------------------------------------ 主入口
    def segment(self, shots: Sequence[dict[str, Any]],
                understandings: dict[str, dict[str, Any]]) -> list[Segment]:
        if not shots:
            return []
        vectors = self._embed(shots, understandings)
        scores: list[dict[str, float]] = []
        for index in range(len(shots) - 1):
            scores.append(self._score(shots[index], shots[index + 1],
                                      understandings, vectors))
        threshold = float(self.config.get("events.boundary_threshold") or 0.42)
        low = float(self.config.get("events.borderline_low") or 0.30)
        high = float(self.config.get("events.borderline_high") or 0.62)
        ambiguous = [index for index, item in enumerate(scores) if low <= item["total"] < high]
        verdicts = self._adjudicate(shots, understandings, scores, ambiguous)
        segments: list[Segment] = []
        current = [shots[0]]
        current_scores: list[dict[str, float]] = []
        reasons: list[str] = []
        for index, item in enumerate(scores):
            boundary = item["total"] < threshold
            if index in verdicts:
                boundary = bool(verdicts[index].get("boundary"))
                reasons.append(str(verdicts[index].get("reason") or "LLM 复核"))
            if boundary and current:
                segments.append(Segment(current, current_scores, reasons))
                current = []
                current_scores = []
                reasons = []
            else:
                current_scores.append(item)
            current.append(shots[index + 1])
        if current:
            segments.append(Segment(current, current_scores, reasons))
        return segments

    # ------------------------------------------------------------------ 连续度
    def _embed(self, shots: Sequence[dict[str, Any]],
               understandings: dict[str, dict[str, Any]]) -> dict[str, np.ndarray]:
        if self.embedding is None or not self.embedding.available:
            return {}
        texts = [understandings.get(shot["screenshot_id"], {}).get("content_summary", "")
                 or "（无描述）" for shot in shots]
        try:
            vectors = self.embedding.encode_documents(texts)
        except Exception:  # noqa: BLE001
            LOGGER.exception("事件分割向量编码失败，回退词面相似度")
            return {}
        if vectors is None:
            return {}
        return {shot["screenshot_id"]: np.asarray(vector, dtype="float32")
                for shot, vector in zip(shots, vectors)}

    def _score(self, left: dict[str, Any], right: dict[str, Any],
               understandings: dict[str, dict[str, Any]],
               vectors: dict[str, np.ndarray]) -> dict[str, float]:
        left_u = understandings.get(left["screenshot_id"], {})
        right_u = understandings.get(right["screenshot_id"], {})
        left_text = left_u.get("content_summary", "")
        right_text = right_u.get("content_summary", "")
        if left["screenshot_id"] in vectors and right["screenshot_id"] in vectors:
            semantic = float(cosine_scores(
                np.vstack([vectors[left["screenshot_id"]]]),
                vectors[right["screenshot_id"]])[0])
            semantic = max(0.0, min(1.0, semantic))
        else:
            semantic = overlap_ratio(set(tokenize_document(left_text)),
                                     set(tokenize_document(right_text)))
        left_entities = {normalize_entity(item.get("name", ""))
                         for item in left_u.get("entities") or []}
        right_entities = {normalize_entity(item.get("name", ""))
                          for item in right_u.get("entities") or []}
        left_entities.discard("")
        right_entities.discard("")
        union = left_entities | right_entities
        entity = len(left_entities & right_entities) / len(union) if union else 0.0
        activity = 1.0 if (left_u.get("activity_type")
                           and left_u.get("activity_type") == right_u.get("activity_type")) else (
            0.5 if left_u.get("app_name") and left_u.get("app_name") == right_u.get("app_name") else 0.2)
        gap = max(0.0, float(right["captured_epoch"]) - float(left["captured_epoch"]))
        tau = float(self.config.get("events.temporal_tau_seconds") or 180)
        temporal = math.exp(-gap / tau)
        total = (float(self.weights.get("semantic", 0.35)) * semantic
                 + float(self.weights.get("entity", 0.3)) * entity
                 + float(self.weights.get("activity", 0.15)) * activity
                 + float(self.weights.get("temporal", 0.2)) * temporal)
        return {"semantic": round(semantic, 4), "entity": round(entity, 4),
                "activity": round(activity, 4), "temporal": round(temporal, 4),
                "total": round(total, 4)}

    # ------------------------------------------------------------------ LLM 复核
    def _adjudicate(self, shots: Sequence[dict[str, Any]],
                    understandings: dict[str, dict[str, Any]],
                    scores: list[dict[str, float]],
                    ambiguous: list[int]) -> dict[int, dict[str, Any]]:
        if not ambiguous or self.llm is None:
            return {}
        if self._prompt is None:
            self._prompt = load_prompt(self.config.prompts_dir, "event_boundary.md")
        pairs = ambiguous[:8]
        lines = []
        for pair in pairs:
            left, right = shots[pair], shots[pair + 1]
            left_u = understandings.get(left["screenshot_id"], {})
            right_u = understandings.get(right["screenshot_id"], {})
            lines.append(
                f"[{pair}] {format_ts(left['captured_epoch'], self.config.tz)}"
                f" {left_u.get('app_name') or '未知'} · "
                f"{truncate(left_u.get('content_summary') or '（无描述）', 120)}\n"
                f"    vs {format_ts(right['captured_epoch'], self.config.tz)}"
                f" {right_u.get('app_name') or '未知'} · "
                f"{truncate(right_u.get('content_summary') or '（无描述）', 120)}\n"
                f"    连续性得分：{scores[pair]}"
            )
        prompt = (self._prompt.replace("{{PAIRS}}", "\n\n".join(lines))
                  .replace("{{THRESHOLD}}", str(self.config.get("events.boundary_threshold"))))
        system = ("你是事件边界复核器。根据相邻截图的语义、实体与活动连续性，"
                  "只判断两者是否属于同一事件；只输出 JSON。")
        try:
            raw, _meta = self.llm.complete_json(system, prompt, schema=BOUNDARY_SCHEMA,
                                                stage="event_boundary")
        except SchemaError as exc:
            LOGGER.warning("事件边界复核失败：%s", exc)
            return {}
        verdicts: dict[int, dict[str, Any]] = {}
        for item in raw.get("boundaries") or []:
            try:
                pair = int(item["pair"])
            except (KeyError, TypeError, ValueError):
                continue
            if pair in pairs:
                verdicts[pair] = {"boundary": bool(item.get("boundary")),
                                  "reason": str(item.get("reason") or "")}
        return verdicts


class EventBuilder:
    """把分割结果变成可追溯事件，并维护事件级索引与层次关系。"""

    def __init__(self, config: EpisodicConfig, repo: Repository, index: IndexManager,
                 llm: LLMClient | None, embedding: EmbeddingClient | None = None) -> None:
        self.config = config
        self.repo = repo
        self.index = index
        self.llm = llm
        self.embedding = embedding
        self._summary_prompt = None
        self._group_prompt = None

    # ------------------------------------------------------------------ 构建
    def build(self, *, query_id: str, question: str,
              segments: Sequence[Segment],
              understandings: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for segment in segments:
            if not segment.shots:
                continue
            event = self._make_event(query_id, question, segment, understandings)
            events.append(event)
        self._relate(events)
        self._group(events, query_id)
        self._promote(events)
        for event in events:
            self._index_event(event)
        return events

    def _make_event(self, query_id: str, question: str, segment: Segment,
                    understandings: dict[str, dict[str, Any]]) -> dict[str, Any]:
        shots = segment.shots
        start, end = float(shots[0]["captured_epoch"]), float(shots[-1]["captured_epoch"])
        summary = self._summarize(question, segment, understandings)
        event_id = new_id("e")
        screenshots = []
        for index, shot in enumerate(shots):
            role = "event_start" if index == 0 else ("event_end" if index == len(shots) - 1
                                                     else "evidence")
            screenshots.append((shot["screenshot_id"], role, index))
        entity_map: dict[tuple[str, str], dict[str, str]] = {}
        activities: list[str] = []
        apps: list[str] = []
        for shot in shots:
            item = understandings.get(shot["screenshot_id"], {})
            for entity in item.get("entities") or []:
                norm = normalize_entity(entity.get("name", ""))
                if norm:
                    entity_map.setdefault((norm, entity.get("kind") or "entity"), {
                        "name": entity.get("name") or "", "norm": norm,
                        "kind": entity.get("kind") or "entity"})
            if item.get("activity_type") and item["activity_type"] not in activities:
                activities.append(item["activity_type"])
            if item.get("app_name") and item["app_name"] not in apps:
                apps.append(item["app_name"])
        event = {
            "event_id": event_id,
            "kind": "query",
            "query_id": query_id,
            "title": summary["title"],
            "summary": summary["summary"],
            "start_time": str(shots[0]["captured_at"]),
            "end_time": str(shots[-1]["captured_at"]),
            "start_epoch": start,
            "end_epoch": end,
            "confidence": summary["confidence"],
            "status": "active",
            "model": summary.get("model") or "",
            "meta": {
                "question": question,
                "screenshot_count": len(shots),
                "continuity": segment.scores,
                "boundary_reasons": segment.boundary_reasons,
                "activities": summary.get("activities") or activities,
            },
        }
        self.repo.insert_event(event, screenshots,
                               entities=list(entity_map.values()),
                               activities=summary.get("activities") or activities,
                               apps=apps)
        event["entities"] = list(entity_map.values())
        event["activities"] = summary.get("activities") or activities
        event["apps"] = apps
        event["screenshots"] = [item[0] for item in screenshots]
        return event

    # ------------------------------------------------------------------ 摘要
    def _summarize(self, question: str, segment: Segment,
                   understandings: dict[str, dict[str, Any]]) -> dict[str, Any]:
        shots = segment.shots
        fallback = {
            "title": truncate(understandings.get(shots[0]["screenshot_id"], {})
                              .get("content_summary", "") or "历史活动", 40),
            "summary": "；".join(
                truncate(understandings.get(shot["screenshot_id"], {})
                         .get("content_summary", ""), 80) for shot in shots[:3]),
            "activities": [], "confidence": 0.5, "model": "fallback",
        }
        if self.llm is None:
            return fallback
        if self._summary_prompt is None:
            self._summary_prompt = load_prompt(self.config.prompts_dir, "event_summary.md")
        lines = []
        for shot in shots[:40]:
            item = understandings.get(shot["screenshot_id"], {})
            lines.append(
                f"- {format_ts(shot['captured_epoch'], self.config.tz)}"
                f" · {item.get('app_name') or '未知'}"
                f" · {truncate(item.get('content_summary') or '（无描述）', 140)}"
            )
        prompt = (self._summary_prompt
                  .replace("{{QUESTION}}", question)
                  .replace("{{START}}", format_ts(shots[0]["captured_epoch"], self.config.tz))
                  .replace("{{END}}", format_ts(shots[-1]["captured_epoch"], self.config.tz))
                  .replace("{{EVIDENCE}}", "\n".join(lines)))
        system = ("你是事件摘要生成器。只根据证据截图写 1~3 句中文摘要，"
                  "不得编造未出现的行为与实体；标题不超过 20 字。只输出 JSON。")
        try:
            raw, _meta = self.llm.complete_json(system, prompt, schema=SUMMARY_SCHEMA,
                                                stage="event_summary")
        except SchemaError as exc:
            LOGGER.warning("事件摘要失败：%s", exc)
            fallback["summary"] += f"（摘要失败：{truncate(str(exc), 60)}）"
            return fallback
        try:
            confidence = max(0.0, min(1.0, float(raw.get("confidence") or 0.5)))
        except (TypeError, ValueError):
            confidence = 0.5
        return {"title": truncate(raw.get("title") or fallback["title"], 60),
                "summary": str(raw.get("summary") or fallback["summary"])[:800],
                "activities": [str(item)[:40] for item in (raw.get("activities") or [])][:8],
                "confidence": confidence, "model": self.llm.model}

    # ------------------------------------------------------------------ 关系
    def _relate(self, events: Sequence[dict[str, Any]]) -> None:
        # 时间顺序/重叠关系（BEFORE / AFTER / OVERLAPS）。
        ordered = sorted(events, key=lambda item: item["start_epoch"])
        for left, right in zip(ordered, ordered[1:]):
            if left["event_id"] == right["event_id"]:
                continue
            if left["end_epoch"] < right["start_epoch"]:
                relation = "BEFORE"
            elif (left["start_epoch"] <= right["end_epoch"]
                  and right["start_epoch"] <= left["end_epoch"]):
                relation = "OVERLAPS"
            else:
                continue
            self.repo.add_relation(left["event_id"], right["event_id"], relation, 1.0,
                                   {"auto": True})
        min_shared = int(self.config.get("events.related_min_shared_entities") or 2)
        min_sim = float(self.config.get("events.related_min_similarity") or 0.5)
        for index, left in enumerate(events):
            for right in events[index + 1:]:
                left_entities = {(item["norm"], item["kind"]) for item in left["entities"]}
                right_entities = {(item["norm"], item["kind"]) for item in right["entities"]}
                shared = left_entities & right_entities
                sim = overlap_ratio(set(tokenize_document(left["summary"])),
                                    set(tokenize_document(right["summary"])))
                if len(shared) >= min_shared and sim >= min_sim:
                    relation = "CONTAINS" if (left["start_epoch"] <= right["start_epoch"]
                                             and left["end_epoch"] >= right["end_epoch"]) else "RELATED_TO"
                    self.repo.add_relation(left["event_id"], right["event_id"], relation,
                                           confidence=round(min(1.0, 0.5 + sim / 2), 3),
                                           evidence={"shared_entities": sorted(
                                               [item[0] for item in shared]),
                                               "similarity": round(sim, 3)})
                    left.setdefault("relations", []).append(
                        {"to": right["event_id"], "relation": relation})

    def _group(self, events: Sequence[dict[str, Any]], query_id: str) -> None:
        max_events = int(self.config.get("events.max_events_for_grouping") or 12)
        if self.llm is None or len(events) < 2 or len(events) > max_events:
            return
        if self._group_prompt is None:
            self._group_prompt = load_prompt(self.config.prompts_dir, "event_group.md")
        lines = [f"- {event['event_id']} · {event['title']} · {truncate(event['summary'], 120)}"
                 for event in events]
        prompt = self._group_prompt.replace("{{EVENTS}}", "\n".join(lines))
        system = ("你是事件层次组织器。把属于同一高层目标的事件归组；"
                  "没有把握时不要强行分组。只输出 JSON。")
        try:
            raw, _meta = self.llm.complete_json(system, prompt, schema=GROUP_SCHEMA,
                                                stage="event_group")
        except SchemaError as exc:
            LOGGER.warning("事件分组失败：%s", exc)
            return
        by_id = {event["event_id"]: event for event in events}
        for group in raw.get("groups") or []:
            members = [by_id[item] for item in group.get("event_ids") or [] if item in by_id]
            if len(members) < 2:
                continue
            parent = {
                "event_id": new_id("e"), "kind": "query", "query_id": query_id,
                "title": truncate(group.get("title") or "阶段活动", 60),
                "summary": str(group.get("summary") or "")[:800],
                "start_time": min((item["start_time"] for item in members)),
                "end_time": max((item["end_time"] for item in members)),
                "start_epoch": min(item["start_epoch"] for item in members),
                "end_epoch": max(item["end_epoch"] for item in members),
                "confidence": 0.7, "status": "active", "model": self.llm.model,
                "meta": {"group": True, "children": [item["event_id"] for item in members]},
            }
            screenshots = []
            position = 0
            for member in members:
                for shot in member["screenshots"]:
                    screenshots.append((shot, "child_evidence", position))
                    position += 1
            entities = []
            seen = set()
            for member in members:
                for entity in member["entities"]:
                    if entity["norm"] not in seen:
                        seen.add(entity["norm"])
                        entities.append(entity)
            self.repo.insert_event(parent, screenshots, entities=entities,
                                   activities=[], apps=[])
            for member in members:
                self.repo.conn.execute(
                    "UPDATE events SET parent_event_id=? WHERE event_id=?",
                    (parent["event_id"], member["event_id"]))
                self.repo.add_relation(parent["event_id"], member["event_id"], "CONTAINS",
                                       0.8, {"group": True})
            self.repo.conn.commit()
            events.append({**parent, "entities": entities, "activities": [],
                           "apps": [], "screenshots": [item[0] for item in screenshots]})

    # ------------------------------------------------------------------ 长期记忆
    def _promote(self, events: Sequence[dict[str, Any]]) -> None:
        min_conf = float(self.config.get("events.persist_min_confidence") or 0.7)
        min_shots = int(self.config.get("events.persist_min_screenshots") or 2)
        existing = self.repo.persistent_events()
        for event in events:
            if event.get("parent_event_id") or event.get("meta", {}).get("group"):
                continue
            # “未涉及/未提及”是相关性说明，不是可复用的事件记忆，不固化。
            text = f"{event.get('title') or ''} {event.get('summary') or ''}"
            if any(marker in text for marker in ("未涉及", "未提及", "未发现", "没有提到")):
                continue
            if event["confidence"] < min_conf or len(event["screenshots"]) < min_shots:
                continue
            duplicate = None
            for stored in existing:
                same_time = (abs(stored["start_epoch"] - event["start_epoch"]) < 1800)
                similarity = overlap_ratio(set(tokenize_document(stored["title"])),
                                           set(tokenize_document(event["title"])))
                if same_time and similarity >= 0.5:
                    duplicate = stored
                    break
            if duplicate is not None:
                self.repo.add_relation(event["event_id"], duplicate["event_id"],
                                       "RELATED_TO", event["confidence"],
                                       {"dedupe": True})
                continue
            persistent = {**event, "event_id": new_id("e"), "kind": "persistent",
                          "query_id": None,
                          "meta": {**event.get("meta", {}), "promoted_from": event["event_id"]}}
            self.repo.insert_event(
                persistent,
                [(shot, "evidence", index) for index, shot in enumerate(event["screenshots"])],
                entities=event.get("entities") or [],
                activities=event.get("activities") or [],
                apps=event.get("apps") or [],
            )
            self.repo.add_relation(persistent["event_id"], event["event_id"], "RELATED_TO",
                                   event["confidence"], {"promoted": True})
            self._index_event(persistent)
            existing.append(persistent)
            event["meta"]["persistent_event_id"] = persistent["event_id"]

    # ------------------------------------------------------------------ 索引
    def _index_event(self, event: dict[str, Any]) -> None:
        document = "\n".join([event.get("title") or "", event.get("summary") or "",
                              " ".join(item.get("name", "") for item in
                                       event.get("entities") or []),
                              " ".join(event.get("activities") or []),
                              " ".join(event.get("apps") or [])])
        from retrieval.tokenize import tokenize_document as _tokenize

        self.repo.conn.execute(
            "INSERT INTO event_fts(event_id, text) VALUES(?, ?)", 
            (event["event_id"], " ".join(_tokenize(document))),
        )
        self.repo.conn.commit()
        if self.embedding is not None and self.embedding.available:
            vectors = self.embedding.encode_documents([document])
            if vectors is not None:
                vector = np.asarray(vectors, dtype="float32")[0]
                self.repo.conn.execute(
                    "INSERT OR REPLACE INTO event_vectors(event_id, dim, vector, model,"
                    " identity) VALUES(?, ?, ?, ?, ?)",
                    (event["event_id"], int(vector.shape[0]), vector.tobytes(),
                     str(self.config.get("embedding.model") or ""),
                     self.embedding.identity),
                )
                self.repo.conn.commit()


class EventValidator:
    """事件可追溯性与结构校验。"""

    def __init__(self, repo: Repository) -> None:
        self.repo = repo

    def validate(self, event: dict[str, Any]) -> dict[str, Any]:
        errors: list[str] = []
        warnings: list[str] = []
        shots = self.repo.event_screenshots(event["event_id"])
        if not shots:
            errors.append("事件没有关联截图")
        if not (event.get("title") or "").strip():
            errors.append("事件缺少标题")
        if not (event.get("summary") or "").strip():
            errors.append("事件缺少摘要")
        if not (0.0 <= float(event.get("confidence") or 0.0) <= 1.0):
            errors.append("置信度越界")
        epochs = [to_epoch(item["captured_at"]) for item in shots]
        if epochs and epochs != sorted(epochs):
            errors.append("事件截图未按时间排序")
        if epochs and abs(min(epochs) - float(event["start_epoch"])) > 1:
            warnings.append("事件开始时间与首帧不一致")
        if epochs and abs(max(epochs) - float(event["end_epoch"])) > 1:
            warnings.append("事件结束时间与末帧不一致")
        if len(shots) == 1:
            warnings.append("单帧事件，过程证据不足")
        if event.get("meta", {}).get("continuity") is None:
            warnings.append("缺少连续性得分，无法复核边界")
        return {"ok": not errors, "errors": errors, "warnings": warnings,
                "screenshot_count": len(shots)}


class EventMemory:
    """长期事件记忆：检索已固化事件与关系。"""

    def __init__(self, repo: Repository, index: IndexManager) -> None:
        self.repo = repo
        self.index = index

    def search(self, query: str, *, top_k: int = 10) -> list[dict[str, Any]]:
        results = self.index.search_events(query, top_k=top_k, kind="persistent")
        events = []
        for item in results:
            event = self.repo.get_event(item["event_id"])
            if event and event["kind"] == "persistent":
                event["search_score"] = item["score"]
                events.append(event)
        return events

    def revise(self, event_id: str, *, title: str | None = None,
               summary: str | None = None, confidence: float | None = None,
               reason: str = "") -> dict[str, Any] | None:
        """修订已固化事件：保留旧值到 meta.revisions，并重建事件索引。"""
        event = self.repo.get_event(event_id)
        if event is None:
            return None
        meta = dict(event.get("meta") or {})
        history = list(meta.get("revisions") or [])
        history.append({
            "at": now_iso(), "title": event["title"], "summary": event["summary"],
            "confidence": event["confidence"], "reason": reason,
        })
        meta["revisions"] = history[-20:]
        self.repo.conn.execute(
            "UPDATE events SET title=?, summary=?, confidence=?, meta_json=?, updated_at=?"
            " WHERE event_id=?",
            (title or event["title"], summary or event["summary"],
             float(confidence if confidence is not None else event["confidence"]),
             json_dumps(meta), now_iso(), event_id),
        )
        self.repo.conn.commit()
        self.index.rebuild_events(include_vectors=self.index.embedding is not None)
        return self.repo.get_event(event_id)

    def timeline(self, start: str | None = None, end: str | None = None) -> list[dict[str, Any]]:
        clauses = ["kind='persistent'", "status='active'"]
        params: list[Any] = []
        if start:
            clauses.append("end_epoch >= ?")
            params.append(to_epoch(start))
        if end:
            clauses.append("start_epoch <= ?")
            params.append(to_epoch(end))
        rows = self.repo.conn.execute(
            "SELECT * FROM events WHERE " + " AND ".join(clauses) + " ORDER BY start_epoch",
            params,
        ).fetchall()
        return [self.repo._event_row(row) for row in rows]


__all__ = [
    "BOUNDARY_SCHEMA", "EventBuilder", "EventMemory", "EventSegmenter",
    "EventValidator", "GROUP_SCHEMA", "SUMMARY_SCHEMA", "Segment",
]
