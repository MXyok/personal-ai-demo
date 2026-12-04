"""编排层：把接入、索引、多轮检索、事件重建与回答串成一条可运行流程。"""

from __future__ import annotations

import html
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

from episodic_memory.api import (ApiError, EmbeddingClient, LLMClient, SchemaError,
                                 VisionClient, load_prompt)
from episodic_memory.config import EpisodicConfig
from episodic_memory.events import (EventBuilder, EventMemory, EventSegmenter,
                                    EventValidator)
from episodic_memory.indexing import IndexManager
from episodic_memory.ingestion import ScreenshotIngestor
from episodic_memory.retrieval import (EvidenceHit, IterativeRetriever, Plan, QuerySpec,
                                       RetrievalOutcome, RoundRecord, parse_time_phrase,
                                       topic_fallback_query)
from episodic_memory.storage import Repository, connect, init_db
from episodic_memory.understanding import UnderstandingService
from episodic_memory.util import (format_ts, iso_at, json_dumps, new_id, now_iso,
                                  to_epoch, truncate, tzinfo)
from retrieval.tokenize import tokenize_document

LOGGER = logging.getLogger("episodic.orchestration")

TEMPORAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["windows", "queries"],
    "properties": {
        "windows": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["window", "activities"],
                "properties": {
                    "window": {"type": "string"},
                    "activities": {"type": "array", "items": {"type": "string"}},
                    "entities": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "queries": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["query"],
                "properties": {"query": {"type": "string"},
                               "indexes": {"type": "array", "items": {"type": "string"}},
                               "purpose": {"type": "string"}},
            },
        },
        "time_gaps": {"type": "array", "items": {"type": "string"}},
    },
}

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["answer", "cited_screenshot_ids"],
    "properties": {
        "answer": {"type": "string"},
        "cited_screenshot_ids": {"type": "array", "items": {"type": "string"}},
        "caveats": {"type": "array", "items": {"type": "string"}},
    },
}


def _is_recent_relative(question: str) -> bool:
    text = question or ""
    if re.search(r"(?:最近|近期|近)\s*[0-9一二两三四五六七八九十]*\s*(?:个?月|天|日|周|星期|年)", text):
        return True
    return "最近" in text or "近期" in text


class TemporalFirstExplorer:
    """无主题问题：先做时间窗口覆盖，再根据发现的活动生成检索 Query。"""

    def __init__(self, config: EpisodicConfig, repo: Repository, index: IndexManager,
                 llm: LLMClient | None) -> None:
        self.config = config
        self.repo = repo
        self.index = index
        self.llm = llm
        self._prompt: str | None = None

    def explore(self, time_range: dict[str, str]) -> dict[str, Any]:
        requested_start = to_epoch(time_range["start"])
        requested_end = to_epoch(time_range["end"])
        if requested_end <= requested_start:
            return {"windows": [], "queries": [], "seed_hits": [],
                    "gaps": ["时间范围为空"], "coverage": {"ratio": 0.0}}
        row = self.repo.conn.execute(
            "SELECT MIN(captured_epoch), MAX(captured_epoch), COUNT(*) FROM screenshots"
            " WHERE captured_epoch BETWEEN ? AND ?",
            (requested_start, requested_end),
        ).fetchone()
        data_min, data_max, data_count = row[0], row[1], int(row[2] or 0)
        fmt = lambda ts: datetime.fromtimestamp(ts, self.config.tz).strftime("%Y-%m-%d %H:%M")
        if data_count == 0 or data_min is None:
            return {
                "windows": [], "queries": [], "seed_hits": [],
                "gaps": [f"请求范围 {fmt(requested_start)}–{fmt(requested_end)} "
                         "没有任何截图数据，不能推断该时段的安排"],
                "coverage": {"ratio": 0.0, "windows": 0, "covered": 0},
                "effective_range": None,
            }
        start = max(requested_start, float(data_min))
        end = min(requested_end, float(data_max))
        gaps: list[str] = []
        if (requested_end - requested_start) - (end - start) > 3600:
            gaps.append(
                f"请求范围 {fmt(requested_start)}–{fmt(requested_end)}，实际只有 "
                f"{fmt(start)}–{fmt(end)} 有截图数据（{data_count} 张）；"
                "以下只按有数据的时段分析，其余时间不能推断为没有活动"
            )
        window_seconds = float(self.config.get("temporal.window_minutes") or 120) * 60
        span = max(1.0, end - start)
        count = max(1, int(span // window_seconds) + 1)
        max_windows = int(self.config.get("temporal.max_windows") or 8)
        if count > max_windows:
            window_seconds = span / max_windows
            count = max_windows
        per_window = int(self.config.get("temporal.representatives_per_window") or 3)
        label_with_date = span > 20 * 3600
        windows: list[dict[str, Any]] = []
        seed_hits: list[EvidenceHit] = []
        lines: list[str] = []
        for index in range(count):
            window_start = start + index * window_seconds
            window_end = min(end, window_start + window_seconds)
            if window_end <= window_start:
                continue
            rows = self.repo.conn.execute(
                "SELECT screenshot_id, captured_epoch FROM screenshots"
                " WHERE captured_epoch BETWEEN ? AND ? ORDER BY captured_epoch",
                (window_start, window_end),
            ).fetchall()
            if label_with_date:
                label = (f"{datetime.fromtimestamp(window_start, self.config.tz).strftime('%m-%d %H:%M')}"
                         f"–{datetime.fromtimestamp(window_end, self.config.tz).strftime('%m-%d %H:%M')}")
            else:
                label = (f"{format_ts(window_start, self.config.tz)[11:16]}"
                         f"–{format_ts(window_end, self.config.tz)[11:16]}")
            reps = self._pick_representatives(rows, per_window)
            windows.append({"window": label, "count": len(rows),
                            "representatives": [item["screenshot_id"] for item in reps]})
            if not rows:
                gaps.append(f"{label} 没有任何截图数据，不能推断该时段无活动")
                lines.append(f"[{index}] {label}：无截图数据")
                continue
            lines.append(f"[{index}] {label}：{len(rows)} 张截图")
            for item in reps:
                shot = self.repo.get_screenshot(item["screenshot_id"])
                understanding = self.repo.get_understanding(item["screenshot_id"]) or {}
                seed_hits.append(EvidenceHit(
                    screenshot_id=item["screenshot_id"], channels={"temporal"},
                    score=0.5, origin="temporal", first_round=0,
                    epoch=float(shot["captured_epoch"]) if shot else window_start,
                ))
                lines.append(
                    f"  - {format_ts(item['captured_epoch'], self.config.tz)[11:19]}"
                    f" {understanding.get('app_name') or '未知'} · "
                    f"{truncate(understanding.get('content_summary') or '（无描述）', 120)}"
                )
        queries = self._analyze(time_range, windows, lines, gaps)
        covered = sum(1 for window in windows if window["count"] > 0)
        return {
            "windows": windows, "queries": queries, "seed_hits": seed_hits, "gaps": gaps,
            "coverage": {"ratio": round(covered / len(windows), 3),
                         "windows": len(windows), "covered": covered},
            "effective_range": {"start": datetime.fromtimestamp(start, self.config.tz).isoformat(timespec="seconds"),
                                "end": datetime.fromtimestamp(end, self.config.tz).isoformat(timespec="seconds")},
            "requested_range": time_range,
        }

    def _pick_representatives(self, rows: Sequence[Any], limit: int) -> list[dict[str, Any]]:
        items = [{"screenshot_id": row["screenshot_id"], "captured_epoch": row["captured_epoch"]}
                 for row in rows]
        if not items:
            return []
        if len(items) <= limit:
            return items
        step = (len(items) - 1) / max(1, limit - 1)
        picks = []
        used = set()
        for index in range(limit):
            position = int(round(index * step))
            if position in used:
                continue
            used.add(position)
            picks.append(items[position])
        return picks

    def _analyze(self, time_range: dict[str, str], windows: list[dict[str, Any]],
                 lines: list[str], gaps: list[str]) -> list[QuerySpec]:
        if self.llm is None or not any(window["count"] for window in windows):
            return []
        if self._prompt is None:
            self._prompt = load_prompt(self.config.prompts_dir, "temporal_overview.md")
        prompt = (self._prompt
                  .replace("{{START}}", time_range["start"])
                  .replace("{{END}}", time_range["end"])
                  .replace("{{WINDOWS}}", "\n".join(lines)))
        system = ("你是时间线分析器。根据各时间窗口的代表性截图描述，概括活动与实体，"
                  "并为遗漏的时段生成补充检索词。只输出 JSON，不得编造未出现的内容。")
        try:
            raw, _meta = self.llm.complete_json(system, prompt, schema=TEMPORAL_SCHEMA,
                                                stage="temporal_overview")
        except SchemaError as exc:
            gaps.append(f"时间线分析失败：{truncate(str(exc), 80)}")
            return []
        for gap in raw.get("time_gaps") or []:
            if gap and gap not in gaps:
                gaps.append(str(gap))
        queries = []
        allowed = {"semantic", "keyword", "entity", "temporal", "app", "activity"}
        for item in raw.get("queries") or []:
            query = str(item.get("query") or "").strip()
            if not query:
                continue
            indexes = [name for name in (item.get("indexes") or []) if name in allowed]
            queries.append(QuerySpec(query=query, indexes=indexes or ["semantic", "keyword"],
                                     purpose=str(item.get("purpose") or "")[:120]))
        return queries[: int(self.config.get("retrieval.max_queries_per_round") or 8)]


@dataclass
class AskResult:
    query_id: str
    question: str
    answer: str
    sufficient: bool
    gaps: list[str]
    events: list[dict[str, Any]]
    rounds: list[RoundRecord]
    hits: list[EvidenceHit]
    elapsed_s: float
    calls: dict[str, Any]
    plan: Plan | None = None
    validation: dict[str, Any] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id, "question": self.question, "answer": self.answer,
            "sufficient": self.sufficient, "gaps": self.gaps,
            "elapsed_s": round(self.elapsed_s, 2), "calls": self.calls,
            "events": self.events, "rounds": [item.public() for item in self.rounds],
            "hits": [item.public() for item in self.hits],
            "plan": self.plan.public() if self.plan else None,
            "validation": self.validation,
        }


class Orchestrator:
    """统一入口背后的服务容器。"""

    def __init__(self, config: EpisodicConfig, *, llm: Any | None = None,
                 vision: Any | None = None, embedding: Any | None = None) -> None:
        self.config = config
        cfg_db = config.db_path
        cfg_db.parent.mkdir(parents=True, exist_ok=True)
        self.conn = connect(cfg_db)
        init_db(self.conn)
        self.repo = Repository(self.conn)
        self.embedding = embedding or EmbeddingClient({
            **config.section("embedding"),
            "project_config": str(config.settings.source or "config/config.yaml"),
        })
        self.llm = llm or LLMClient(config.section("llm"), audit=self._audit)
        if llm is not None and hasattr(self.llm, "audit"):
            self.llm.audit = self._audit
        self.vision = vision or VisionClient(config.section("vision"))
        self.index = IndexManager(self.repo, config, self.embedding)
        self.ingestor = ScreenshotIngestor(self.repo, config)
        self.understanding = UnderstandingService(self.repo, config,
                                                  llm=self.llm, vision=self.vision)
        self.retriever = IterativeRetriever(config, self.repo, self.index, self.llm)
        self.segmenter = EventSegmenter(config, self.repo, self.embedding, self.llm)
        self.builder = EventBuilder(config, self.repo, self.index, self.llm, self.embedding)
        self.validator = EventValidator(self.repo)
        self.memory = EventMemory(self.repo, self.index)
        self.layered = None
        if config.settings.get("layered.enabled") is True and config.settings.section("retrieval"):
            from memory_core.service import LayeredMemory

            self.layered = LayeredMemory(config.settings.source)
        self._answer_prompt: str | None = None
        self._current_query_id = ""

    # ------------------------------------------------------------------ 审计
    def _audit(self, **payload: Any) -> None:
        self.repo.log_call(query_id=self._current_query_id, **payload)

    # ------------------------------------------------------------------ 状态
    def status(self) -> dict[str, Any]:
        return {
            "config": self.config.public(),
            "screenshots": self.ingestor.counts(),
            "index": self.index.stats(),
            "calls": self.repo.call_summary(),
            "db": str(self.config.db_path),
        }

    def ensure_ready(self, *, limit: int = 0, auto_index: bool = True,
                     build_vectors: bool = True) -> dict[str, Any]:
        if self.repo.count_screenshots() == 0:
            self.ingestor.ingest(limit=limit, understanding=self.understanding)
        if auto_index:
            self.index.sync(include_vectors=build_vectors)
        return self.status()

    # ------------------------------------------------------------------ 时间范围
    def _rebase_relative_range(self, plan: Plan, pre_gaps: list[str]) -> None:
        """相对时间（最近/近 N 天）在当前日期无数据时，回退到最近有数据的时段。"""
        if not plan.time_range:
            return
        start = to_epoch(plan.time_range["start"])
        end = to_epoch(plan.time_range["end"])
        count = self.repo.conn.execute(
            "SELECT COUNT(*) FROM screenshots WHERE captured_epoch BETWEEN ? AND ?",
            (start, end),
        ).fetchone()[0]
        if count:
            return
        row = self.repo.conn.execute(
            "SELECT MIN(captured_epoch), MAX(captured_epoch) FROM screenshots"
        ).fetchone()
        if row[0] is None:
            return
        data_min, data_max = float(row[0]), float(row[1])
        duration = max(0.0, end - start)
        new_end = data_max
        new_start = max(data_min, new_end - duration) if duration else new_end
        if new_end <= new_start:
            new_start = max(data_min, new_end - 86400)
        fmt = lambda ts: datetime.fromtimestamp(ts, self.config.tz).strftime("%Y-%m-%d %H:%M")
        pre_gaps.append(
            f"当前日期范围 {fmt(start)}–{fmt(end)} 没有截图数据；"
            f"已回退到最近有数据时段 {fmt(new_start)}–{fmt(new_end)} 分析"
        )
        plan.time_range = {"start": iso_at(new_start, self.config.tz),
                           "end": iso_at(new_end, self.config.tz)}
        plan.reason = (plan.reason + "；相对时间回退").strip("；")

    # ------------------------------------------------------------------ 问答
    def ask(self, question: str, *, max_rounds: int | None = None,
            time_range: dict[str, str] | None = None) -> AskResult:
        started = time.perf_counter()
        query_id = self.repo.create_query(question, query_type="",
                                          time_range=time_range)
        self._current_query_id = query_id
        context = self.layered.context() if self.layered is not None else {}
        if context.get("device_id") != self.config.get("device_id"):
            context = {}
        short = (context.get("short") or {}).get("dominant_short_term_intent") or {}
        entities = short.get("entities") or []
        recent_reference = re.search(r"(?:刚才|刚刚|方才).{0,8}(?:那个|这个|那款|那篇|那家|那条)", question)
        if (time_range is None and recent_reference and len(entities) == 1
                and short.get("confidence", 0) >= 0.7):
            plan = self.retriever.planner.plan(f"{question}（所指对象：{entities[0][:60]}）")
        else:
            plan = self.retriever.planner.plan(question)
        if time_range:
            plan.time_range = time_range
        else:
            # 问题里有明确时间说法（昨天/上午/2026-11-10 等）时，以程序解析为准，
            # 避免模型把“最近数据范围”误当成用户问的时间范围。
            guessed = parse_time_phrase(question, str(self.config.get("timezone")))
            if guessed:
                plan.time_range = guessed
                if plan.query_type == "topic_based":
                    plan.query_type = "temporal_global"
        pre_gaps: list[str] = []
        if plan.time_range and _is_recent_relative(question):
            self._rebase_relative_range(plan, pre_gaps)
        if not plan.queries:
            fallback_query = topic_fallback_query(question)
            if fallback_query is not None:
                plan.queries = [fallback_query]
                plan.query_type = "mixed" if plan.time_range else "topic_based"
        self.repo.update_query_plan(query_id, plan.query_type, plan.time_range,
                                    plan.public())
        seed_hits: list[EvidenceHit] = []
        extra_queries: list[QuerySpec] = []
        if self.config.get("events.reuse_persistent", True):
            try:
                for stored in self.memory.search(question, top_k=3):
                    for row in self.repo.event_screenshots(stored["event_id"]):
                        seed_hits.append(EvidenceHit(
                            screenshot_id=row["screenshot_id"], channels={"event_memory"},
                            score=0.01, origin="event_memory", first_round=0,
                            epoch=to_epoch(row["captured_at"]),
                        ))
            except Exception:  # noqa: BLE001
                LOGGER.exception("长期事件复用失败")
        if (plan.query_type in {"temporal_global", "open_ended", "mixed"}
                and plan.time_range):
            try:
                exploration = TemporalFirstExplorer(self.config, self.repo, self.index,
                                                    self.llm).explore(plan.time_range)
                seed_hits.extend(exploration["seed_hits"])
                extra_queries.extend(exploration["queries"])
                pre_gaps.extend(exploration["gaps"])
                plan.reason = (plan.reason + f"；时间窗口覆盖 "
                               f"{exploration['coverage'].get('ratio')}").strip("；")
            except Exception as exc:  # noqa: BLE001
                LOGGER.exception("时间线探索失败")
                pre_gaps.append(f"时间线探索失败：{truncate(str(exc), 80)}")

        outcome = self.retriever.run(question, query_id=query_id, max_rounds=max_rounds,
                                     plan=plan, seed_hits=seed_hits,
                                     extra_queries=extra_queries)
        merged_gaps: list[str] = []
        seen_gaps: set[str] = set()
        for gap in pre_gaps + outcome.gaps:
            key = str(gap).strip()
            if key and key not in seen_gaps:
                seen_gaps.add(key)
                merged_gaps.append(key)
        outcome.gaps = merged_gaps[:10]

        events = self._reconstruct(query_id, question, outcome, plan)
        answer, caveats = self._answer(question, outcome, events,
                                       preference_text=(context.get("long") or {}).get("text", ""))
        gaps = outcome.gaps + [item for item in caveats if item not in outcome.gaps]
        elapsed = time.perf_counter() - started
        calls = self.repo.call_summary(query_id)
        self.repo.finish_query(query_id, answer=answer, sufficient=outcome.sufficient,
                               gaps=gaps, meta={"stop_reason": outcome.stop_reason,
                                                "rounds": len(outcome.rounds),
                                                "events": len(events)})
        self._current_query_id = ""
        return AskResult(query_id=query_id, question=question, answer=answer,
                         sufficient=outcome.sufficient, gaps=gaps, events=events,
                         rounds=outcome.rounds, hits=outcome.hits, elapsed_s=elapsed,
                         calls=calls, plan=plan)

    # ------------------------------------------------------------------ 事件
    def _reconstruct(self, query_id: str, question: str,
                     outcome: RetrievalOutcome, plan: Plan | None = None
                     ) -> list[dict[str, Any]]:
        if not outcome.hits or not self.config.get("events.enabled", True):
            return []
        max_shots = int(self.config.get("events.max_screenshots") or 200)
        max_core = int(self.config.get("events.max_core_hits") or 120)
        max_context = int(self.config.get("events.max_expansion_context") or 80)
        by_id = {hit.screenshot_id: hit for hit in outcome.hits}
        key_hits = [by_id[sid] for sid in outcome.key_evidence_ids if sid in by_id][:max_core]
        core = key_hits or [hit for hit in outcome.hits
                            if hit.score > 0 and hit.origin != "event_memory"][:max_core]
        # 时间+主题混合问题：事件重建只保留真正含主题词的截图，避免无关活动混入时间线。
        if plan is not None and plan.query_type == "mixed":
            fallback = topic_fallback_query(question)
            topic_terms = set(tokenize_document(fallback.query)) if fallback else set()
            if topic_terms:
                def relevant(hit: EvidenceHit) -> bool:
                    understanding = self.repo.get_understanding(hit.screenshot_id) or {}
                    text = (f"{understanding.get('content_summary') or ''} "
                            f"{str(understanding.get('visible_text') or '')[:600]}")
                    return bool(topic_terms & set(tokenize_document(text)))

                filtered = [hit for hit in core if relevant(hit)]
                if filtered:
                    core = filtered
        core_epochs = [hit.epoch for hit in core]
        context = [
            hit for hit in outcome.hits
            if hit.score <= 0 and any(abs(hit.epoch - epoch) <= 30 for epoch in core_epochs)
        ][:max_context]
        selected = (core + context)[:max_shots]
        shots = []
        understandings: dict[str, dict[str, Any]] = {}
        for hit in selected:
            shot = self.repo.get_screenshot(hit.screenshot_id)
            if shot is None:
                continue
            shot = dict(shot)
            shot["epoch"] = float(shot["captured_epoch"])
            shots.append(shot)
            item = self.repo.get_understanding(hit.screenshot_id)
            if item:
                understandings[hit.screenshot_id] = item
        shots.sort(key=lambda item: item["epoch"])
        segments = self.segmenter.segment(shots, understandings)
        events = self.builder.build(query_id=query_id, question=question,
                                    segments=segments, understandings=understandings)
        validation = {}
        for event in events:
            report = self.validator.validate(event)
            validation[event["event_id"]] = report
        self.index.rebuild_events(include_vectors=self.embedding.available)
        return events

    # ------------------------------------------------------------------ 回答
    def _answer(self, question: str, outcome: RetrievalOutcome,
                events: Sequence[dict[str, Any]], *, preference_text: str = "") -> tuple[str, list[str]]:
        caveats: list[str] = []
        if not outcome.hits:
            return ("没有检索到与问题相关的历史截图。可能原因：时间范围内没有采集数据，"
                    "或截图语义记录未覆盖该主题。"), ["未找到可用证据"]
        if self.llm is None:
            return self._fallback_answer(events, outcome), ["未配置 LLM，使用模板回答"]
        if self._answer_prompt is None:
            self._answer_prompt = load_prompt(self.config.prompts_dir, "answer.md")
        evidence_lines = []
        for hit in outcome.hits[:30]:
            shot = self.repo.get_screenshot(hit.screenshot_id)
            understanding = self.repo.get_understanding(hit.screenshot_id) or {}
            stamp = format_ts(float(shot["captured_epoch"]), self.config.tz) if shot else "?"
            evidence_lines.append(
                f"- [S:{hit.screenshot_id[-6:]}] {stamp} · "
                f"{understanding.get('app_name') or '未知'} · "
                f"{truncate(understanding.get('content_summary') or '（无描述）', 160)}"
            )
        event_lines = []
        for event in events:
            event_lines.append(
                f"- {event['title']}（{format_ts(event['start_epoch'], self.config.tz)} ~ "
                f"{format_ts(event['end_epoch'], self.config.tz)}）："
                f"{truncate(event['summary'], 240)}"
            )
        prompt = (self._answer_prompt
                  .replace("{{QUESTION}}", question)
                  .replace("{{EVENTS}}", "\n".join(event_lines) or "（未重建出事件）")
                  .replace("{{EVIDENCE}}", "\n".join(evidence_lines))
                  .replace("{{GAPS}}", "\n".join(f"- {gap}" for gap in outcome.gaps) or "（无）")
                  .replace("{{SUFFICIENT}}", "是" if outcome.sufficient else "否"))
        if preference_text:
            prompt += "\n用户偏好仅用于选择和表达，仍须引用当前证据：" + preference_text[:800]
        system = ("你是个人情景记忆助手。只根据给出的证据截图与事件回答，"
                  "在句末用 [S:xxxxxx] 标注依据；没有证据的内容不要写。只输出 JSON。")
        try:
            raw, _meta = self.llm.complete_json(system, prompt, schema=ANSWER_SCHEMA,
                                                stage="answer")
        except SchemaError as exc:
            caveats.append(f"回答生成失败，返回时间线：{truncate(str(exc), 80)}")
            return self._fallback_answer(events, outcome), caveats
        answer = str(raw.get("answer") or "").strip()
        if not answer:
            caveats.append("模型返回空回答，返回时间线")
            return self._fallback_answer(events, outcome), caveats
        answer, invalid = self._sanitize_citations(answer, outcome)
        if invalid:
            caveats.append(f"移除了 {invalid} 个无法定位的引用")
        if "[S:" not in answer:
            suffix_map = {hit.screenshot_id[-6:]: hit.screenshot_id for hit in outcome.hits}
            cited = [str(item)[-6:] for item in raw.get("cited_screenshot_ids") or []]
            fallback = [item for item in cited if item in suffix_map][:5]
            if not fallback:
                fallback = [hit.screenshot_id[-6:] for hit in outcome.hits[:3]]
            if fallback:
                answer += " 依据：" + "、".join(f"[S:{item}]" for item in fallback)
        for item in raw.get("caveats") or []:
            if item:
                caveats.append(str(item))
        return answer, caveats

    def _sanitize_citations(self, answer: str, outcome: RetrievalOutcome) -> tuple[str, int]:
        valid = {hit.screenshot_id[-6:]: hit.screenshot_id for hit in outcome.hits}
        import re

        pattern = re.compile(r"\[S:([0-9a-f]{6})\]")
        invalid = 0

        def replace(match: re.Match[str]) -> str:
            nonlocal invalid
            if match.group(1) in valid:
                return match.group(0)
            invalid += 1
            return ""

        return pattern.sub(replace, answer), invalid

    def _fallback_answer(self, events: Sequence[dict[str, Any]],
                         outcome: RetrievalOutcome) -> str:
        if not events:
            return ("检索到部分截图，但未能重建出完整事件。"
                    f"共 {len(outcome.hits)} 条证据；缺失："
                    + "；".join(outcome.gaps[:5] or ["证据不足"]))
        lines = ["按时间线整理如下："]
        for event in events[:8]:
            lines.append(
                f"- {format_ts(event['start_epoch'], self.config.tz)}：{event['title']}。"
                f"{truncate(event['summary'], 160)}"
            )
        if outcome.gaps:
            lines.append("仍缺少：" + "；".join(outcome.gaps[:5]))
        return "\n".join(lines)

    # ------------------------------------------------------------------ 报告
    def write_reports(self, results: Sequence[AskResult], out_dir: str | Path | None = None
                      ) -> dict[str, str]:
        target = Path(out_dir) if out_dir else self.config.path("evaluation.output_dir")
        target.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(tzinfo(self.config.get("timezone"))).strftime("%Y%m%d_%H%M%S")
        from episodic_memory.evaluation import aggregate

        payload = {"generated_at": now_iso(self.config.tz),
                   "config": self.config.public(),
                   "status": self.status(),
                   "metrics": aggregate(results),
                   "results": [item.public() for item in results]}
        json_path = target / f"episodic_report_{stamp}.json"
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        md_path = target / f"episodic_report_{stamp}.md"
        md_path.write_text(self._render_markdown(results), encoding="utf-8")
        html_path = target / f"episodic_report_{stamp}.html"
        html_path.write_text(self._render_html(results, target), encoding="utf-8")
        return {"json": str(json_path), "markdown": str(md_path), "html": str(html_path)}

    def _render_markdown(self, results: Sequence[AskResult]) -> str:
        lines = ["# 情景记忆检索与事件重建报告", "",
                 f"生成时间：{now_iso(self.config.tz)}", "",
                 f"- LLM：`{self.config.get('llm.model')}`",
                 f"- 视觉：`{self.config.get('vision.model')}`",
                 f"- 索引：{json.dumps(self.index.stats(), ensure_ascii=False)}", ""]
        for result in results:
            lines.extend([f"## 问题：{result.question}", "",
                          f"- 回答：{result.answer}", "",
                          f"- 是否充分：{'是' if result.sufficient else '否'}",
                          f"- 耗时：{result.elapsed_s:.1f}s；模型调用：{result.calls}",
                          f"- 缺失：{'；'.join(result.gaps) or '无'}", ""])
            if result.events:
                lines.append("### 重建事件")
                for event in result.events:
                    lines.append(
                        f"- **{event['title']}** "
                        f"（{format_ts(event['start_epoch'], self.config.tz)} ~ "
                        f"{format_ts(event['end_epoch'], self.config.tz)}，"
                        f"置信度 {event['confidence']:.2f}）：{event['summary']}"
                    )
                lines.append("")
            lines.append("### 检索轮次")
            for record in result.rounds:
                lines.append(
                    f"- 第 {record.round_no} 轮：新增 {record.stats.get('new')}，"
                    f"扩展 {record.stats.get('expanded')}，累计 {record.stats.get('total')}；"
                    f"Queries：" + "；".join(item.query for item in record.queries)
                )
            lines.append("")
        return "\n".join(lines)

    def _render_html(self, results: Sequence[AskResult],
                     target: Path | None = None) -> str:
        base_dir = target or self.config.path("evaluation.output_dir")
        cards = []
        for result in results:
            event_html = "".join(
                f"<section class='event'><h3>{html.escape(event['title'])}</h3>"
                f"<p class='time'>{format_ts(event['start_epoch'], self.config.tz)} – "
                f"{format_ts(event['end_epoch'], self.config.tz)}</p>"
                f"<p>{html.escape(event['summary'])}</p></section>"
                for event in result.events
            )
            images = []
            for hit in result.hits[:40]:
                shot = self.repo.get_screenshot(hit.screenshot_id)
                if not shot:
                    continue
                path = Path(shot["image_path"])
                try:
                    rel = os.path.relpath(path, start=base_dir)
                except ValueError:
                    rel = str(path)
                understanding = self.repo.get_understanding(hit.screenshot_id) or {}
                images.append(
                    f"<figure><img loading='lazy' src='{html.escape(rel)}' alt='' />"
                    f"<figcaption>{format_ts(float(shot['captured_epoch']), self.config.tz)}"
                    f" · {html.escape(understanding.get('app_name') or '')}</figcaption></figure>"
                )
            rounds = "".join(
                f"<li>第 {record.round_no} 轮：新增 {record.stats.get('new')} / "
                f"扩展 {record.stats.get('expanded')} / 累计 {record.stats.get('total')}"
                f"<br><small>{html.escape('；'.join(item.query for item in record.queries))}</small></li>"
                for record in result.rounds
            )
            cards.append(
                f"<article class='card'><h2>{html.escape(result.question)}</h2>"
                f"<p class='answer'>{html.escape(result.answer)}</p>"
                f"<p class='meta'>充分：{'是' if result.sufficient else '否'} · "
                f"耗时 {result.elapsed_s:.1f}s · 调用 {result.calls.get('calls')} 次</p>"
                f"<h3>事件重建</h3>{event_html or '<p>未重建出事件</p>'}"
                f"<h3>检索轮次</h3><ol>{rounds}</ol>"
                f"<h3>证据截图</h3><div class='gallery'>{''.join(images)}</div></article>"
            )
        return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>情景记忆报告</title><style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;background:#f5f6f8;color:#1f2329}}
header{{padding:28px 32px;background:#0f172a;color:#fff}}h1{{margin:0 0 6px;font-size:22px}}
main{{max-width:1180px;margin:0 auto;padding:24px}}
.card{{background:#fff;border-radius:14px;padding:22px;margin-bottom:22px;box-shadow:0 1px 3px rgba(0,0,0,.08)}}
.answer{{white-space:pre-wrap;line-height:1.7;font-size:15px}}
.meta{{color:#64748b;font-size:13px}}.time{{color:#64748b;font-size:13px}}
.event{{border-left:3px solid #2563eb;padding-left:12px;margin:10px 0}}
.gallery{{display:grid;grid-template-columns:repeat(auto-fill,minmax(120px,1fr));gap:10px}}
figure{{margin:0}}img{{width:100%;border-radius:8px;background:#e2e8f0}}
figcaption{{font-size:11px;color:#64748b;margin-top:4px}}
</style></head><body><header><h1>情景记忆检索与事件重建</h1>
<p>生成时间 {html.escape(now_iso(self.config.tz))} · 模型 {html.escape(str(self.config.get('llm.model')))}</p>
</header><main>{''.join(cards)}</main></body></html>"""

    def close(self) -> None:
        if self.layered is not None:
            self.layered.close()
        try:
            self.conn.close()
        except Exception:  # noqa: BLE001
            pass


__all__ = ["ANSWER_SCHEMA", "AskResult", "Orchestrator", "TEMPORAL_SCHEMA",
           "TemporalFirstExplorer"]
