"""查询解释、时间范围、混合召回、最近一次与分页快照。

设计要点：

* 相对时间由后端用收到问题时的 ``now`` 解释，保存 timezone/now/实际边界；
* 默认最近 24 小时，刚才 30 分钟，今天按配置时区的本地零点；
* 最近一次不对 Top-K 截断：对范围内所有单元计算词项/实体/语义匹配，再按
  匹配事实的观测时间倒序；模型只用于回答和证据核对，不能改变排序；
* 分页快照绑定同一源版本和候选顺序，索引更新不影响“第二个”的含义。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Iterable
from zoneinfo import ZoneInfo

import numpy as np

from retrieval.config import RetrievalConfig
from retrieval.db import canonical_json, sha256_json
from retrieval.index import RetrievalIndex, map_action, map_result
from retrieval.source import SourceData, SourceReader, SourceSnapshot, parse_iso
from retrieval.tokenize import (
    extract_entities,
    normalize,
    overlap_ratio,
    tokenize_document,
    tokenize_query,
)

_PRESETS = {"24h", "30m", "today", "yesterday", "all", "custom", "7d", "30d"}
_CN_NUM = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_ORDINAL_RE = re.compile(r"第\s*([一二三四五六七八九十]|\d{1,2})\s*(?:个|张|条|篇|次|段)")
_DATE_RE = re.compile(r"(?:(20\d{2})[-/])?(\d{1,2})月(\d{1,2})[日号]")
_ISO_DATE_RE = re.compile(r"(20\d{2})-(\d{1,2})-(\d{1,2})")
_REL_N_RE = re.compile(r"(?:最近|过去|近)\s*(\d{1,3})\s*(分钟|小时|天|日|周)")
_DEVICE_RE = re.compile(r"(?:设备|手机)\s*[:：]?\s*([A-Za-z0-9_\-]+)")
_OVERVIEW_WORDS = (
    "做了什么", "在做什么", "忙什么", "最近关注", "最近都在", "都在看", "主要看",
    "概览", "总结一下", "汇总", "总体", "主要做什么", "最近怎么样", "活动",
    "看了什么", "看了哪些", "做过什么", "干了什么", "关注了什么", "忙了些什么",
    "最近在干什么", "都看了", "都在做什么", "都有什么",
)
_LATEST_WORDS = ("最近一次", "最后一次", "上一次", "上次", "最近那次", "最新一次", "最后一次是")
_FOLLOW_WORDS = ("那篇", "这篇", "那个", "这个", "它", "后来", "然后", "之后", "接着", "继续")
_STOP_FOR_OVERVIEW = {
    "最近", "近期", "我", "都", "在", "做", "了", "什么", "些", "有", "没有", "关注",
    "看", "主要", "概览", "总结", "一下", "怎么样", "活动", "忙", "刚才", "今天",
    "昨天", "小时", "分钟", "天", "周", "月", "内容", "记录",
}


@dataclass
class TimeRange:
    start: str | None
    end: str | None
    start_ts: float | None
    end_ts: float | None
    expression: str
    preset: str
    now: str
    timezone: str

    def public(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "expression": self.expression,
            "preset": self.preset,
            "now": self.now,
            "timezone": self.timezone,
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
        }


@dataclass
class QueryPlan:
    original_question: str
    intent: str
    semantic_query: str
    time: TimeRange
    device_ids: list[str]
    actor_role: str | None = None
    actions: list[str] = field(default_factory=list)
    result_states: list[str] = field(default_factory=list)
    entities: list[dict[str, str]] = field(default_factory=list)
    sort: str = "relevance"
    reference_event_id: str | None = None
    reference_event_version_id: str | None = None
    followup_mode: str = ""
    overview_all: bool = False
    needs_clarification: bool = False
    clarification: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "original_question": self.original_question,
            "intent": self.intent,
            "semantic_query": self.semantic_query,
            "time": self.time.public(),
            "device_ids": self.device_ids,
            "actor_role": self.actor_role,
            "actions": self.actions,
            "result_states": self.result_states,
            "entities": self.entities,
            "sort": self.sort,
            "reference_event_id": self.reference_event_id,
            "reference_event_version_id": self.reference_event_version_id,
            "followup_mode": self.followup_mode,
            "overview_all": self.overview_all,
            "needs_clarification": self.needs_clarification,
            "clarification": self.clarification,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QueryPlan":
        t = data.get("time") or {}
        time_range = TimeRange(
            start=t.get("start"), end=t.get("end"), start_ts=t.get("start_ts"),
            end_ts=t.get("end_ts"), expression=t.get("expression") or "",
            preset=t.get("preset") or "custom", now=t.get("now") or "",
            timezone=t.get("timezone") or "Asia/Shanghai",
        )
        return cls(
            original_question=data.get("original_question") or data.get("semantic_query") or "",
            intent=data.get("intent") or "search",
            semantic_query=data.get("semantic_query") or "",
            time=time_range,
            device_ids=list(data.get("device_ids") or []),
            actor_role=data.get("actor_role"),
            actions=list(data.get("actions") or []),
            result_states=list(data.get("result_states") or []),
            entities=list(data.get("entities") or []),
            sort=data.get("sort") or "relevance",
            reference_event_id=data.get("reference_event_id"),
            reference_event_version_id=data.get("reference_event_version_id"),
            followup_mode=data.get("followup_mode") or "",
            overview_all=bool(data.get("overview_all")),
            needs_clarification=bool(data.get("needs_clarification")),
            clarification=data.get("clarification"),
            notes=list(data.get("notes") or []),
        )


@dataclass
class RetrievalResult:
    plan: QueryPlan
    snapshot: SourceSnapshot
    cards: list[dict[str, Any]]
    total_hits: int
    count_status: str
    ranking: str
    coverage: dict[str, Any]
    units: dict[str, dict[str, Any]] = field(default_factory=dict)
    event_units: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    index_state: dict[str, Any] = field(default_factory=dict)
    reference_card: dict[str, Any] | None = None
    request_id: str | None = None


# ---------------------------------------------------------------------- 时间
def interpret_time(
    question: str,
    *,
    now: datetime,
    config: RetrievalConfig,
    explicit: dict[str, Any] | None = None,
) -> TimeRange:
    tz = now.tzinfo or config.tz
    now = now.astimezone(tz)
    explicit = explicit or {}
    start_raw = explicit.get("start")
    end_raw = explicit.get("end")
    preset = str(explicit.get("preset") or "").strip()
    expression = ""

    def make(start: datetime | None, end: datetime | None, expr: str, preset_name: str) -> TimeRange:
        start = start.astimezone(tz) if start else None
        end = end.astimezone(tz) if end else None
        return TimeRange(
            start=start.isoformat(timespec="seconds") if start else None,
            end=end.isoformat(timespec="seconds") if end else None,
            start_ts=start.timestamp() if start else None,
            end_ts=end.timestamp() if end else None,
            expression=expr,
            preset=preset_name,
            now=now.isoformat(timespec="seconds"),
            timezone=str(tz),
        )

    def parse_dt(value: Any) -> datetime | None:
        if not value:
            return None
        dt = parse_iso(str(value))
        if dt is None:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=tz)
        return dt.astimezone(tz)

    # 1) 显式自定义范围优先。
    start_dt, end_dt = parse_dt(start_raw), parse_dt(end_raw)
    if start_dt or end_dt:
        return make(start_dt, end_dt or now, "自定义范围", "custom")
    if preset and preset != "auto":
        return _preset_range(preset, now, config, make)

    # 2) 自然语言相对时间。
    if "刚才" in question or "刚刚" in question:
        return make(now - timedelta(minutes=config.just_now_minutes), now,
                    f"刚才（最近 {config.just_now_minutes} 分钟）", "30m")
    if "今天" in question or "今日" in question or "今早" in question or "今晚" in question:
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return make(midnight, now, "今天（本地零点至今）", "today")
    if "昨天" in question:
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return make(midnight - timedelta(days=1), midnight, "昨天（本地整日）", "yesterday")
    if "前天" in question:
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return make(midnight - timedelta(days=2), midnight - timedelta(days=1), "前天（本地整日）", "custom")
    if "本周" in question or "这周" in question:
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        monday = midnight - timedelta(days=midnight.weekday())
        return make(monday, now, "本周（本地周一起）", "custom")
    match = _REL_N_RE.search(question)
    if match:
        amount = int(match.group(1))
        unit = match.group(2)
        delta = {
            "分钟": timedelta(minutes=amount), "小时": timedelta(hours=amount),
            "天": timedelta(days=amount), "日": timedelta(days=amount),
            "周": timedelta(weeks=amount),
        }[unit]
        return make(now - delta, now, f"最近 {amount} {unit}", "custom")
    if "这几天" in question or "最近几天" in question:
        return make(now - timedelta(days=7), now, "最近 7 天", "7d")
    date_match = _DATE_RE.search(question) or _ISO_DATE_RE.search(question)
    if date_match:
        groups = date_match.groups()
        if len(groups) == 3:
            if groups[0]:
                year, month, day = int(groups[0]), int(groups[1]), int(groups[2])
            else:
                year, month, day = now.year, int(groups[1]), int(groups[2])
        else:
            year, month, day = now.year, int(groups[0]), int(groups[1])
        try:
            start = datetime(year, month, day, tzinfo=tz)
        except ValueError:
            start = None
        if start is not None:
            if start > now:
                try:
                    start = start.replace(year=year - 1)
                except ValueError:
                    pass
            return make(start, start + timedelta(days=1), f"{start.date()} 本地整日", "custom")

    # 3) 默认最近 24 小时。
    return make(
        now - timedelta(hours=config.default_recent_hours),
        now,
        f"最近 {config.default_recent_hours} 小时（默认）",
        "24h",
    )


def _preset_range(preset: str, now: datetime, config: RetrievalConfig, make) -> TimeRange:
    if preset == "30m":
        return make(now - timedelta(minutes=config.just_now_minutes), now,
                    f"刚才（最近 {config.just_now_minutes} 分钟）", "30m")
    if preset == "today":
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return make(midnight, now, "今天（本地零点至今）", "today")
    if preset == "yesterday":
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return make(midnight - timedelta(days=1), midnight, "昨天（本地整日）", "yesterday")
    if preset in {"all", "全部"}:
        return make(None, now, "全部已有记录", "all")
    if preset == "7d":
        return make(now - timedelta(days=7), now, "最近 7 天", "7d")
    if preset == "30d":
        return make(now - timedelta(days=30), now, "最近 30 天", "30d")
    # 24h / 默认
    return make(now - timedelta(hours=config.default_recent_hours), now,
                f"最近 {config.default_recent_hours} 小时（默认）", "24h")


# ---------------------------------------------------------------------- 计划
def parse_plan(
    question: str,
    *,
    now: datetime,
    config: RetrievalConfig,
    explicit_filters: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> QueryPlan:
    explicit = dict(explicit_filters or {})
    context = context or {}
    text = str(question or "").strip()
    time_range = interpret_time(text, now=now, config=config, explicit=explicit)
    device_ids = [str(item) for item in (explicit.get("device_ids") or []) if item]
    all_devices = bool(explicit.get("all_devices"))
    if "所有设备" in text or "全部设备" in text:
        device_ids = []
        all_devices = True
    if not device_ids and not all_devices:
        if config.default_device_id:
            device_ids = [config.default_device_id]
    device_match = _DEVICE_RE.search(text)
    if device_match:
        device_ids = [device_match.group(1)]

    entities = extract_entities(text)
    actions = _detect_actions(text)
    result_states = _detect_results(text)
    actor_role = _detect_actor(text)
    if actor_role is None and any(item in {"send", "draft_input", "complete"} for item in actions):
        if not any(word in text for word in ("对方", "他", "她", "谁", "发布者", "作者", "别人")):
            # 未明确主体时，发送/草稿/完成默认问机主；避免把对方消息当机主行为。
            actor_role = "self"

    intent = "search"
    sort = "relevance"
    notes: list[str] = []
    reference_event_id = None
    reference_event_version_id = None
    followup_mode = ""
    needs_clarification = False
    clarification = None
    original_question = text
    semantic_query = _clean_question(text)
    last_cards = context.get("last_cards") or []
    selected_event_id = context.get("selected_event_id")
    selected_event_version_id = context.get("selected_event_version_id")

    if any(word in text for word in _LATEST_WORDS):
        intent = "latest_matching"
        sort = "matching_observation_desc"
    elif _looks_overview(text):
        intent = "topic_overview"
        sort = "observation_desc"
    overview_all = intent == "topic_overview" and not _has_topic(text)

    # 指代与澄清：只在确有上一轮卡片时生效。
    ordinal = _ordinal(text)
    follow_hit = any(word in text for word in _FOLLOW_WORDS)
    if ordinal is not None and last_cards:
        index = ordinal - 1
        if 0 <= index < len(last_cards):
            chosen = last_cards[index]
            reference_event_id = chosen.get("event_id")
            reference_event_version_id = chosen.get("event_version_id")
            followup_mode = "open"
            intent = "followup"
            sort = "observation_desc"
        else:
            needs_clarification = True
            intent = "clarification"
            clarification = {
                "reason": f"当前只展示了 {len(last_cards)} 个候选，找不到第 {ordinal} 个",
                "candidates": _clarification_candidates(last_cards),
                "original_question": context.get("last_question") or "",
            }
    elif follow_hit and ("后来" in text or "之后" in text or "然后" in text or "接着" in text or "继续" in text):
        chosen = _choose_reference(last_cards, selected_event_id, text)
        if chosen is not None:
            reference_event_id = chosen.get("event_id")
            reference_event_version_id = chosen.get("event_version_id")
            followup_mode = "after"
            intent = "followup"
            sort = "observation_asc" if "后来" in text or "之后" in text else "observation_desc"
            # 从被引事件之后开始查，保留原问题语境。
            if chosen.get("observed_time") or chosen.get("matched_observed_time") or chosen.get("last_seen"):
                start_dt = parse_iso(
                    chosen.get("observed_time") or chosen.get("matched_observed_time") or chosen.get("last_seen")
                )
                if start_dt is not None:
                    start_dt = start_dt.astimezone(now.tzinfo or config.tz)
                    time_range = TimeRange(
                        start=start_dt.isoformat(timespec="seconds"),
                        end=time_range.end,
                        start_ts=start_dt.timestamp(),
                        end_ts=time_range.end_ts,
                        expression=f"从「{chosen.get('summary') or chosen.get('event_id')}」之后",
                        preset="custom", now=time_range.now, timezone=time_range.timezone,
                    )
            prior_question = context.get("last_question") or ""
            if prior_question:
                original_question = prior_question
                semantic_query = _clean_question(prior_question)
            overview_all = False
        else:
            needs_clarification = True
            intent = "clarification"
            clarification = {
                "reason": "有多条候选都可能指代「那篇/后来」，请选择一条继续",
                "candidates": _clarification_candidates(last_cards),
                "original_question": context.get("last_question") or "",
            }
    elif follow_hit and ("那篇" in text or "这篇" in text or "那个" in text or "这个" in text or "它" in text):
        chosen = _choose_reference(last_cards, selected_event_id, text)
        if chosen is not None:
            reference_event_id = chosen.get("event_id")
            reference_event_version_id = chosen.get("event_version_id")
            followup_mode = "open"
            intent = "followup"
            sort = "observation_desc"
            prior_question = context.get("last_question") or ""
            if prior_question:
                original_question = prior_question
                semantic_query = _clean_question(prior_question)
            overview_all = False
        elif last_cards:
            needs_clarification = True
            intent = "clarification"
            clarification = {
                "reason": "有多条候选都可能指代「那篇/这个」，请选择一条继续",
                "candidates": _clarification_candidates(last_cards),
                "original_question": context.get("last_question") or "",
            }

    if explicit.get("all_time") and time_range.preset != "all":
        time_range = _preset_range("all", now, config, lambda s, e, x, p: TimeRange(
            start=s.isoformat(timespec="seconds") if s else None,
            end=e.isoformat(timespec="seconds") if e else None,
            start_ts=s.timestamp() if s else None, end_ts=e.timestamp() if e else None,
            expression=x, preset=p, now=now.isoformat(timespec="seconds"), timezone=str(now.tzinfo),
        ))

    plan = QueryPlan(
        original_question=question,
        intent=intent,
        semantic_query=semantic_query,
        time=time_range,
        device_ids=device_ids,
        actor_role=actor_role,
        actions=actions,
        result_states=result_states,
        entities=entities,
        sort=sort,
        reference_event_id=reference_event_id,
        reference_event_version_id=reference_event_version_id,
        followup_mode=followup_mode,
        overview_all=overview_all,
        needs_clarification=needs_clarification,
        clarification=clarification,
        notes=notes,
    )
    return plan


def _has_topic(text: str) -> bool:
    cleaned = str(text or "")
    cleaned = re.sub(r"\d+\s*(分钟|小时|天|日|周|个月|月)", " ", cleaned)
    for word in sorted(_OVERVIEW_WORDS, key=len, reverse=True):
        cleaned = cleaned.replace(word, " ")
    for word in sorted(_STOP_FOR_OVERVIEW, key=len, reverse=True):
        cleaned = cleaned.replace(word, " ")
    cleaned = re.sub(r"\b\d+\b", " ", cleaned)
    cleaned = re.sub(r"(最近|近期|过去|这|那|些|一下|大概|都|在|的|了|吗|呢|呀|啊|请|帮我|看看|找找)", " ", cleaned)
    remaining = [term for term in tokenize_query(cleaned) if term not in _STOP_FOR_OVERVIEW]
    return len(remaining) >= 1 and any(len(term) >= 2 for term in remaining)


def _looks_overview(text: str) -> bool:
    if any(word in text for word in _OVERVIEW_WORDS):
        # “最近看了哪些汽车视频”是主题检索，不是全量概览；
        # 只有去掉概览/时间脚手架后没有内容主题时，才按概览处理。
        return not _has_topic(text)
    content = [term for term in tokenize_query(text) if term not in _STOP_FOR_OVERVIEW]
    return not content


def _ordinal(text: str) -> int | None:
    match = _ORDINAL_RE.search(text)
    if not match:
        return None
    value = match.group(1)
    if value.isdigit():
        return int(value)
    return _CN_NUM.get(value)


def _choose_reference(
    last_cards: list[dict[str, Any]], selected_event_id: str | None, question: str = ""
) -> dict[str, Any] | None:
    # 先看问句里是否自带内容词，能唯一指向上一轮某张卡（如“小红书那条”“迈腾那篇”）。
    terms = [
        term for term in tokenize_query(question)
        if term not in {"那篇", "这篇", "那个", "这个", "它", "后来", "然后", "之后", "接着", "继续", "打开", "全部", "截图"}
        and len(term) >= 2
    ]
    if terms and last_cards:
        scored = []
        for card in last_cards:
            text = normalize(str(card.get("summary") or "") + " " + str(card.get("app") or ""))
            score = sum(1 for term in terms if term in text)
            if score:
                scored.append((score, card))
        if scored:
            scored.sort(key=lambda item: item[0], reverse=True)
            if len(scored) == 1 or scored[0][0] > scored[1][0]:
                return scored[0][1]
    if selected_event_id:
        for card in last_cards:
            if card.get("event_id") == selected_event_id:
                return card
    if len(last_cards) == 1:
        return last_cards[0]
    return None


def _clarification_candidates(cards: list[dict[str, Any]], limit: int = 3) -> list[dict[str, Any]]:
    out = []
    for index, card in enumerate(cards[:limit], start=1):
        out.append({
            "rank": index,
            "event_version_id": card.get("event_version_id"),
            "event_id": card.get("event_id"),
            "observed_time": card.get("matched_observed_time") or card.get("last_seen"),
            "summary": card.get("summary"),
            "frames": card.get("matched_frames") or card.get("frames") or [],
        })
    return out


def _detect_actions(text: str) -> list[str]:
    """按短语/否定语境识别动作，避免把“支付计划”“完成页”等名词当动作过滤。"""
    actions: list[str] = []
    checks = [
        ("send", r"(?:发送|发出|发消息|发了一条|发了|发来|回复)"),
        ("draft_input", r"(?:草稿|输入|填写|编辑)"),
        ("complete", r"(?:完成(?!页|情况|度)|支付成功|支付了|完成支付|付款|下单|购买)"),
        ("view", r"(?:查看|浏览|看过|看了|看到)"),
        ("open", r"(?:打开|启动)"),
        ("receive", r"(?:接收|收到)"),
    ]
    for action, pattern in checks:
        if re.search(pattern, text):
            actions.append(action)
    return actions


def _detect_results(text: str) -> list[str]:
    results = []
    if any(word in text for word in ("已发送", "发送成功", "发出去了", "发出去了吗")):
        results.append("sent")
    if any(word in text for word in ("草稿", "没发出去", "未发送", "输入中")):
        results.append("draft")
    if any(word in text for word in ("已完成", "成功完成", "完成了吗")):
        results.append("succeeded")
    return results


def _detect_actor(text: str) -> str | None:
    if re.search(r"(?:我|机主|本人)(?:刚刚|最近|曾经)?(?:发送|发出|发消息|输入|查看|打开|完成|支付|购买)", text):
        return "self"
    if re.search(r"(?:对方|他|她|别人|联系人)(?:发送|发出|说|发来|回复)", text):
        return "counterparty"
    return None


def _clean_question(question: str) -> str:
    text = str(question or "").strip()
    text = re.sub(r"^(请问|帮我|麻烦|我想知道|我想问一下|能不能)\s*", "", text)
    return text or str(question or "")


# ---------------------------------------------------------------------- 检索
class QueryEngine:
    """在固定源快照上执行一次检索，返回可持久化的卡片与覆盖说明。"""

    def __init__(self, config: RetrievalConfig, source: SourceReader, index: RetrievalIndex) -> None:
        self.config = config
        self.source = source
        self.index = index

    def retrieve(
        self,
        plan: QueryPlan,
        *,
        source_data: SourceData | None = None,
        index_sync: dict[str, Any] | None = None,
    ) -> RetrievalResult:
        data = source_data or self.source.load_current(force=True)
        snapshot = data.snapshot
        index_state = self.index.state()
        if plan.needs_clarification:
            return RetrievalResult(
                plan=plan, snapshot=snapshot, cards=[], total_hits=0, count_status="clarification",
                ranking="none",
                coverage=self._coverage(plan, snapshot, index_state, 0, 0, "clarification", []),
                index_state=index_state,
            )
        unit_rows = self.index.units_in_range(plan.time.start_ts, plan.time.end_ts)
        range_ids = {str(row["unit_id"]) for row in unit_rows}
        terms = [term for term in tokenize_query(plan.semantic_query or plan.original_question)
                 if len(term) >= 2 or term.isdigit()]
        if plan.intent in {"topic_overview", "timeline"} and plan.overview_all:
            event_units: dict[str, list[dict[str, Any]]] = {}
            for row in unit_rows:
                item = dict(row)
                item["_score"] = 0.0
                item["_signals"] = {"overlap": 0.0, "dense": None, "entity": False}
                event_units.setdefault(str(item["event_id"]), []).append(item)
            coverage = self._coverage(plan, snapshot, index_state, len(unit_rows), len(event_units),
                                      "directory", terms)
            coverage["notes"].append("概览按范围内全部已确认事件组织，首屏只展示前 N 条，不代表只有这些事件。")
            return self._result_from_event_units(plan, snapshot, event_units, unit_rows, index_state, coverage)
        self.index.ensure_vectors(range_ids)
        lexical_ids = [uid for uid in self.index.lexical_search(terms) if uid in range_ids]
        entity_ids = [uid for uid in self.index.entity_search(plan.entities) if uid in range_ids]
        lexical_anchor = bool(lexical_ids or entity_ids)
        dense_scores: dict[str, float] = {}
        dense_ids: list[str] = []
        semantic_available = False
        if self.index.embedder.available and range_ids:
            try:
                query_vector = self.index.embedder.encode_query(plan.original_question)
                vector_ids, matrix = self.index.load_vectors()
                if len(vector_ids) and query_vector.shape[0] == matrix.shape[1]:
                    semantic_available = True
                    scores = matrix @ query_vector.astype(np.float32)
                    for uid, score in zip(vector_ids, scores):
                        if uid in range_ids:
                            dense_scores[uid] = float(score)
                    dense_ids = [
                        uid for uid, _ in sorted(dense_scores.items(), key=lambda kv: kv[1], reverse=True)
                        if dense_scores[uid] >= self.config.min_semantic_score
                    ]
            except Exception:  # noqa: BLE001 - 语义不可用只退化，不伪造
                semantic_available = False
        unit_map = {str(row["unit_id"]): row for row in unit_rows}
        lexical_rank = {uid: index + 1 for index, uid in enumerate(lexical_ids)}
        entity_rank = {uid: index + 1 for index, uid in enumerate(entity_ids)}
        dense_rank = {uid: index + 1 for index, uid in enumerate(dense_ids)}
        k = self.config.rrf_rank_constant
        must_entities = [
            entity for entity in plan.entities
            if entity.get("kind") in {"quoted", "handle", "model"}
        ]
        scored: dict[str, float] = {}
        passed: dict[str, dict[str, Any]] = {}
        for uid, row in unit_map.items():
            if not _passes_structured_filters(row, plan):
                continue
            overlap = self.index.overlap(uid, terms)
            core_overlap = self.index.overlap(uid, terms, core=True)
            primary_overlap = self.index.overlap(uid, terms, primary=True)
            entity_hit = _entity_hit(row, plan.entities)
            if must_entities and not entity_hit:
                continue
            dense_score = dense_scores.get(uid, -1.0)
            strong_semantic = dense_score >= self.config.strong_semantic_score
            dense_ok = dense_score >= self.config.min_semantic_score
            content_terms = bool(terms)
            if plan.intent in {"topic_overview", "timeline"} and plan.overview_all:
                relevant = True
            elif content_terms and plan.intent in {"latest_matching", "search", "followup"}:
                # 有明确内容词时，必须至少命中一个内容词或强语义；避免只凭“查看”等动作
                # 把无关事件算进“最近一次”。这是全范围扫描后的相关性闸门，不是 Top-K。
                if plan.intent == "latest_matching":
                    # 最近一次宁可判定“未找到”，也不把只有泛化相似度的更晚事件
                    # 冒充匹配行为。内容词需覆盖至少 60%，或语义分数极高。
                    relevant = entity_hit or primary_overlap >= 0.6 or (
                        dense_score >= self.config.latest_semantic_score
                    )
                elif plan.intent == "followup" and plan.followup_mode == "after":
                    # “后来还有相关记录”必须与原主题有内容词重合；纯语义近邻
                    # （如把组会 PPT 当成论文记录）不算“相关的后续”。
                    relevant = entity_hit or primary_overlap >= 0.5
                else:
                    # 有词项/实体锚点时用常规语义阈值；完全没有词项/实体锚点时，
                    # 只有极高语义相似度才允许进入，避免“买房”这类无锚点问题把
                    # 全部行为都当成语义命中。
                    dense_gate = self.config.strong_semantic_score if lexical_anchor else 0.75
                    relevant = entity_hit or overlap >= 0.5 or dense_score >= dense_gate
            else:
                relevant = entity_hit or dense_ok or (uid in lexical_rank)
            if not relevant:
                continue
            rrf = 0.0
            if uid in lexical_rank:
                rrf += 1.0 / (k + lexical_rank[uid])
            if uid in entity_rank:
                rrf += 1.0 / (k + entity_rank[uid]) + 0.01
            if uid in dense_rank:
                rrf += 1.0 / (k + dense_rank[uid])
            if rrf <= 0:
                rrf = 0.0001
            if plan.intent in {"search", "exact"}:
                # 高内容覆盖优先于仅主题相近；精确标题/型号问题尤其需要。
                rrf += 0.05 * overlap + (0.03 if entity_hit else 0.0)
            scored[uid] = rrf
            passed[uid] = {
                "overlap": overlap,
                "dense": dense_scores.get(uid),
                "entity": entity_hit,
                "lexical_rank": lexical_rank.get(uid),
                "dense_rank": dense_rank.get(uid),
            }
        event_units: dict[str, list[dict[str, Any]]] = {}
        for uid, score in scored.items():
            row = dict(unit_map[uid])
            row["_score"] = score
            row["_signals"] = passed[uid]
            event_units.setdefault(str(row["event_id"]), []).append(row)

        event_map = {str(row["event_id"]): row for row in data.event_rows}
        ranking = self._ranking(plan)
        cards: list[dict[str, Any]] = []
        for event_id, units in event_units.items():
            event = event_map.get(event_id)
            if event is None:
                continue
            if plan.intent == "latest_matching":
                units.sort(key=lambda item: (item.get("observed_ts", 0), item.get("seq", 0)), reverse=True)
            else:
                units.sort(key=lambda item: (item.get("_score", 0), item.get("observed_ts", 0)), reverse=True)
            matched = units[:]
            if plan.intent in {"topic_overview", "timeline"} and plan.overview_all:
                matched = sorted(units, key=lambda item: item.get("observed_ts", 0), reverse=True)
            card = self._build_card(data, event, matched, plan, ranking)
            if card is not None:
                cards.append(card)
        if plan.intent == "latest_matching":
            cards.sort(key=lambda card: (card.get("matched_observed_ts") or 0, card.get("seq") or 0), reverse=True)
        elif plan.intent == "followup" and plan.followup_mode == "after":
            cards.sort(key=lambda card: (card.get("matched_observed_ts") or 0, card.get("seq") or 0))
        elif plan.intent in {"topic_overview", "timeline"}:
            cards.sort(key=lambda card: (card.get("last_seen_ts") or card.get("matched_observed_ts") or 0), reverse=True)
        else:
            cards.sort(key=lambda card: (card.get("score") or 0, card.get("matched_observed_ts") or 0), reverse=True)
        if plan.followup_mode == "after" and plan.reference_event_id:
            # “后来”不应把被引事件本身当成之后的新记录；它只作为上下文。
            cards = [card for card in cards if card.get("event_id") != plan.reference_event_id]
        reference_card: dict[str, Any] | None = None
        if plan.reference_event_id:
            reference_card = next(
                (card for card in cards if card.get("event_id") == plan.reference_event_id), None
            )
            if reference_card is None:
                reference_card = self._reference_card(data, plan, ranking)
            if plan.followup_mode == "open" and reference_card is not None:
                cards = [reference_card] + [
                    card for card in cards if card.get("event_id") != plan.reference_event_id
                ]
                reference_card = cards[0]
        if len(cards) > self.config.max_cards:
            cards = cards[: self.config.max_cards]
        total_hits = len(cards)
        count_status = "exact"
        coverage = self._coverage(
            plan, snapshot, index_state, len(unit_rows), len(event_units),
            "hybrid" if semantic_available else "lexical_only", terms,
        )
        if not semantic_available:
            coverage["notes"].append("语义向量不可用，本次只使用词项/实体召回；不能据此断言语义无命中。")
        if plan.intent == "latest_matching" and terms:
            coverage["notes"].append(
                "最近一次先按内容词/语义条件排除不匹配单元，再按匹配事实观测时间倒序；"
                "未使用事件更新时间，也不是 Top-K 中的最新。"
            )
        if plan.reference_event_id:
            coverage["reference_event_id"] = plan.reference_event_id
        return RetrievalResult(
            plan=plan,
            snapshot=snapshot,
            cards=cards,
            total_hits=total_hits,
            count_status=count_status,
            ranking=ranking,
            coverage=coverage,
            units=unit_map,
            event_units=event_units,
            index_state=index_state,
            reference_card=reference_card,
        )

    def _result_from_event_units(
        self, plan: QueryPlan, snapshot: SourceSnapshot,
        event_units: dict[str, list[dict[str, Any]]], unit_rows: list[dict[str, Any]],
        index_state: dict[str, Any], coverage: dict[str, Any],
    ) -> RetrievalResult:
        data = self.source.load_current(force=True)
        event_map = {str(row["event_id"]): row for row in data.event_rows}
        ranking = self._ranking(plan)
        cards: list[dict[str, Any]] = []
        for event_id, units in event_units.items():
            event = event_map.get(event_id)
            if event is None:
                continue
            units = sorted(units, key=lambda item: (item.get("observed_ts", 0), item.get("seq", 0)), reverse=True)
            card = self._build_card(data, event, units, plan, ranking)
            if card is not None:
                cards.append(card)
        cards.sort(key=lambda card: (card.get("last_seen_ts") or card.get("matched_observed_ts") or 0), reverse=True)
        if len(cards) > self.config.max_cards:
            cards = cards[: self.config.max_cards]
        coverage = dict(coverage)
        coverage["matched_events"] = len(cards)
        return RetrievalResult(
            plan=plan, snapshot=data.snapshot, cards=cards, total_hits=len(cards),
            count_status="exact", ranking=ranking, coverage=coverage,
            units={str(row["unit_id"]): row for row in unit_rows},
            event_units=event_units, index_state=index_state,
        )

    def _ranking(self, plan: QueryPlan) -> str:
        if plan.intent == "latest_matching":
            return "匹配事实观测时间倒序（全范围，非 Top-K 最新）"
        if plan.intent == "followup" and plan.followup_mode == "after":
            return "引用事件之后的匹配事实观测时间正序"
        if plan.intent in {"topic_overview", "timeline"}:
            return "事件最后观测时间倒序"
        return "词项+实体+语义 RRF 融合相关度，再按观测时间"

    def _coverage(
        self,
        plan: QueryPlan,
        snapshot: SourceSnapshot,
        index_state: dict[str, Any],
        candidate_units: int,
        matched_events: int,
        mode: str,
        terms: list[str],
    ) -> dict[str, Any]:
        return {
            "retrieval_mode": mode,
            "terms": terms,
            "candidate_units": candidate_units,
            "matched_events": matched_events,
            "effective_filters": {
                "time": plan.time.public(),
                "device_ids": plan.device_ids,
                "actor_role": plan.actor_role,
                "actions": plan.actions,
                "result_states": plan.result_states,
            },
            "source_watermarks": snapshot.public(),
            "index": {
                "unit_count": index_state.get("unit_count"),
                "vector_count": index_state.get("vector_count"),
                "meta": index_state.get("meta"),
                "embedding": index_state.get("embedding"),
                "tokenizer_version": index_state.get("tokenizer_version"),
            },
            "notes": [],
        }

    def _build_card(
        self,
        data: SourceData,
        event: dict[str, Any],
        units: list[dict[str, Any]],
        plan: QueryPlan,
        ranking: str,
    ) -> dict[str, Any] | None:
        event_id = str(event["event_id"])
        facts = data.facts_by_event.get(event_id, [])
        fact_map = {str(fact["fact_id"]): fact for fact in facts}
        matched_fact_ids: list[str] = []
        for unit in units:
            for fid in _json_list(unit.get("fact_ids_json")):
                if fid in fact_map and fid not in matched_fact_ids:
                    matched_fact_ids.append(fid)
        if not matched_fact_ids:
            matched_fact_ids = [str(fact["fact_id"]) for fact in facts[:4]]
        matched_facts = [
            _fact_public(fact_map[fid], data) for fid in matched_fact_ids if fid in fact_map
        ]
        frame_ids: list[str] = []
        for unit in units:
            for fid in _json_list(unit.get("frame_ids_json")):
                if fid in data.frames and fid not in frame_ids:
                    frame_ids.append(fid)
        if not frame_ids:
            frame_ids = data.event_members.get(event_id, [])[:2]
        matched_frames = [self._frame_public(data, fid) for fid in frame_ids[:2] if fid in data.frames]
        all_frames = [self._frame_public(data, fid) for fid in data.event_members.get(event_id, [])]
        pending_frames = [
            self._frame_public(data, fid, pending=True)
            for fid in data.tentative_members.get(event_id, [])
        ]
        chain = _continues_chain(data, event)
        best = units[0] if units else {}
        payload = {
            "event_version_id": "",
            "run_id": data.snapshot.run_id,
            "event_id": event_id,
            "stream_id": data.snapshot.stream_id,
            "snapshot_id": data.snapshot.snapshot_id,
            "source_state_version": data.snapshot.state_version,
            "event": {
                "event_id": event_id,
                "status": event.get("status"),
                "summary": event.get("summary") or "",
                "summary_state": event.get("summary_state") or "",
                "summary_revision": event.get("summary_revision"),
                "first_seen": event.get("first_seen"),
                "last_seen": event.get("last_seen"),
                "start_seq": event.get("start_seq"),
                "end_seq": event.get("end_seq"),
                "continues_from": event.get("continues_from"),
                "subject": _json_obj(event.get("subject_json")),
            },
            "facts": [_fact_public(fact, data) for fact in facts],
            "frames": all_frames,
            "pending_frames": pending_frames,
            "continues_chain": chain["chain"],
            "continues_to": chain["children"],
            "frames_truncated": len(data.event_members.get(event_id, [])) > len(all_frames),
        }
        payload_json = canonical_json(payload)
        event_version_id = "ev-" + hashlib.sha256(
            f"{data.snapshot.run_id}|{event_id}|{payload_json}".encode("utf-8")
        ).hexdigest()[:24]
        payload["event_version_id"] = event_version_id
        subject = payload["event"]["subject"]
        card = {
            "event_version_id": event_version_id,
            "run_id": data.snapshot.run_id,
            "event_id": event_id,
            "stream_id": data.snapshot.stream_id,
            "status": event.get("status"),
            "summary": event.get("summary") or "",
            "summary_state": event.get("summary_state") or "",
            "first_seen": event.get("first_seen"),
            "last_seen": event.get("last_seen"),
            "last_seen_ts": _ts(event.get("last_seen")),
            "matched_observed_time": best.get("observed_time"),
            "matched_observed_ts": best.get("observed_ts"),
            "seq": best.get("seq") or event.get("start_seq"),
            "app": subject.get("app") or "",
            "subject": subject,
            "matched_facts": matched_facts,
            "matched_frames": matched_frames,
            "frame_count": len(all_frames),
            "pending_frame_count": len(pending_frames),
            "verification_status": "unverified",
            "continues_from": event.get("continues_from"),
            "continues_to": chain["children"],
            "chain_length": len(chain["chain"]),
            "score": round(float(best.get("_score") or 0.0), 6),
            "ranking": ranking,
            "query_snapshot_id": None,
            "event_payload": payload,
        }
        return card

    def _reference_card(
        self, data: SourceData, plan: QueryPlan, ranking: str
    ) -> dict[str, Any] | None:
        event = next((row for row in data.event_rows if row["event_id"] == plan.reference_event_id), None)
        if event is None:
            return None
        facts = data.facts_by_event.get(str(event["event_id"]), [])
        frame_ids: list[str] = []
        for fact in facts:
            for fid in _json_list((fact.get("fact") or {}).get("evidence_frame_ids")):
                if fid in data.frames and fid not in frame_ids:
                    frame_ids.append(fid)
        if not frame_ids:
            frame_ids = data.event_members.get(str(event["event_id"]), [])[:1]
        observed = data.frames.get(str(facts[0].get("observed_frame_id"))) if facts else None
        if observed is None and frame_ids:
            observed = data.frames.get(frame_ids[0])
        pseudo = {
            "unit_id": "", "event_id": event["event_id"],
            "fact_ids_json": json.dumps([str(f.get("fact_id")) for f in facts[:4]], ensure_ascii=False),
            "frame_ids_json": json.dumps(frame_ids[:2], ensure_ascii=False),
            "observed_time": observed.get("capture_time") if observed else event.get("first_seen"),
            "observed_ts": _ts(observed.get("capture_time") if observed else event.get("first_seen")),
            "seq": observed.get("seq") if observed else event.get("start_seq"),
            "_score": 1.0,
        }
        return self._build_card(data, event, [pseudo], plan, ranking)

    def _frame_public(self, data: SourceData, frame_id: str, *, pending: bool = False) -> dict[str, Any]:
        frame = data.frames.get(frame_id) or {}
        sha = str(frame.get("sha256") or "")
        evidence_version_id = "evd-" + hashlib.sha256(
            f"{data.snapshot.run_id}|{frame_id}|{sha}".encode("utf-8")
        ).hexdigest()[:24]
        return {
            "evidence_version_id": evidence_version_id,
            "frame_id": frame_id,
            "seq": frame.get("seq"),
            "capture_time": frame.get("capture_time"),
            "capture_utc": frame.get("capture_utc"),
            "sha256": sha,
            "thumb_url": f"/api/media/{evidence_version_id}/thumbnail",
            "image_url": f"/api/media/{evidence_version_id}/image",
            "pending": pending,
            "source_path": frame.get("source_path"),
        }


# ---------------------------------------------------------------------- 工具
def _json_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    try:
        parsed = json.loads(value or "[]")
        return [str(item) for item in parsed] if isinstance(parsed, list) else []
    except (TypeError, ValueError):
        return []


def _json_obj(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(value or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        return {}


def _passes_structured_filters(row: dict[str, Any], plan: QueryPlan) -> bool:
    if plan.actor_role:
        if plan.actor_role == "self" and row.get("actor_role") not in {"self", "unknown"}:
            return False
        if plan.actor_role == "counterparty" and row.get("actor_role") != "counterparty":
            return False
    if plan.actions:
        action = str(row.get("action_norm") or "")
        raw = str(row.get("action") or "")
        if not any(candidate in {action, raw} or candidate in raw for candidate in plan.actions):
            return False
    if plan.result_states:
        result = str(row.get("result_state") or "")
        if result and not any(candidate == result or candidate in result for candidate in plan.result_states):
            return False
    return True


def _entity_hit(row: dict[str, Any], entities: list[dict[str, str]]) -> bool:
    text = normalize(str(row.get("search_text") or ""))
    for entity in entities:
        norm = normalize(entity.get("norm") or entity.get("value") or "")
        if not norm:
            continue
        if norm in text:
            return True
        if norm.startswith("@") and norm[1:] in text:
            return True
        if not norm.startswith("@") and ("@" + norm) in text:
            return True
    return False


def _fact_public(fact: dict[str, Any], data: SourceData) -> dict[str, Any]:
    item = fact.get("fact") or {}
    frame_ids = [str(fid) for fid in item.get("evidence_frame_ids") or [] if fid in data.frames]
    if not frame_ids and fact.get("observed_frame_id") in data.frames:
        frame_ids = [str(fact["observed_frame_id"])]
    observed = data.frames.get(str(fact.get("observed_frame_id") or "")) or {}
    return {
        "fact_id": fact.get("fact_id"),
        "event_id": fact.get("event_id"),
        "status": fact.get("status"),
        "subject": item.get("subject") or "",
        "action": item.get("action") or "",
        "object": item.get("object") or "",
        "result": item.get("result") or "",
        "scope": item.get("scope") or "",
        "op": item.get("op") or "",
        "actor_role": _actor_role(item.get("subject")),
        "action_norm": map_action(item.get("action") or ""),
        "result_state": map_result(item.get("result") or ""),
        "observed_time": observed.get("capture_time"),
        "observed_frame_id": fact.get("observed_frame_id"),
        "frame_ids": frame_ids,
        "frame_count": len(frame_ids),
        "supersedes_fact_id": fact.get("supersedes_fact_id"),
        "created_at": fact.get("created_at"),
    }


def _actor_role(subject: Any) -> str:
    text = str(subject or "")
    if "机主" in text or text in {"我", "本人"}:
        return "self"
    if "发布" in text or "作者" in text:
        return "publisher"
    if "对方" in text:
        return "counterparty"
    return "unknown" if not text else "other"


def _continues_chain(data: SourceData, event: dict[str, Any]) -> dict[str, Any]:
    event_map = {str(row["event_id"]): row for row in data.event_rows}
    chain = []
    current_id = event.get("continues_from")
    seen: set[str] = set()
    while current_id and current_id not in seen and len(chain) < 50:
        seen.add(str(current_id))
        parent = event_map.get(str(current_id))
        if parent is None:
            break
        chain.append({
            "event_id": parent["event_id"], "first_seen": parent["first_seen"],
            "last_seen": parent["last_seen"], "summary": parent["summary"],
        })
        current_id = parent.get("continues_from")
    chain.reverse()
    chain.append({
        "event_id": event["event_id"], "first_seen": event["first_seen"],
        "last_seen": event["last_seen"], "summary": event["summary"],
    })
    children = []
    frontier = [str(event["event_id"])]
    for _ in range(20):
        next_frontier = []
        for parent in frontier:
            for child_id in data.event_continues_to.get(parent, []):
                child = event_map.get(child_id)
                if child:
                    children.append({
                        "event_id": child_id, "first_seen": child["first_seen"],
                        "last_seen": child["last_seen"], "summary": child["summary"],
                    })
                    next_frontier.append(child_id)
        if not next_frontier:
            break
        frontier = next_frontier
    return {"chain": chain, "children": children}


def _ts(value: Any) -> float:
    dt = parse_iso(value)
    return dt.timestamp() if dt else 0.0


__all__ = [
    "QueryPlan",
    "TimeRange",
    "RetrievalResult",
    "QueryEngine",
    "parse_plan",
    "interpret_time",
]
