"""多轮迭代检索：Query 规划、多索引执行、RRF 融合、时间扩展与停止条件。"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Sequence

from episodic_memory.api import LLMClient, SchemaError, load_prompt
from episodic_memory.config import EpisodicConfig
from episodic_memory.indexing import Hit, IndexManager
from episodic_memory.storage import Repository
from episodic_memory.understanding import _best_activity, _best_app
from episodic_memory.util import format_ts, now_iso, parse_iso, to_epoch, truncate, tzinfo
from retrieval.tokenize import overlap_ratio, tokenize_document, tokenize_query

LOGGER = logging.getLogger("episodic.retrieval")

INDEX_NAMES = ["semantic", "keyword", "entity", "temporal", "app", "activity"]

PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["query_type", "queries", "stop"],
    "properties": {
        "query_type": {"type": "string",
                       "enum": ["topic_based", "temporal_global", "open_ended",
                                "mixed", "entity_based"]},
        "queries": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["query", "indexes"],
                "properties": {
                    "query": {"type": "string"},
                    "indexes": {"type": "array", "items": {"type": "string",
                                                           "enum": INDEX_NAMES}},
                    "purpose": {"type": "string"},
                },
            },
        },
        "time_range": {
            "type": "object", "nullable": True,
            "properties": {"start": {"type": "string"}, "end": {"type": "string"}},
        },
        "stop": {"type": "boolean"},
        "reason": {"type": "string"},
    },
}

ANALYSIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["evidence_summary", "discovered_entities", "information_gaps",
                 "next_queries", "sufficiency"],
    "properties": {
        "evidence_summary": {"type": "string"},
        "discovered_entities": {"type": "array", "items": {"type": "string"}},
        "event_hypotheses": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["description"],
                "properties": {
                    "description": {"type": "string"},
                    "start_time": {"type": "string", "nullable": True},
                    "end_time": {"type": "string", "nullable": True},
                    "confidence": {"type": "number"},
                },
            },
        },
        "information_gaps": {"type": "array", "items": {"type": "string"}},
        "key_evidence": {"type": "array", "items": {"type": "string"}},
        "next_queries": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["query", "indexes"],
                "properties": {
                    "query": {"type": "string"},
                    "indexes": {"type": "array", "items": {"type": "string",
                                                           "enum": INDEX_NAMES}},
                    "purpose": {"type": "string"},
                },
            },
        },
        "sufficiency": {
            "type": "object",
            "required": ["sufficient"],
            "properties": {
                "sufficient": {"type": "boolean"},
                "score": {"type": "number"},
                "reason": {"type": "string"},
            },
        },
        "time_gaps": {"type": "array", "items": {"type": "string"}},
    },
}


@dataclass
class QuerySpec:
    query: str
    indexes: list[str]
    purpose: str = ""

    def public(self) -> dict[str, Any]:
        return {"query": self.query, "indexes": self.indexes, "purpose": self.purpose}


@dataclass
class Plan:
    query_type: str
    queries: list[QuerySpec]
    time_range: dict[str, Any] | None = None
    stop: bool = False
    reason: str = ""

    def public(self) -> dict[str, Any]:
        return {"query_type": self.query_type,
                "queries": [item.public() for item in self.queries],
                "time_range": self.time_range, "stop": self.stop, "reason": self.reason}


@dataclass
class EvidenceHit:
    screenshot_id: str
    channels: set[str] = field(default_factory=set)
    score: float = 0.0
    origin: str = "hit"
    first_round: int = 1
    epoch: float = 0.0

    def public(self) -> dict[str, Any]:
        return {"screenshot_id": self.screenshot_id, "channels": sorted(self.channels),
                "score": round(self.score, 6), "origin": self.origin,
                "first_round": self.first_round}


@dataclass
class RoundRecord:
    round_no: int
    queries: list[QuerySpec]
    stats: dict[str, Any]
    decision: dict[str, Any]

    def public(self) -> dict[str, Any]:
        return {"round": self.round_no,
                "queries": [item.public() for item in self.queries],
                "stats": self.stats, "decision": self.decision}


@dataclass
class RetrievalOutcome:
    question: str
    query_id: str = ""
    query_type: str = "topic_based"
    time_range: dict[str, Any] | None = None
    rounds: list[RoundRecord] = field(default_factory=list)
    hits: list[EvidenceHit] = field(default_factory=list)
    sufficient: bool = False
    gaps: list[str] = field(default_factory=list)
    stop_reason: str = ""
    plan: Plan | None = None
    key_evidence_ids: list[str] = field(default_factory=list)

    def public(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id, "question": self.question,
            "query_type": self.query_type, "time_range": self.time_range,
            "rounds": [item.public() for item in self.rounds],
            "hit_count": len(self.hits), "sufficient": self.sufficient,
            "gaps": self.gaps, "stop_reason": self.stop_reason,
            "key_evidence_ids": self.key_evidence_ids,
        }


# ---------------------------------------------------------------------------
# 时间辅助
# ---------------------------------------------------------------------------

_CN_NUM = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7,
           "八": 8, "九": 9, "十": 10}


_CN_DIGITS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}

_RELATIVE_RE = re.compile(
    r"(?:最近|近期|近)\s*([0-9一二两三四五六七八九十]+)?\s*(个?月|天|日|周|星期|年)"
)
_TIME_WORDS_RE = re.compile(
    r"(?:最近|近期|近)\s*[0-9一二两三四五六七八九十]*\s*(?:个?月|天|日|周|星期|年)|"
    r"\d{4}-\d{1,2}-\d{1,2}|"
    r"(?:今天|昨天|前天|今日|昨日|上午|下午|晚上|这周|上周|本周|这个月|上个月|月初|月底|近况|最近|近期)"
)


def _cn_number(raw: str) -> int:
    raw = str(raw or "").strip()
    if not raw:
        return 0
    if raw.isdigit():
        return int(raw)
    if "十" in raw:
        head, _, tail = raw.partition("十")
        tens = _CN_DIGITS.get(head, 1) if head else 1
        ones = _CN_DIGITS.get(tail, 0) if tail else 0
        return tens * 10 + ones
    return _CN_DIGITS.get(raw, 0)


def parse_time_phrase(question: str, tz_name: str = "Asia/Shanghai") -> dict[str, str] | None:
    """从中文问题中解析常见时间范围；无法判断返回 None。

    支持：明确日期、今天/昨天/前天、上午/下午/晚上、最近/近期/近 N 天|周|月|年。
    相对时间以“当前日期”为基准；若该范围没有数据，由调用方回退到最近有数据的时段。
    """
    tz = tzinfo(tz_name)
    today = datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0)
    text = question or ""

    # 1) 明确日期优先。
    day: datetime | None = None
    match = re.search(r"(\d{4})-(\d{2})-(\d{2})", text)
    if match:
        day = datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)), tzinfo=tz)

    # 2) 相对时间：最近/近期/近 N 天、周、月、年。
    if day is None:
        relative = _RELATIVE_RE.search(text)
        if relative:
            amount = _cn_number(relative.group(1) or "1") or 1
            unit = relative.group(2)
            if unit in {"天", "日"}:
                days = amount
            elif unit in {"周", "星期"}:
                days = 7 * amount
            elif unit in {"月", "个月"}:
                days = 30 * amount
            else:  # 年
                days = 365 * amount
            start = today - timedelta(days=max(1, days) - 1)
            end = today + timedelta(days=1) - timedelta(seconds=1)
            return {"start": start.isoformat(timespec="seconds"),
                    "end": end.isoformat(timespec="seconds")}

    # 3) “最近/近期”没有数量词：默认最近 24 小时（按当前日期）。
    if day is None and ("最近" in text or "近期" in text or "近况" in text):
        start = today
        end = today + timedelta(days=1) - timedelta(seconds=1)
        return {"start": start.isoformat(timespec="seconds"),
                "end": end.isoformat(timespec="seconds")}

    # 4) 单日与时段。
    if day is None:
        if "前天" in text:
            day = today - timedelta(days=2)
        elif "昨天" in text or "昨日" in text:
            day = today - timedelta(days=1)
        elif "今天" in text or "今日" in text:
            day = today
    if day is None:
        return None
    start = day
    end = day + timedelta(days=1) - timedelta(seconds=1)
    if "上午" in text:
        start = day + timedelta(hours=6)
        end = day + timedelta(hours=12)
    elif "下午" in text:
        start = day + timedelta(hours=12)
        end = day + timedelta(hours=18)
    elif "晚上" in text:
        start = day + timedelta(hours=18)
        end = day + timedelta(hours=23, minutes=59, seconds=59)
    return {"start": start.isoformat(timespec="seconds"),
            "end": end.isoformat(timespec="seconds")}


def topic_fallback_query(question: str) -> QuerySpec | None:
    """从问题中去掉时间词和问句脚手架，得到主题检索词。"""
    text = _TIME_WORDS_RE.sub(" ", question or "")
    for phrase in ("做了什么", "干了什么", "在忙什么", "忙什么", "干什么", "做什么",
                   "有什么", "有哪些", "是什么", "是哪些", "怎么样", "如何",
                   "主要", "干的", "做的", "什么", "我", "的",
                   "请", "帮我", "查一下", "看看", "一下"):
        text = text.replace(phrase, " ")
    text = re.sub(r"[，。？！、,.?!\s]+", " ", text).strip()
    if len(text) < 2:
        return None
    return QuerySpec(query=text[:40], indexes=["keyword", "semantic", "entity"],
                     purpose="问题主题词（时间范围之外的部分）")


class QueryPlanner:
    """第一轮 Query Decomposition。"""

    def __init__(self, config: EpisodicConfig, llm: LLMClient | None,
                 repo: Repository) -> None:
        self.config = config
        self.llm = llm
        self.repo = repo
        self._prompt: str | None = None

    def _data_range(self) -> tuple[str, str]:
        row = self.repo.conn.execute(
            "SELECT MIN(captured_at), MAX(captured_at) FROM screenshots"
        ).fetchone()
        return (row[0] or "", row[1] or "")

    def plan(self, question: str) -> Plan:
        heuristic = self._heuristic_plan(question)
        if self.llm is None:
            return heuristic
        if self._prompt is None:
            self._prompt = load_prompt(self.config.prompts_dir, "query_planning.md")
        start, end = self._data_range()
        prompt = (self._prompt
                  .replace("{{TODAY}}", datetime.now(tzinfo(self.config.get("timezone")))
                           .strftime("%Y-%m-%d %H:%M"))
                  .replace("{{DATA_RANGE}}", f"{start} ~ {end}")
                  .replace("{{QUESTION}}", question))
        system = ("你是历史截图检索的 Query 规划器。只输出 JSON，不要解释。"
                  "必须把问题拆成多个可执行的具体检索词，禁止直接复述用户原问题。")
        try:
            raw, _meta = self.llm.complete_json(system, prompt, schema=PLAN_SCHEMA,
                                                stage="plan")
            return self._normalize(raw, heuristic)
        except SchemaError as exc:
            LOGGER.warning("Query 规划失败，使用启发式：%s", exc)
            heuristic.reason = f"规划失败回退：{exc}"
            return heuristic

    def _normalize(self, raw: dict[str, Any], fallback: Plan) -> Plan:
        query_type = str(raw.get("query_type") or "topic_based")
        queries: list[QuerySpec] = []
        for item in raw.get("queries") or []:
            query = str(item.get("query") or "").strip()
            if not query:
                continue
            indexes = [name for name in (item.get("indexes") or []) if name in INDEX_NAMES]
            if not indexes:
                indexes = ["semantic", "keyword"]
            queries.append(QuerySpec(query=query, indexes=indexes[:5],
                                     purpose=str(item.get("purpose") or "")[:120]))
        queries = queries[: int(self.config.get("retrieval.max_queries_per_round") or 8)]
        time_range = raw.get("time_range") or None
        if isinstance(time_range, dict):
            start, end = time_range.get("start"), time_range.get("end")
            if not start or not end:
                time_range = None
            else:
                try:
                    time_range = {"start": parse_iso(start).isoformat(timespec="seconds"),
                                  "end": parse_iso(end).isoformat(timespec="seconds")}
                except ValueError:
                    time_range = None
        else:
            time_range = None
        if not queries and time_range is None:
            return fallback
        if time_range and queries:
            query_type = "mixed"
        return Plan(query_type=query_type, queries=queries, time_range=time_range,
                    stop=bool(raw.get("stop")), reason=str(raw.get("reason") or ""))

    def _heuristic_plan(self, question: str) -> Plan:
        terms = tokenize_query(question)
        cores: list[str] = []
        for term in terms:
            if len(term) >= 2 and term not in cores:
                cores.append(term)
        queries: list[QuerySpec] = []
        if cores:
            queries.append(QuerySpec(" ".join(cores[:6]), ["semantic", "keyword"],
                                     "问题关键词"))
            for chunk in [cores[:2], cores[2:4], cores[4:6]]:
                if chunk:
                    queries.append(QuerySpec(" ".join(chunk), ["semantic", "keyword"],
                                             "关键词拆分"))
        app = _best_app(question)
        if app:
            queries.append(QuerySpec(app, ["app"], "问题提及应用"))
        activity, _desc = _best_activity(question)
        if activity:
            queries.append(QuerySpec(activity, ["activity"], "问题提及活动"))
        time_range = parse_time_phrase(question, str(self.config.get("timezone")))
        query_type = "temporal_global" if time_range else "topic_based"
        if not queries:
            queries = [QuerySpec(question[:80], ["semantic", "keyword"], "问题原文")]
        return Plan(query_type=query_type, queries=queries, time_range=time_range,
                    reason="启发式规划")


class MultiIndexRetriever:
    """执行一组 Query，并做 RRF 融合。"""

    def __init__(self, config: EpisodicConfig, index: IndexManager) -> None:
        self.config = config
        self.index = index

    def execute(self, queries: Sequence[QuerySpec], *,
                time_range: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        top_k = int(self.config.get("retrieval.top_k_per_query") or 20)
        channel_hits: list[list[Hit]] = []
        for spec in queries:
            for name in spec.indexes:
                try:
                    hits = self._run_index(name, spec.query, time_range, top_k)
                except Exception:  # noqa: BLE001 - 单通道失败不影响其它通道
                    LOGGER.exception("索引检索失败：%s / %s", name, spec.query)
                    continue
                if hits:
                    channel_hits.append(hits)
        fused = self.index.fuse(channel_hits)
        return fused

    def _run_index(self, name: str, query: str,
                   time_range: dict[str, Any] | None, top_k: int) -> list[Hit]:
        if name == "semantic":
            return self.index.search_semantic(query, top_k=top_k, time_range=time_range)
        if name == "keyword":
            return self.index.ssearch_keyword(query, top_k=top_k, time_range=time_range)
        if name == "entity":
            from episodic_memory.understanding import extract_entities

            entities = [item["name"] for item in extract_entities(query, limit=6)]
            if not entities:
                entities = [query]
            return self.index.search_entity(entities, top_k=top_k, time_range=time_range)
        if name == "app":
            app = _best_app(query)
            return self.index.search_app([app] if app else [query],
                                         top_k=top_k, time_range=time_range)
        if name == "activity":
            activity, _ = _best_activity(query)
            return self.index.search_activity([activity], top_k=top_k,
                                              time_range=time_range)
        if name == "temporal" and time_range:
            return self.index.search_temporal(time_range["start"], time_range["end"],
                                              top_k=max(top_k, 50))
        return []


class TemporalExpander:
    """命中后按时间邻域补充截图（不据此直接判定同一事件）。"""

    def __init__(self, config: EpisodicConfig, repo: Repository,
                 index: IndexManager) -> None:
        self.config = config
        self.repo = repo
        self.index = index

    def expand(self, hits: Sequence[EvidenceHit], *,
               already: set[str]) -> list[EvidenceHit]:
        seconds = float(self.config.get("temporal.expansion_seconds") or 15)
        second_hop = bool(self.config.get("temporal.second_hop", True))
        second_seconds = float(self.config.get("temporal.second_hop_seconds") or 60)
        min_overlap = float(self.config.get("temporal.expansion_min_overlap") or 0.2)
        second_overlap = float(self.config.get("temporal.second_hop_min_overlap") or 0.5)
        max_anchors = int(self.config.get("temporal.expansion_max_anchors") or 20)
        max_total = int(self.config.get("temporal.expansion_max_per_round") or 120)
        per_hit = int(self.config.get("temporal.expansion_neighbors_per_hit") or 6)
        anchors = [hit for hit in hits if hit.score > 0][:max_anchors]
        added: dict[str, EvidenceHit] = {}
        for hit in anchors:
            if len(added) >= max_total:
                break
            shot = self.repo.get_screenshot(hit.screenshot_id)
            if shot is None:
                continue
            self._collect(shot, seconds, already, added, reason="temporal",
                          min_overlap=min_overlap, anchor=hit.screenshot_id,
                          limit=per_hit, budget=max_total)
            if second_hop and len(added) < max_total:
                self._collect(shot, second_seconds, already, added,
                              reason="temporal2", min_overlap=second_overlap,
                              anchor=hit.screenshot_id, limit=per_hit,
                              budget=max_total)
        return list(added.values())

    def _collect(self, shot: dict[str, Any], seconds: float, already: set[str],
                 added: dict[str, EvidenceHit], *, reason: str,
                 min_overlap: float | None = None, anchor: str | None = None,
                 limit: int = 6, budget: int = 120) -> None:
        epoch = float(shot["captured_epoch"])
        rows = self.repo.conn.execute(
            "SELECT screenshot_id, captured_epoch FROM screenshots WHERE captured_epoch"
            " BETWEEN ? AND ? AND screenshot_id <> ? ORDER BY captured_epoch",
            (epoch - seconds, epoch + seconds, shot["screenshot_id"]),
        ).fetchall()
        anchor_text = ""
        if min_overlap is not None and anchor:
            anchor_understanding = self.repo.get_understanding(anchor) or {}
            anchor_text = anchor_understanding.get("content_summary", "") or ""
        anchor_terms = set(tokenize_document(anchor_text))
        taken = 0
        # 先补离锚点最近的帧，避免均匀铺开时引入无关内容。
        rows = sorted(rows, key=lambda row: abs(float(row["captured_epoch"]) - epoch))
        for row in rows:
            if len(added) >= budget or taken >= limit:
                break
            screenshot_id = row["screenshot_id"]
            if screenshot_id in already or screenshot_id in added:
                continue
            if min_overlap is not None and anchor_text:
                understanding = self.repo.get_understanding(screenshot_id)
                other = understanding.get("content_summary", "") if understanding else ""
                if overlap_ratio(anchor_terms, set(tokenize_document(other))) < min_overlap:
                    continue
            added[screenshot_id] = EvidenceHit(
                screenshot_id=screenshot_id, channels={reason},
                score=0.0, origin=reason, first_round=0,
                epoch=float(row["captured_epoch"]),
            )
            taken += 1


class IterativeRetriever:
    """多轮迭代：执行 → 扩展 → 证据分析 → 生成下一轮 Query / 停止。"""

    def __init__(self, config: EpisodicConfig, repo: Repository, index: IndexManager,
                 llm: LLMClient | None) -> None:
        self.config = config
        self.repo = repo
        self.index = index
        self.llm = llm
        self.planner = QueryPlanner(config, llm, repo)
        self.retriever = MultiIndexRetriever(config, index)
        self.expander = TemporalExpander(config, repo, index)
        self._analysis_prompt: str | None = None

    # ------------------------------------------------------------------ 主流程
    def run(self, question: str, *, query_id: str = "", max_rounds: int | None = None,
            time_range: dict[str, Any] | None = None, plan: Plan | None = None,
            seed_hits: Sequence[EvidenceHit] | None = None,
            extra_queries: Sequence[QuerySpec] | None = None) -> RetrievalOutcome:
        plan = plan or self.planner.plan(question)
        if plan.time_range is None and time_range:
            plan.time_range = time_range
        outcome = RetrievalOutcome(question=question, query_id=query_id,
                                   query_type=plan.query_type,
                                   time_range=plan.time_range, plan=plan)
        max_rounds = int(max_rounds or self.config.get("retrieval.max_rounds") or 5)
        hits: dict[str, EvidenceHit] = {}
        for hit in seed_hits or []:
            hits[hit.screenshot_id] = hit
        executed: set[str] = set()
        repeated = 0
        stalled = 0
        queries = list(extra_queries or []) + list(plan.queries)

        for round_no in range(1, max_rounds + 1):
            if not queries:
                outcome.stop_reason = "no_queries"
                break
            unique: list[QuerySpec] = []
            for spec in queries:
                key = _query_key(spec.query)
                if key in executed:
                    repeated += 1
                    continue
                executed.add(key)
                unique.append(spec)
            if not unique:
                outcome.stop_reason = "all_queries_repeated"
                break

            fused = self.retriever.execute(unique, time_range=plan.time_range)
            max_candidates = int(self.config.get("retrieval.max_total_candidates") or 500)
            budget = max(0, max_candidates - len(hits))
            fused = fused[:budget]
            new_hits = self._merge_fused(fused, round_no, hits)
            expanded = self.expander.expand(new_hits, already=set(hits))
            expanded = expanded[: max(0, max_candidates - len(hits))]
            for item in expanded:
                item.first_round = round_no
                if item.screenshot_id not in hits:
                    hits[item.screenshot_id] = item
            new_total = len(new_hits) + len(expanded)

            coverage = self._coverage(hits, plan.time_range)
            stats = {
                "queries": len(unique), "fused": len(fused), "new": len(new_hits),
                "expanded": len(expanded), "total": len(hits),
                "time_coverage": coverage, "repeated": repeated,
            }
            decision = self._analyze(question, round_no, max_rounds, hits, plan,
                                     unique, stats)
            outcome.rounds.append(RoundRecord(round_no, unique, stats, decision))
            if query_id:
                self.repo.save_round(query_id, round_no,
                                     [item.public() for item in unique], stats, decision)
                self.repo.add_hits(query_id, round_no, [
                    {"screenshot_id": hit.screenshot_id, "channels": hit.channels,
                     "score": hit.score, "origin": hit.origin, "epoch": hit.epoch}
                    for hit in list(hits.values())
                ])

            sufficient = bool((decision.get("sufficiency") or {}).get("sufficient"))
            score = float((decision.get("sufficiency") or {}).get("score") or 0.0)
            threshold = float(self.config.get("retrieval.sufficiency_threshold") or 0.75)
            outcome.sufficient = bool(hits) and sufficient and score >= threshold
            for gap in decision.get("information_gaps") or []:
                if gap and gap not in outcome.gaps:
                    outcome.gaps.append(str(gap))
            for gap in decision.get("time_gaps") or []:
                if gap and gap not in outcome.gaps:
                    outcome.gaps.append(str(gap))
            self._collect_key_evidence(decision, hits, outcome)

            stalled = stalled + 1 if new_total == 0 else 0
            outcome.stop_reason = self._stop_reason(
                round_no, max_rounds, len(hits), repeated, stalled, outcome.sufficient,
                decision, stats.get("time_coverage") or {},
            )
            if outcome.stop_reason:
                break
            next_queries = self._next_queries(decision)
            if not next_queries:
                outcome.stop_reason = "no_next_queries"
                break
            queries = next_queries

        if not outcome.stop_reason:
            outcome.stop_reason = "max_rounds"
        outcome.hits = sorted(hits.values(), key=lambda hit: (-hit.score, hit.epoch))
        return outcome

    # ------------------------------------------------------------------ 内部
    def _merge_fused(self, fused: list[dict[str, Any]], round_no: int,
                     hits: dict[str, EvidenceHit]) -> list[EvidenceHit]:
        new_hits: list[EvidenceHit] = []
        for item in fused:
            screenshot_id = item["screenshot_id"]
            shot = self.repo.get_screenshot(screenshot_id)
            epoch = float(shot["captured_epoch"]) if shot else 0.0
            existing = hits.get(screenshot_id)
            if existing is None:
                hit = EvidenceHit(screenshot_id=screenshot_id,
                                  channels=set(item.get("channels") or []),
                                  score=float(item.get("score") or 0.0), origin="hit",
                                  first_round=round_no, epoch=epoch)
                hits[screenshot_id] = hit
                new_hits.append(hit)
            else:
                existing.channels.update(item.get("channels") or [])
                existing.score = max(existing.score, float(item.get("score") or 0.0))
        return new_hits

    def _coverage(self, hits: dict[str, EvidenceHit],
                  time_range: dict[str, Any] | None) -> dict[str, Any]:
        if not time_range:
            return {"range": None, "span_hours": None, "windows": 0, "covered": 0}
        start = to_epoch(time_range["start"])
        end = to_epoch(time_range["end"])
        window = 3600.0
        total = max(1, int((end - start) // window) + 1)
        covered = len({int((hit.epoch - start) // window) for hit in hits.values()
                       if start <= hit.epoch <= end})
        return {"range": time_range, "span_hours": round((end - start) / 3600, 2),
                "windows": total, "covered": covered,
                "ratio": round(covered / total, 3)}

    def _stop_reason(self, round_no: int, max_rounds: int, total: int, repeated: int,
                     stalled: int, sufficient: bool, decision: dict[str, Any],
                     coverage: dict[str, Any] | None = None) -> str:
        if round_no >= max_rounds:
            return "max_rounds"
        max_candidates = int(self.config.get("retrieval.max_total_candidates") or 500)
        if total >= max_candidates:
            return "candidate_budget"
        if repeated >= int(self.config.get("retrieval.max_repeated_queries") or 2):
            return "repeated_queries"
        if stalled >= int(self.config.get("retrieval.max_stalled_rounds") or 2):
            return "no_new_evidence"
        if sufficient:
            ratio = float((coverage or {}).get("ratio") or 1.0)
            if (coverage or {}).get("range") and ratio < 0.5 and round_no < 2:
                return ""  # 时间覆盖不足时至少再检索一轮
            return "sufficient"
        if decision.get("stop") is True:
            return "llm_stop"
        return ""

    @staticmethod
    def _collect_key_evidence(decision: dict[str, Any], hits: dict[str, EvidenceHit],
                              outcome: RetrievalOutcome) -> None:
        suffix_map = {screenshot_id[-6:]: screenshot_id for screenshot_id in hits}
        for value in decision.get("key_evidence") or []:
            text = str(value)
            match = re.search(r"([0-9a-fA-F]{6})$", text.strip())
            if not match:
                continue
            screenshot_id = suffix_map.get(match.group(1).lower())
            if screenshot_id and screenshot_id not in outcome.key_evidence_ids:
                outcome.key_evidence_ids.append(screenshot_id)

    def _next_queries(self, decision: dict[str, Any]) -> list[QuerySpec]:
        queries: list[QuerySpec] = []
        for item in decision.get("next_queries") or []:
            query = str(item.get("query") or "").strip()
            if not query:
                continue
            indexes = [name for name in (item.get("indexes") or []) if name in INDEX_NAMES]
            if not indexes:
                indexes = ["semantic", "keyword"]
            queries.append(QuerySpec(query=query, indexes=indexes[:4],
                                     purpose=str(item.get("purpose") or "")[:120]))
        return queries[: int(self.config.get("retrieval.max_queries_per_round") or 8)]

    # ------------------------------------------------------------------ 证据分析
    def _analyze(self, question: str, round_no: int, max_rounds: int,
                 hits: dict[str, EvidenceHit], plan: Plan,
                 queries: Sequence[QuerySpec], stats: dict[str, Any]) -> dict[str, Any]:
        if self.llm is None:
            return {"evidence_summary": "", "discovered_entities": [],
                    "information_gaps": ["未配置 LLM，无法评估证据充分性"], "next_queries": [],
                    "sufficiency": {"sufficient": False, "score": 0.0,
                                    "reason": "未配置 LLM，单轮停止"},
                    "stop": True}
        if self._analysis_prompt is None:
            self._analysis_prompt = load_prompt(self.config.prompts_dir,
                                                "evidence_analysis.md")
        evidence_lines = self._evidence_lines(hits, question)
        prompt = (self._analysis_prompt
                  .replace("{{QUESTION}}", question)
                  .replace("{{ROUND}}", str(round_no))
                  .replace("{{MAX_ROUNDS}}", str(max_rounds))
                  .replace("{{QUERY_TYPE}}", plan.query_type)
                  .replace("{{TIME_RANGE}}", str(plan.time_range or "未指定"))
                  .replace("{{QUERIES}}", "\n".join(
                      f"- {item.query} [{','.join(item.indexes)}]" for item in queries))
                  .replace("{{EVIDENCE}}", evidence_lines or "（本轮无新增证据）")
                  .replace("{{STATS}}", str(stats)))
        system = ("你是历史行为证据分析器。只根据给出的截图证据判断信息是否足够，"
                  "并生成下一轮具体检索词。只输出 JSON。禁止编造未出现的实体或行为。")
        try:
            raw, _meta = self.llm.complete_json(system, prompt, schema=ANALYSIS_SCHEMA,
                                                stage=f"analysis_round{round_no}")
            return raw
        except SchemaError as exc:
            LOGGER.warning("证据分析失败（第 %s 轮）：%s", round_no, exc)
            return {"evidence_summary": "", "discovered_entities": [],
                    "information_gaps": [f"证据分析失败：{exc}"],
                    "next_queries": [],
                    "sufficiency": {"sufficient": False, "score": 0.0,
                                    "reason": "分析失败"},
                    "stop": True, "analysis_failed": True}

    def _evidence_lines(self, hits: dict[str, EvidenceHit],
                        question: str = "") -> str:
        limit = int(self.config.get("retrieval.evidence_prompt_limit") or 30)
        fallback = topic_fallback_query(question)
        topic_terms = set(tokenize_document(fallback.query)) if fallback else set()

        def matches_topic(hit: EvidenceHit) -> bool:
            if not topic_terms:
                return False
            understanding = self.repo.get_understanding(hit.screenshot_id) or {}
            text = (f"{understanding.get('content_summary') or ''} "
                    f"{str(understanding.get('visible_text') or '')[:600]}")
            return bool(topic_terms & set(tokenize_document(text)))

        ranked = sorted(
            hits.values(),
            key=lambda hit: (0 if matches_topic(hit) else 1,
                             0 if hit.origin == "hit" else 1,
                             -hit.score, hit.epoch),
        )[:limit]
        lines = []
        for hit in ranked:
            shot = self.repo.get_screenshot(hit.screenshot_id)
            understanding = self.repo.get_understanding(hit.screenshot_id) or {}
            entities = "、".join(item.get("name", "") for item in
                                 (understanding.get("entities") or [])[:4])
            lines.append(
                f"- [S:{hit.screenshot_id[-6:]}] {format_ts(hit.epoch, self.config.tz)}"
                f" · {understanding.get('app_name') or '未知应用'}"
                f" · {truncate(understanding.get('content_summary') or '（无描述）', 150)}"
                + (f" · 实体：{entities}" if entities else "")
                + (f" · 来源：{','.join(sorted(hit.channels))}" if hit.channels else "")
            )
        return "\n".join(lines)


def _query_key(query: str) -> str:
    return re.sub(r"\s+", "", str(query or "")).lower()[:120]


__all__ = [
    "ANALYSIS_SCHEMA", "INDEX_NAMES", "IterativeRetriever", "MultiIndexRetriever",
    "PLAN_SCHEMA", "Plan", "QueryPlanner", "QuerySpec", "RetrievalOutcome",
    "RoundRecord", "TemporalExpander", "parse_time_phrase",
]
