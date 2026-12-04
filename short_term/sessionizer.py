"""Build parallel activity sessions from time-ordered, device-scoped evidence."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
import hashlib
import json
import re
from typing import Any, Iterable


IDLE_SECONDS = 15 * 60
THREAD_SECONDS = 45 * 60
MAX_THREADS = 3
_USABLE_STATUS = {"", "open", "closed", "active", "confirmed", "persistent"}
_OWNER = {"机主", "用户", "本人", "owner", "self", "user"}
_UNKNOWN = {"", "未知", "unknown", "其他"}
_STOP = re.compile(r"机主|用户|点击|查看|浏览|打开|页面|画面|显示|截图|进入|当前")
_WORDS = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]+")
_DOMAINS = {
    "shopping_research": ("淘宝", "京东", "拼多多", "闲鱼", "天猫", "购物", "比价"),
    "work_learning": ("办公", "飞书", "钉钉", "企业微信", "学习", "文档", "代码", "github", "wps"),
    "content_consumption": ("小红书", "抖音", "b站", "哔哩哔哩", "知乎", "微博", "新闻", "内容"),
    "life_travel": ("高德", "地图", "携程", "铁路", "12306", "滴滴", "出行", "外卖", "美团"),
}
_DOMAIN_ACTIVITIES = {
    "shopping_research": ("比价", "加购", "下单", "购物车", "选购", "到手价", "商品价格"),
    "work_learning": ("提交代码", "编辑文档", "编译项目", "处理工单", "会议纪要"),
    "content_consumption": ("观看视频", "追剧", "阅读文章", "正在播放"),
    "life_travel": ("预订酒店", "查询车次", "购买车票", "查询航班", "规划路线"),
}


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(values))


def text_items(value: Any, *, cap: int = 64) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    return unique(item.strip()[:160] for item in value if isinstance(item, str) and item.strip())[:cap]


def parse_time(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.utcoffset() is not None else None


def event_words(text: str) -> frozenset[str]:
    words: set[str] = set()
    for word in _WORDS.findall(_STOP.sub(" ", text.casefold())):
        if word.isascii() and len(word) > 1:
            words.add(word)
        elif not word.isascii():
            words.update(word[i:i + 2] for i in range(len(word) - 1))
    return frozenset(words)


@dataclass
class Event:
    id: str
    event_id: str
    device_id: str
    run_id: str
    start: str
    end: str
    start_ts: float
    end_ts: float
    apps: list[str]
    concepts: list[str]
    summary: str
    action_kind: str
    frame_ids: list[str]
    entry_trace: dict[str, Any]
    prior: float
    device_state: str = ""

    @classmethod
    def from_evidence(cls, row: dict[str, Any]) -> Event | None:
        scoped_id = str(row.get("id") or "").strip()
        if not scoped_id:
            return None
        status = str(row.get("status") or "").casefold()
        start = parse_time(row.get("start"))
        end = parse_time(row.get("end")) or start
        if status not in _USABLE_STATUS or start is None or end is None or end < start:
            return None
        action = str(row.get("action_kind") or "").casefold()
        frames = text_items(row.get("frame_ids"))
        raw_trace = row.get("entry_trace")
        trace: dict[str, Any] = {}
        if isinstance(raw_trace, dict):
            source = str(raw_trace.get("source") or raw_trace.get("kind") or raw_trace.get("type") or "")
            trace_frames = text_items(raw_trace.get("frame_ids"))
            if isinstance(raw_trace.get("frame_id"), str):
                trace_frames.append(raw_trace["frame_id"])
            if source or trace_frames:
                trace = {
                    "source": source.casefold()[:40],
                    "title": str(raw_trace.get("title") or "")[:100],
                    "frame_ids": unique(trace_frames),
                }
        prior = _prior(row, action, trace, len(frames), (end - start).total_seconds())
        state = row.get("device_state")
        if isinstance(state, dict):
            state = ("locked" if state.get("locked") is True else
                     "unlocked" if state.get("locked") is False else state.get("screen"))
        if row.get("lock_screen") is True:
            state = "locked"
        state = str(state or "").casefold()
        if prior:
            frames = unique(frames + trace.get("frame_ids", []))
        app = str(row.get("app") or "").strip()[:100]
        apps = unique(([app] if app.casefold() not in _UNKNOWN else [])
                      + [item for item in text_items(row.get("apps"), cap=12) if item.casefold() not in _UNKNOWN])
        raw_concepts = text_items(row.get("concepts"), cap=20) + text_items(row.get("entities"), cap=20)
        concepts = [item for item in unique(raw_concepts) if item.casefold() not in _UNKNOWN][:30]
        return cls(
            scoped_id, str(row.get("event_id") or scoped_id), str(row.get("device_id") or ""),
            str(row.get("run_id") or ""), start.isoformat(), end.isoformat(), start.timestamp(),
            end.timestamp(), apps, concepts, str(row.get("summary") or "").strip()[:700],
            action, frames, trace, prior, state,
        )

    @property
    def stream(self) -> tuple[str, str]:
        return self.device_id, self.run_id

    def prompt_data(self) -> dict[str, Any]:
        return {
            "id": self.id, "event_id": self.event_id, "time": self.end, "apps": self.apps,
            "summary": self.summary, "entities": self.concepts, "entry": self.entry_trace,
            "prior": self.prior, "action_kind": self.action_kind, "frame_ids": self.frame_ids,
            "dwell_seconds": round(max(0, self.end_ts - self.start_ts), 2), "frame_count": len(self.frame_ids),
        }


def action_trajectory(events):
    trajectory = []
    previous = None
    for event in events:
        trajectory.append({
            "id": event.id, "gap_seconds": round(max(0, event.start_ts - previous.end_ts), 2) if previous else 0,
            "from_app": previous.apps[:1] if previous else [], "to_app": event.apps[:1],
            "action_kind": event.action_kind, "frame_count": len(event.frame_ids),
            "entry_trace": event.entry_trace,
        })
        previous = event
    return trajectory


def _prior(row: dict[str, Any], action: str, trace: dict[str, Any], frames: int, duration: float) -> float:
    subject = str(row.get("subject") or "").strip().casefold()
    if row.get("attribution_conflict") or row.get("disclaimer") or subject not in _OWNER:
        return 0.0
    source = trace.get("source")
    if source in {"search", "input", "filter"} or action in {"search", "input", "filter"}:
        return 1.0
    if source in {"shared", "cross_app", "bookmark"} or action in {
        "send", "complete", "save", "bookmark", "favorite", "add_to_cart", "copy", "note", "cross_app",
    }:
        return 0.9
    if action == "open" or source == "subscription" or frames >= 2 or duration >= 20:
        return 0.6
    return 0.2


@dataclass
class Session:
    id: str
    events: list[Event]
    closed_at: float | None = None
    concepts: set[str] = field(default_factory=set, repr=False)
    apps: set[str] = field(default_factory=set, repr=False)
    words: set[str] = field(default_factory=set, repr=False)
    active_until: float = 0.0
    last_position: int = 0

    @classmethod
    def begin(cls, event: Event) -> Session:
        digest = hashlib.sha256(event.id.encode("utf-8")).hexdigest()[:22]
        session = cls(f"sess-{digest}", [])
        session.add(event)
        return session

    def add(self, event: Event) -> None:
        if self.events and event.end_ts > self.last.end_ts:
            self.last_position = len(self.events)
        self.events.append(event)
        self.concepts.update(item.casefold() for item in event.concepts)
        self.apps.update(event.apps)
        self.words.update(event_words(event.summary))

    @property
    def last(self) -> Event:
        return self.events[self.last_position]

    @property
    def domain(self) -> str:
        counts = {domain: 0.0 for domain in _DOMAINS}
        for event in self.events:
            searchable = " ".join(event.apps + event.concepts).casefold()
            for domain, markers in _DOMAINS.items():
                if any(marker in searchable for marker in markers):
                    counts[domain] += event.prior
                if any(marker in event.summary for marker in _DOMAIN_ACTIVITIES[domain]):
                    counts[domain] += event.prior * 1.5
        ordered = sorted(counts.items(), key=lambda item: item[1], reverse=True)
        return ordered[0][0] if ordered[0][1] and ordered[0][1] >= 1.5 * ordered[1][1] else "mixed"

    @property
    def signature(self) -> str:
        value = [asdict(event) for event in self.events]
        return hashlib.sha256(json_text(value).encode("utf-8")).hexdigest()

    def affinity(self, event: Event, gap: float, semantic=None) -> float:
        if gap > THREAD_SECONDS:
            return 0.0
        concepts = {item.casefold() for item in event.concepts}
        if common := self.concepts.intersection(concepts):
            return 3 + min(len(common), 5) / 10
        words = event_words(event.summary)
        overlap = self.words.intersection(words)
        similarity = len(overlap) / max(1, min(len(self.words), len(words)))
        if len(overlap) >= 3 and similarity >= 0.40:
            return 2 + similarity / 10
        if semantic and event.prior >= 0.6 and self.last.prior >= 0.6 and gap <= IDLE_SECONDS:
            similarity = semantic(self.last.summary, event.summary)
            if similarity >= 0.78:
                return 1.5 + similarity / 10
        same_app = self.apps.intersection(event.apps)
        if gap <= IDLE_SECONDS and same_app and (not concepts or not self.concepts):
            return 1 + len(overlap) / 100
        return 0.0


def _sessionize_stream(events: list[Event], as_of: float, semantic=None) -> list[Session]:
    sessions: list[Session] = []
    threads: list[Session] = []
    lock_start: float | None = None
    locks: list[tuple[float, float]] = []

    def active_time(start: float, end: float) -> float:
        intervals = locks + ([(lock_start, end)] if lock_start is not None else [])
        paused = sum(max(0, min(end, stop) - max(start, begin)) for begin, stop in intervals)
        return max(0, end - start - paused)

    for event in events:
        if event.device_state in {"locked", "screen_off", "off"}:
            if lock_start is None:
                lock_start = event.start_ts
            continue
        if lock_start is not None and (event.prior or event.device_state in {"unlocked", "screen_on", "on"}):
            locks.append((lock_start, event.start_ts))
            lock_start = None
        if not event.prior:
            continue
        remaining = []
        options = []
        for thread in threads:
            age = event.start_ts - thread.last.end_ts
            if age > THREAD_SECONDS:
                thread.closed_at = thread.last.end_ts + THREAD_SECONDS
                continue
            remaining.append(thread)
            affinity = thread.affinity(event, active_time(thread.last.end_ts, event.start_ts), semantic)
            if affinity:
                options.append((affinity, thread.last.end_ts, thread.id, thread))
        threads = remaining
        if options:
            max(options, key=lambda item: item[:3])[-1].add(event)
            continue
        if len(threads) >= MAX_THREADS:
            oldest = min(threads, key=lambda thread: (thread.last.end_ts, thread.id))
            oldest.closed_at = event.start_ts
            threads.remove(oldest)
        session = Session.begin(event)
        sessions.append(session)
        threads.append(session)

    for thread in threads:
        last = thread.last.end_ts
        expires = last + THREAD_SECONDS
        if expires <= as_of:
            thread.closed_at = expires
        if active_time(last, as_of) < IDLE_SECONDS and lock_start is None:
            thread.active_until = min(expires, as_of + IDLE_SECONDS - active_time(last, as_of))
    for session in sessions:
        if session.closed_at is not None:
            session.active_until = min(session.closed_at, session.last.end_ts + IDLE_SECONDS)
    return sessions


def sessionize(events: Iterable[Event], *, as_of: float, semantic=None) -> list[Session]:
    streams: dict[tuple[str, str], list[Event]] = {}
    for event in events:
        if event.end_ts <= as_of:
            streams.setdefault(event.stream, []).append(event)
    return [session for stream in streams.values() for session in _sessionize_stream(
        sorted(stream, key=lambda event: (event.start_ts, event.end_ts, event.id)), as_of, semantic)]
