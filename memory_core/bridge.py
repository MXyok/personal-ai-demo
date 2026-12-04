"""只读关联正式事件、机主归因和 v2 情景证据。"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from memory_core.device_state import normalize_device_state
from retrieval.source import SourceData, SourceSnapshot, parse_iso
from user_profile.features import Observation, build_observations
from user_profile.scope import AnalysisScope
from user_profile.taxonomy import match_interest_concepts
from user_profile.topic_filter import clean_topics


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def scope_id(snapshot: SourceSnapshot) -> str:
    identity = [snapshot.source_path, snapshot.stream_id, snapshot.device_id, snapshot.run_id]
    return hashlib.sha256(_json(identity).encode()).hexdigest()[:24]


def _normalized_time(value: str | None) -> str:
    parsed = parse_iso(value)
    if parsed is None or parsed.tzinfo is None:
        return ""
    return parsed.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _matched_screenshots(path: Path, device_id: str, shas: set[str]) -> dict[str, dict]:
    if not path.is_file() or not shas:
        return {}
    matches: dict[str, dict] = {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=3)) as conn:
        conn.execute("PRAGMA query_only = ON")
        conn.execute("BEGIN")
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"screenshots", "event_screenshots", "events", "screenshot_apps",
                "screenshot_entities"}.issubset(tables):
            return {}
        keys = sorted(shas)
        for start in range(0, len(keys), 400):
            batch = keys[start:start + 400]
            marks = ",".join("?" for _ in batch)
            rows = conn.execute(
                f"SELECT screenshot_id, sha256 FROM screenshots "
                f"WHERE device_id=? AND sha256 IN ({marks})", [device_id, *batch]
            ).fetchall()
            lookup = {
                sid: {"screenshot_id": sid, "episodes": [], "persistent_events": [], "apps": [], "entities": []}
                for sid, _ in rows
            }
            matches.update({sha: lookup[sid] for sid, sha in rows})
            if not lookup:
                continue
            marks = ",".join("?" for _ in lookup)
            for field, query in (
                ("episodes", "SELECT x.screenshot_id, e.event_id FROM event_screenshots x "
                             "JOIN events e ON e.event_id=x.event_id "
                             "WHERE e.kind<>'persistent' AND e.status='active' "
                             "AND x.screenshot_id IN ({marks}) ORDER BY e.event_id"),
                ("persistent_events", "SELECT x.screenshot_id, e.event_id FROM event_screenshots x "
                             "JOIN events e ON e.event_id=x.event_id "
                             "WHERE e.kind='persistent' AND e.status='active' "
                             "AND x.screenshot_id IN ({marks}) ORDER BY e.event_id"),
                ("apps", "SELECT screenshot_id, app FROM screenshot_apps "
                         "WHERE screenshot_id IN ({marks}) ORDER BY app"),
                ("entities", "SELECT screenshot_id, name FROM screenshot_entities "
                             "WHERE screenshot_id IN ({marks}) ORDER BY norm, name"),
            ):
                for sid, value in conn.execute(query.format(marks=marks), tuple(lookup)):
                    if len(lookup[sid][field]) < 20:
                        lookup[sid][field].append(value)
    return matches


def _ordered(values) -> list[str]:
    return list(dict.fromkeys(str(value).strip() for value in values if value and str(value).strip()))


def _active_fact_frames(data: SourceData) -> dict[str, list[str]]:
    facts = defaultdict(list)
    for fact_id, ids in data.fact_frame_ids.items():
        for frame_id in ids:
            facts[frame_id].append(fact_id)
    for group in data.facts_by_event.values():
        for fact in group:
            frame_id = fact.get("observed_frame_id")
            if frame_id:
                facts[frame_id].append(fact["fact_id"])
    return facts


def _observation_sort(item: Observation) -> tuple:
    return (item.subject == "机主" and not item.attribution_conflict,
            bool(item.entry and item.entry.get("source") == "search"),
            bool(item.intent), item.self_authored, item.observed_ts)


def _action_kind(item: Observation | None) -> str:
    if item is None:
        return "other"
    for kind, terms in (
        ("search", ("搜索", "检索", "查询")),
        ("filter", ("筛选", "排序")),
        ("bookmark", ("收藏", "加书签")),
        ("compare", ("对比", "比价")),
        ("copy", ("复制",)),
    ):
        if any(term in item.action for term in terms):
            return kind
    return item.action_kind


def evidence_rows(data: SourceData, episodic_db: Path, as_of: datetime) -> tuple[list[dict], list[tuple]]:
    """构建独立作用域内的事件及逐帧定位，保留源库原始标识。"""
    snapshot = data.snapshot
    scope = AnalysisScope.from_dict({
        "preset": "all", "now": as_of.isoformat(), "device_ids": [snapshot.device_id],
    })
    observations: dict[str, list[Observation]] = defaultdict(list)
    for item in build_observations(data, scope):
        observations[item.event_id].append(item)
    identity = scope_id(snapshot)
    confirmed_ids = {fid for ids in data.event_members.values() for fid in ids}
    matching = _matched_screenshots(
        episodic_db, snapshot.device_id,
        {item["sha256"] for fid, item in data.frames.items() if fid in confirmed_ids},
    )
    facts = _active_fact_frames(data)
    events, links = [], []
    for event in data.event_rows:
        event_id = event["event_id"]
        start = _normalized_time(event.get("first_seen"))
        end = _normalized_time(event.get("last_seen"))
        if not start or not end or end < start:
            continue
        ids = [fid for fid in data.event_members.get(event_id, []) if fid in data.frames]
        if not ids:
            continue
        confirmed = set(ids)
        items = sorted(observations[event_id], key=_observation_sort, reverse=True)
        owner = [item for item in items if item.subject == "机主"
                 and not item.attribution_conflict and not item.disclaimer
                 and confirmed.intersection(item.frame_ids)]
        primary = (owner or items or [None])[0]
        media = [matching.get(data.frames[fid]["sha256"], {}) for fid in ids]
        event_subject = json.loads(event.get("subject_json") or "{}")
        declared_app = event_subject.get("app") if isinstance(event_subject, dict) else None
        apps = _ordered([declared_app, *(item.app for item in owner), *(app for shot in media
                        for app in shot.get("apps", []))])
        entities = _ordered(name for shot in media for name in shot.get("entities", []))[:16]
        concepts = clean_topics([concept["name"] for item in owner
                                 for concept in match_interest_concepts(
                                     " ".join((item.action, item.object_label, item.result)))], limit=16)
        meta = json.loads(data.frames[ids[-1]].get("input_metadata_json") or "{}")
        state = normalize_device_state(meta.get("device_state"))
        if state:
            state.update(device_id=snapshot.device_id,
                         observed_at=data.frames[ids[-1]].get("capture_utc"))
            apps = _ordered([state.get("foreground_app") or state.get("foreground_package"), *apps])
        subject = primary.subject if primary and (owner or primary.subject != "机主") else "未知"
        trace = next((item.entry for item in owner if item.entry), None)
        frame_ids = _ordered([*(fid for item in owner for fid in item.frame_ids if fid in ids),
                             *(fid for item in items for fid in item.frame_ids if fid in ids),
                             ids[0], ids[-1]])[:32]
        owner_evidence = []
        for item in owner:
            supporting = [fid for fid in item.frame_ids if fid in confirmed][:12]
            evidence_text = " ".join((item.action, item.object_label, item.result)).strip()[:200]
            if supporting and evidence_text:
                owner_evidence.append({"fact_id": item.fact_id, "text": evidence_text,
                                       "frame_ids": supporting})
            if len(owner_evidence) == 12:
                break
        summary = "；".join(_ordered(item["text"] for item in owner_evidence[:3]))
        owner_frames = _ordered(fid for item in owner_evidence for fid in item["frame_ids"])
        event_key = f"{identity}:{event_id}"
        events.append({
            "id": event_key, "event_id": event_id, "device_id": snapshot.device_id,
            "run_id": snapshot.run_id, "chain_id": f"{identity}:{primary.chain_root or event_id}"
            if primary else event_key,
            "start": start, "end": end, "status": event["status"],
            "summary": (summary or str(event.get("summary") or ""))[:480],
            "app": apps[0] if apps else "", "apps": apps[:8], "concepts": concepts,
            "entities": _ordered([trace and trace.get("title"), *entities]), "subject": subject,
            "open_topics": clean_topics([
                trace.get("title") if trace and trace.get("source") in {"search", "input"} else "",
                *(item.object_label for item in owner
                  if _action_kind(item) in {"search", "input", "compare", "complete"}
                  or item.action in {"点赞", "收藏", "屏蔽", "不感兴趣"}),
            ], limit=5),
            "device_state": state,
            "action": primary.action if primary else "",
            "action_kind": _action_kind(primary),
            "has_comparison": bool(primary and primary.has_comparison),
            "attribution_conflict": bool(primary and primary.attribution_conflict),
            "disclaimer": bool(primary and primary.disclaimer),
            "completion": bool(primary and primary.completion),
            "entry_trace": trace, "frame_ids": frame_ids,
            "owner_evidence": owner_evidence, "owner_frame_ids": owner_frames,
            "episode_ids": _ordered(episode for shot in media for episode in shot.get("episodes", [])),
            "persistent_event_ids": _ordered(episode for shot in media
                                               for episode in shot.get("persistent_events", [])),
            "intent_hint": (primary.intent or {}).get("label", "")[:160] if primary else "",
        })
        for fid, shot in zip(ids, media):
            links.append((fid, event_key, _json(_ordered(facts.get(fid, []))),
                          shot.get("screenshot_id"), _json(shot.get("episodes", [])),
                          _json(shot.get("persistent_events", []))))
    return events, links


class MemoryBridge:
    """一个正式来源、设备和运行版本对应一个可重放的派生证据库。"""

    def __init__(self, path: Path):
        self.path = path

    def _connect(self, *, writable: bool = False) -> sqlite3.Connection:
        if writable:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            return sqlite3.connect(self.path, timeout=10)
        conn = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=3)
        conn.execute("PRAGMA query_only = ON")
        return conn

    def marker(self) -> str | None:
        if not self.path.is_file():
            return None
        with closing(self._connect()) as conn:
            table = conn.execute("SELECT 1 FROM sqlite_master WHERE name='bridge_meta'").fetchone()
            row = conn.execute("SELECT marker FROM bridge_meta WHERE singleton=1").fetchone() if table else None
            return row[0] if row else None

    def sync(self, data: SourceData, episodic_db: Path, marker: str, as_of: datetime) -> None:
        events, links = evidence_rows(data, episodic_db, as_of)
        with closing(self._connect(writable=True)) as conn, conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS bridge_meta(
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                    version INTEGER NOT NULL, observed_seq INTEGER NOT NULL, marker TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS activity_events(
                    event_key TEXT PRIMARY KEY, start TEXT NOT NULL, payload TEXT NOT NULL,
                    cursor INTEGER NOT NULL UNIQUE);
                CREATE TABLE IF NOT EXISTS memory_bridge(
                    frame_id TEXT PRIMARY KEY, event_key TEXT NOT NULL, fact_ids TEXT NOT NULL,
                    screenshot_id TEXT, episode_ids TEXT NOT NULL, persistent_ids TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS bridge_event ON memory_bridge(event_key);
                CREATE INDEX IF NOT EXISTS bridge_screenshot ON memory_bridge(screenshot_id);
                CREATE TABLE IF NOT EXISTS bridge_sequence(
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1), last_cursor INTEGER NOT NULL);
            """)
            conn.execute("BEGIN IMMEDIATE")
            snapshot = data.snapshot
            current = conn.execute("SELECT version, observed_seq, marker FROM bridge_meta").fetchone()
            if current and (tuple(current[:2]) > (snapshot.state_version, snapshot.observed_seq)
                            or current[2] == marker):
                return
            cursor = conn.execute("SELECT last_cursor FROM bridge_sequence").fetchone()
            revision = cursor[0] if cursor else 0
            previous = dict(conn.execute("SELECT event_key,payload FROM activity_events"))
            for item in events:
                key = item["id"]
                body = _json(item)
                if previous.pop(key, None) != body:
                    revision += 1
                    conn.execute(
                        "INSERT INTO activity_events VALUES(?,?,?,?) ON CONFLICT(event_key) "
                        "DO UPDATE SET start=excluded.start, payload=excluded.payload, cursor=excluded.cursor",
                        (key, item["start"], body, revision),
                    )
            for key in previous:
                revision += 1
                body = _json({"id": key, "status": "deleted", "deleted": True})
                conn.execute("UPDATE activity_events SET payload=?,cursor=? WHERE event_key=? AND payload<>?",
                             (body, revision, key, body))
            conn.execute("DELETE FROM memory_bridge")
            conn.executemany("INSERT INTO memory_bridge VALUES(?,?,?,?,?,?)", links)
            conn.execute("INSERT OR REPLACE INTO bridge_sequence VALUES(1,?)", (revision,))
            conn.execute("INSERT OR REPLACE INTO bridge_meta VALUES(1,?,?,?)",
                         (snapshot.state_version, snapshot.observed_seq, marker))

    def events(self, *, after: int | None = None, limit: int | None = None) -> list[dict]:
        if not self.path.is_file() or not self.marker():
            return []
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT payload,cursor FROM activity_events "
                + ("ORDER BY start,event_key LIMIT ?" if after is None
                   else "WHERE cursor>? ORDER BY cursor LIMIT ?"),
                (limit or -1,) if after is None else (after, limit or -1),
            )
            records = [dict(json.loads(payload), cursor=cursor) for payload, cursor in rows]
        return [row for row in records if after is not None or not row.get("deleted")]

    def lookup(self, frame_id: str) -> dict:
        if not self.path.is_file() or not self.marker():
            return {}
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM memory_bridge WHERE frame_id=?", (frame_id,)).fetchone()
        if not row:
            return {}
        frame, event, facts, screenshot, episodes, persistent = row
        return {"frame_id": frame, "event_key": event, "fact_ids": json.loads(facts),
                "screenshot_id": screenshot, "episode_ids": json.loads(episodes),
                "persistent_event_ids": json.loads(persistent)}
