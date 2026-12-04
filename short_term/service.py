"""Persist short-term sessions, expose live context, and cache bounded inference."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Callable, Iterable, Iterator

from short_term import pirf
from short_term.intent_extractor import (
    BASE_PROMPT, BASE_VERSION, MAX_PROMPT_EVENTS, infer_intents, infer_observed_goal, rule_intents,
)
from short_term.sessionizer import Event, MAX_THREADS, Session, json_text, sessionize, unique


_SCHEMA = """
CREATE TABLE IF NOT EXISTS source_events (
    id TEXT PRIMARY KEY,
    end_ts REAL NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS source_events_end ON source_events(end_ts);
CREATE TABLE IF NOT EXISTS activity_sessions (
    id TEXT PRIMARY KEY,
    start_ts REAL NOT NULL,
    end_ts REAL NOT NULL,
    active_until REAL NOT NULL,
    closed_at REAL,
    signature TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS activity_sessions_end ON activity_sessions(end_ts);
CREATE TABLE IF NOT EXISTS session_intents (
    session_id TEXT PRIMARY KEY REFERENCES activity_sessions(id) ON DELETE CASCADE,
    prompt_version TEXT NOT NULL,
    attempted_at REAL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS session_events (
    session_id TEXT NOT NULL REFERENCES activity_sessions(id) ON DELETE CASCADE,
    event_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    PRIMARY KEY (session_id, position)
);
CREATE TABLE IF NOT EXISTS prompt_versions (
    scope TEXT PRIMARY KEY,
    version TEXT NOT NULL,
    prompt TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prompt_auto_state (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    watermark REAL NOT NULL,
    started REAL,
    token TEXT,
    state TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prompt_eval_runs (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    report TEXT NOT NULL
);
"""
_EVICT_STATUSES = {"deleted", "retracted", "superseded", "invalidated", "rejected"}
_RETRY_SECONDS = 300


def _timestamp(value: datetime) -> float:
    if value.utcoffset() is None:
        raise ValueError("as_of must include a timezone")
    return value.timestamp()


class ShortTerm:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA + pirf.SCHEMA)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys=ON")
            with conn:
                yield conn
        finally:
            conn.close()

    def refresh(
        self, events: Iterable[dict[str, Any]], *, as_of: datetime,
        infer: Callable[[str], str] | None = None,
        pirf_infer: Callable[[str], str] | None = None,
        profile: str = "", pirf_window_size: int = 10, pirf_model_budget: int = 1,
        allow_historical_model: bool = False, semantic=None,
    ) -> dict[str, Any]:
        """Replay saved batches with revised facts and infer at most three visible sessions."""
        now = _timestamp(as_of)
        prepared = []
        removed = []
        for row in events:
            if event := Event.from_evidence(row):
                prepared.append((event.id, event.end_ts, json_text(asdict(event))))
            elif row.get("id") and str(row.get("status") or "").casefold() in _EVICT_STATUSES:
                removed.append((str(row["id"]),))
        candidates: list[tuple[Session, str, str, dict[str, Any], str]] = []
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.executemany("DELETE FROM source_events WHERE id=?", removed)
            conn.executemany(
                "INSERT INTO source_events(id,end_ts,payload) VALUES(?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET end_ts=excluded.end_ts,payload=excluded.payload "
                "WHERE source_events.payload<>excluded.payload", prepared,
            )
            rows = conn.execute("SELECT payload FROM source_events WHERE end_ts<=?", (now,))
            history = [Event(**json.loads(row["payload"])) for row in rows]
            history.sort(key=lambda item: (item.end_ts, item.start_ts, item.id))
            sessions = sessionize(history, as_of=now, semantic=semantic)
            streams = {}
            for item in history:
                streams.setdefault(item.stream, []).append(item)
            by_event = {}
            saved = {
                row["id"]: row for row in conn.execute(
                    "SELECT s.id,s.signature,i.prompt_version,i.attempted_at,i.payload "
                    "FROM activity_sessions s JOIN session_intents i ON i.session_id=s.id"
                )
            }
            prompts = {row["scope"]: (row["version"], row["prompt"]) for row in conn.execute(
                "SELECT scope,version,prompt FROM prompt_versions"
            )}
            default = prompts.get("default", (BASE_VERSION, BASE_PROMPT))
            checked: set[str] = set()
            for session in sessions:
                checked.add(session.id)
                signature = session.signature
                version, prompt = prompts.get(session.domain, default)
                previous = saved.get(session.id)
                reuse = previous and previous["signature"] == signature and (
                    previous["prompt_version"] == version or session.closed_at is not None
                )
                first, last = session.events[0], session.last
                conn.execute(
                    "INSERT INTO activity_sessions VALUES(?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                    "start_ts=excluded.start_ts,end_ts=excluded.end_ts,active_until=excluded.active_until,"
                    "closed_at=excluded.closed_at,signature=excluded.signature",
                    (session.id, first.start_ts, last.end_ts, session.active_until, session.closed_at, signature),
                )
                apps = unique(app for event in session.events for app in event.apps)[:8]
                if reuse:
                    payload = json.loads(previous["payload"])
                    attempted_at = previous["attempted_at"]
                    if payload.get("apps") != apps:
                        payload["apps"] = apps
                        conn.execute("UPDATE session_intents SET payload=? WHERE session_id=?",
                                     (json_text(payload), session.id))
                else:
                    combinations, dominant = rule_intents(session)
                    payload = {
                        "session_id": session.id, "id": session.id, "device_id": first.device_id,
                        "run_id": first.run_id, "domain": session.domain, "apps": apps,
                        "topic_tag": next(iter(last.concepts), ""),
                        "start": first.start, "end": last.end,
                        "time_span": [first.start, last.end], "event_ids": unique(event.event_id for event in session.events),
                        "combinations": combinations, "dominant_short_term_intent": dominant,
                        "entry_traces": [event.entry_trace for event in session.events if event.entry_trace],
                        "prompt_version": version, "mode": "rules",
                    }
                    attempted_at = None
                    conn.execute(
                        "INSERT INTO session_intents VALUES(?,?,?,?) ON CONFLICT(session_id) DO UPDATE SET "
                        "prompt_version=excluded.prompt_version,attempted_at=NULL,payload=excluded.payload",
                        (session.id, version, None, json_text(payload)),
                    )
                    conn.execute("DELETE FROM session_events WHERE session_id=?", (session.id,))
                    conn.executemany(
                        "INSERT INTO session_events VALUES(?,?,?)",
                        ((session.id, event.id, i) for i, event in enumerate(session.events)),
                    )
                for event in session.events:
                    by_event[event.id] = (session.id, payload["dominant_short_term_intent"])
                if (infer is not None and (session.active_until > now or allow_historical_model) and payload["mode"] == "rules"
                        and payload["dominant_short_term_intent"]
                        and any(event.prior >= (0.6 if allow_historical_model else 0.9) and event.frame_ids
                                for event in session.events[-MAX_PROMPT_EVENTS:])
                        and (attempted_at is None or attempted_at <= now - _RETRY_SECONDS)):
                    candidates.append((session, version, prompt, payload, signature))
            conn.executemany(
                "DELETE FROM activity_sessions WHERE id=?", ((key,) for key in saved.keys() - checked),
            )
            candidates.sort(key=lambda item: (item[0].last.end_ts, item[0].id), reverse=True)
            candidates = candidates[:MAX_THREADS]
            conn.executemany(
                "UPDATE session_intents SET attempted_at=? WHERE session_id=?",
                ((now, item[0].id) for item in candidates),
            )

        if infer is not None:
            for session, version, prompt, payload, signature in candidates:
                result = infer_intents(session, prompt, infer)
                if result is None and allow_historical_model:
                    result = infer_observed_goal(session, infer)
                if result:
                    combinations, dominant = result
                    payload.update({
                        "combinations": combinations, "dominant_short_term_intent": dominant, "mode": "model",
                        "topic_tag": dominant.get("topic_tag") or payload.get("topic_tag", ""),
                    })
                    for event in session.events:
                        by_event[event.id] = (session.id, dominant)
                    with self._connection() as conn:
                        conn.execute(
                            "UPDATE session_intents SET payload=? WHERE session_id=? AND prompt_version=? "
                            "AND attempted_at=? AND EXISTS (SELECT 1 FROM activity_sessions "
                            "WHERE id=? AND signature=?)",
                            (json_text(payload), session.id, version, now, session.id, signature),
                        )
        pirf.advance(self._connection, streams, by_event, bool(removed), now, infer=pirf_infer,
                     profile=profile, window_size=max(1, min(30, pirf_window_size)),
                     model_budget=pirf_model_budget, allow_historical_model=allow_historical_model, semantic=semantic)
        return self.context(as_of=as_of)

    def latest_event_at(self) -> datetime | None:
        from datetime import timezone

        with self._connection() as conn:
            stamp = conn.execute("SELECT MAX(end_ts) FROM source_events").fetchone()[0]
        return datetime.fromtimestamp(stamp, timezone.utc) if stamp is not None else None

    def latest_pirf_activity(self, as_of: datetime) -> datetime | None:
        with self._connection() as conn:
            stamp = conn.execute(
                "SELECT MAX(as_of) FROM intent_transitions WHERE to_status='active' AND as_of<=?",
                (pirf._utc(_timestamp(as_of)),),
            ).fetchone()[0]
        return datetime.fromisoformat(stamp) if stamp else None

    def context(self, *, as_of: datetime, historical: bool = False) -> dict[str, Any]:
        """Return the most recent compatible active intent and its evidence."""
        now = _timestamp(as_of)
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT i.payload FROM activity_sessions s JOIN session_intents i ON i.session_id=s.id "
                "WHERE s.end_ts<=? AND ?<s.active_until AND (s.closed_at IS NULL OR ?<s.closed_at) "
                "ORDER BY s.end_ts DESC,s.id LIMIT ?",
                (now, now, now, MAX_THREADS),
            )
            sessions = [dict(json.loads(row["payload"]), status="active") for row in rows]
            pirf_context = pirf.context(conn, as_of, historical=historical)
        current = next((row for row in sessions if row["dominant_short_term_intent"]), None)
        dominant = current["dominant_short_term_intent"] if current else None
        return {
            **pirf_context, "as_of": as_of.isoformat(), "session_id": current["session_id"] if current else None,
            "sessions": sessions, "dominant_short_term_intent": dominant,
            "evidence_frame_ids": dominant["evidence_frame_ids"] if dominant else [],
            "event_ids": dominant["event_ids"] if dominant else [],
        }

    def recent_sessions(self, *, as_of: datetime, limit: int = 6) -> list[dict[str, Any]]:
        """Read-only projection of the latest sessions (active or closed) for the web workbench."""
        now = _timestamp(as_of)
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT s.active_until,s.closed_at,i.payload FROM activity_sessions s "
                "JOIN session_intents i ON i.session_id=s.id WHERE s.end_ts<=? "
                "ORDER BY s.end_ts DESC,s.id LIMIT ?",
                (now, max(1, min(20, limit))),
            ).fetchall()
        result = []
        for row in rows:
            active = now < row["active_until"] and (row["closed_at"] is None or now < row["closed_at"])
            result.append(dict(json.loads(row["payload"]), status="active" if active else "closed",
                               active_until=row["active_until"], closed_at=row["closed_at"]))
        return result

    def evaluation_summary(self) -> dict[str, Any]:
        with self._connection() as conn:
            prompts = [dict(row) for row in conn.execute("SELECT scope,version FROM prompt_versions")]
            row = conn.execute(
                "SELECT created_at,report FROM prompt_eval_runs ORDER BY id DESC LIMIT 1"
            ).fetchone()
            runs = conn.execute("SELECT COUNT(*) FROM prompt_eval_runs").fetchone()[0]
        return {"prompts": prompts, "runs": runs,
                "latest": {"created_at": row["created_at"], "report": json.loads(row["report"])} if row else None}

    def closed_interests(self) -> list[dict[str, Any]]:
        """Provide high-confidence closed-session signals for downstream evolution."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT i.payload FROM activity_sessions s JOIN session_intents i ON i.session_id=s.id "
                "WHERE s.closed_at IS NOT NULL ORDER BY s.end_ts,s.id"
            )
            sessions = [json.loads(row["payload"]) for row in rows]
        interests = []
        for session in sessions:
            dominant = session["dominant_short_term_intent"]
            if not dominant or dominant["confidence"] < 0.65:
                continue
            interests.append(dict(
                dominant, id=session["session_id"], session_id=session["session_id"],
                domain=session["domain"], timestamp=session["end"], start=session["start"], end=session["end"],
                device_id=session["device_id"], run_id=session["run_id"],
                evidence_ids=dominant["event_ids"], frame_ids=dominant["evidence_frame_ids"],
            ))
        return interests

    def progressed_threads(self, as_of: datetime) -> list[dict[str, Any]]:
        from short_term.pirf import _public, _utc

        with self._connection() as conn:
            rows = conn.execute(
                "SELECT t.* FROM intent_threads t WHERE t.updated_at<=? AND t.confidence>=0.7 "
                "AND (t.stage='completed' OR EXISTS (SELECT 1 FROM intent_transitions x "
                "WHERE x.intent_id=t.id AND x.action IN ('UPDATE','RESUME') AND x.as_of<=?)) "
                "AND COALESCE(t.delete_reason,'')<>'支撑事件已撤回' ORDER BY t.updated_at,t.id",
                (_utc(_timestamp(as_of)), _utc(_timestamp(as_of))),
            ).fetchall()
        return [_public(row) for row in rows]

    def training_sessions(self) -> list[tuple[str, list[Event]]]:
        """Return chronological event sequences from completed sessions."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT s.id,i.payload AS intent,e.payload AS evidence FROM activity_sessions s "
                "JOIN session_intents i ON i.session_id=s.id JOIN session_events m ON m.session_id=s.id "
                "JOIN source_events e ON e.id=m.event_id WHERE s.closed_at IS NOT NULL "
                "ORDER BY s.end_ts,s.id,m.position"
            )
            grouped: dict[str, tuple[str, list[Event]]] = {}
            for row in rows:
                if row["id"] not in grouped:
                    grouped[row["id"]] = (json.loads(row["intent"])["domain"], [])
                grouped[row["id"]][1].append(Event(**json.loads(row["evidence"])))
        return list(grouped.values())

    def auto_evaluation(self, now: float, min_sessions: int, cooldown: float, *, token=None) -> dict:
        with self._connection() as conn:
            if token:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT OR IGNORE INTO prompt_auto_state VALUES(1,"
                    "(SELECT COALESCE(MAX(closed_at),0) FROM activity_sessions WHERE closed_at<=?),"
                    "NULL,NULL,'waiting')", (now,),
                )
            row = conn.execute("SELECT * FROM prompt_auto_state WHERE singleton=1").fetchone()
            watermark = row["watermark"] if row else now
            count, latest = conn.execute(
                "SELECT COUNT(*),MAX(closed_at) FROM activity_sessions WHERE closed_at>? AND closed_at<=?",
                (watermark, now),
            ).fetchone()
            started = row["started"] if row else None
            busy = bool(row and row["token"] and now - started < 3600)
            remaining = max(0.0, cooldown - (now - started)) if started is not None else 0.0
            reserved = bool(token and not busy and not remaining and count >= min_sessions)
            if reserved:
                conn.execute("UPDATE prompt_auto_state SET watermark=?,started=?,token=?,state='running'",
                             (latest, now, token))
            return {"state": "running" if busy or reserved else
                    ("interrupted" if row and row["token"] else row["state"] if row else "waiting"),
                    "new_sessions": count, "cooldown_remaining_seconds": int(remaining),
                    "last_started_at": datetime.fromtimestamp(started, tz=timezone.utc).isoformat()
                    if started is not None else None, "reserved": reserved}

    def rollback_prompts(self) -> dict[str, Any]:
        with self._connection() as conn:
            removed = conn.execute("DELETE FROM prompt_versions").rowcount
            conn.execute("UPDATE prompt_auto_state SET token=NULL,state='rolled_back'")
        return {"version": BASE_VERSION, "removed_routes": removed}

    def save_evaluation(
        self, as_of: datetime, report: dict[str, Any], routes: dict[str, str], *, auto_token=None,
    ) -> None:
        """Store an evaluation and optionally publish its validated prompt routes."""
        _timestamp(as_of)
        with self._connection() as conn:
            if auto_token:
                updated = conn.execute(
                    "UPDATE prompt_auto_state SET token=NULL,state=? WHERE token=?",
                    (report["status"], auto_token),
                ).rowcount
                if not updated:
                    routes = {}
                    report.update(published=False, publish_blocked="cancelled")
            conn.execute("INSERT INTO prompt_eval_runs(created_at,report) VALUES(?,?)",
                         (as_of.isoformat(), json_text(report)))
            if routes:
                conn.execute("DELETE FROM prompt_versions")
                conn.executemany(
                    "INSERT INTO prompt_versions VALUES(?,?,?)",
                    ((scope, "po4isr-" + hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:14], prompt)
                     for scope, prompt in routes.items()),
                )
