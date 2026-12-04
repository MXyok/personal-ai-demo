"""Offer optional drafts only after verified recent device state and a reward gate."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
import uuid
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator

_INTERRUPTIONS = ("locked", "do_not_disturb", "in_call", "full_screen_video", "gaming")
_CATALOG = {
    "compare": ("比较近期查看的选项", "可以整理一份对比草稿，供你查看。", ["候选选项", "对比维度", "各项证据及缺口"]),
    "research": ("整理近期查阅的资料", "可以整理一份检索摘要草稿。", ["已查看的资料", "关键发现", "待核实的问题"]),
    "calendar": ("整理待办或日程", "可以准备一份待办或日程草稿。", ["事项", "待核对的时间与地点", "提醒设置"]),
    "notes": ("整理近期截图", "可以准备一份笔记草稿。", ["截图引用", "核心要点", "待补充信息"]),
}
_ACTIONS = {"accept", "reject", "ignore"}
_FEEDBACK_REASONS = {"", "no_need", "wrong_direction", "busy", "other"}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS decision_calibration (
    decision_id TEXT PRIMARY KEY, domain TEXT NOT NULL, trigger_source TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS decisions (
    event_key TEXT PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    device_key TEXT NOT NULL,
    created REAL NOT NULL,
    expires REAL NOT NULL,
    status TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    kind TEXT,
    score REAL,
    feedback TEXT,
    feedback_reason TEXT,
    resolved REAL
);
CREATE INDEX IF NOT EXISTS decision_status ON decisions(status, expires);
CREATE INDEX IF NOT EXISTS decision_device ON decisions(device_key, kind, resolved);
CREATE TABLE IF NOT EXISTS decision_evidence (
    decision_id TEXT PRIMARY KEY REFERENCES decisions(id),
    scope_key TEXT NOT NULL,
    event_ids TEXT NOT NULL,
    frame_ids TEXT NOT NULL,
    verified_at REAL,
    verified_event_ids TEXT,
    verified_frame_ids TEXT
);
CREATE TABLE IF NOT EXISTS decision_routines (
    decision_id TEXT PRIMARY KEY REFERENCES decisions(id),
    routine_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS decision_replays (
    decision_id TEXT PRIMARY KEY REFERENCES decisions(id),
    event_time TEXT NOT NULL, summary TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS decision_evidence_scope ON decision_evidence(scope_key, verified_at);
"""
Predictor = Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], Any]
Reward = Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], Any]


class DecisionError(ValueError):
    pass


def _timestamp(value: Any) -> float:
    if not isinstance(value, str):
        return 0.0
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.timestamp() if parsed.tzinfo else 0.0
    except (ValueError, OverflowError, OSError):
        return 0.0


def _digest(*values: Any) -> str:
    return hashlib.sha256(json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _score(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return default
    return min(1.0, max(0.0, float(value)))


def _safe(row: sqlite3.Row) -> dict[str, Any]:
    result = {
        "id": row["id"], "status": row["status"], "reason": row["reason"],
        "created_at": row["created"], "expires_at": row["expires"],
        "feedback": row["feedback"], "feedback_reason": row["feedback_reason"],
    }
    if row["score"] is not None:
        result["acceptance_score"] = row["score"]
    if row["kind"] and row["status"] == "push":
        purpose, response, sections = _CATALOG[row["kind"]]
        result.update(kind=row["kind"], purpose=purpose, task=purpose, response=response,
                      acceptance_score=row["score"])
        if row["feedback"] == "accept":
            result["draft"] = {"kind": row["kind"], "title": purpose, "sections": sections}
    return result


def _clock_is_recent(value: Any, now: float, seconds: float) -> bool:
    stamp = _timestamp(value)
    return 0 < stamp and -5 <= now - stamp <= seconds


def _trusted_state(event: dict[str, Any], state: dict[str, Any], now: float) -> bool:
    return (
        bool(event.get("device_id"))
        and state.get("device_id") == event["device_id"]
        and _clock_is_recent(state.get("observed_at"), now, 90)
        and all(type(state.get(field)) is bool for field in _INTERRUPTIONS)
    )


def _rules(event: dict[str, Any], context: dict[str, Any]) -> list[dict[str, Any]]:
    short = context.get("short") or {}
    dominant = short.get("dominant_short_term_intent") or {}
    session = next((item for item in short.get("sessions") or []
                    if item.get("session_id") == short.get("session_id")), {})
    confidence = _score(dominant.get("confidence"))
    event_count = len(set(dominant.get("event_ids") or []))
    apps = set(session.get("apps") or event.get("apps") or [])
    domain = str(session.get("domain") or "")
    action = str(event.get("action_kind") or "")
    # Suggestions need an action and corroborating events, plus an allowed task family.
    if domain in {"shopping_research", "shopping", "购物"} and len(apps) >= 2 and event_count >= 2:
        return [{"kind": "compare", "session_score": confidence, "acceptance_score": 0.79}]
    if domain in {"work_learning", "work", "office", "learning", "办公", "学习", "技术"} and event_count >= 3:
        return [{"kind": "research", "session_score": confidence, "acceptance_score": 0.76}]
    if action in {"schedule", "calendar", "meeting", "约定", "日程"} and event_count >= 2:
        return [{"kind": "calendar", "session_score": confidence, "acceptance_score": 0.77}]
    if action in {"screenshot", "capture", "截屏", "截图"} and event_count >= 3:
        return [{"kind": "notes", "session_score": confidence, "acceptance_score": 0.76}]
    return []


def _verified_event(event: dict[str, Any]) -> bool:
    subject = event.get("subject")
    actor = subject.get("actor") if isinstance(subject, dict) else subject
    return (event.get("status") in {"open", "closed"}
            and str(actor).casefold() in {"self", "owner", "user", "机主", "用户", "本人"}
            and not any(event.get(field) for field in ("attribution_conflict", "disclaimer", "completion")))


def _supported_intent(event_id: Any, context: dict[str, Any]) -> bool:
    short = context.get("short") or {}
    dominant = short.get("dominant_short_term_intent") or {}
    event_ids = set(dominant.get("event_ids") or [])
    return (bool(short.get("session_id")) and event_id in event_ids and len(event_ids) >= 2
            and _score(dominant.get("confidence")) >= 0.72 and dominant.get("stage") != "completed")


def _identifiers(values: Any, limit: int) -> list[str]:
    if not isinstance(values, (list, tuple)):
        return []
    return list(dict.fromkeys(item for item in values if isinstance(item, str) and 0 < len(item) <= 200))[:limit]


class ProactiveService:
    def __init__(
        self, path: str | Path, *, threshold: float = 0.72, cooldown_seconds: float = 1200,
        expiry_seconds: float = 900, max_candidates: int = 3, initialize: bool = True,
    ) -> None:
        self.path = Path(path)
        self.threshold = _score(threshold, 0.72)
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.expiry_seconds = max(1.0, float(expiry_seconds))
        self.max_candidates = min(3, max(1, int(max_candidates)))
        if initialize:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._write() as conn:
                conn.executescript(_SCHEMA)

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _expire(self, conn: sqlite3.Connection, now: float) -> None:
        conn.execute(
            "UPDATE decisions SET feedback='ignore', feedback_reason='expired', resolved=expires "
            "WHERE status='push' AND feedback IS NULL AND expires <= ?", (now,),
        )
        conn.execute(
            "UPDATE decisions SET status='silent', reason='evaluation_expired' "
            "WHERE status='evaluating' AND expires <= ?", (now,),
        )

    def _cooldown(
        self, conn: sqlite3.Connection, device: str, now: float, kind: str | None = None
    ) -> bool:
        recent_card = conn.execute(
            "SELECT 1 FROM decisions WHERE device_key=? AND status='push' "
            "AND (created > ? OR (feedback IS NULL AND expires > ?)) LIMIT 1",
            (device, now - self.cooldown_seconds, now),
        ).fetchone()
        if recent_card or not kind:
            return bool(recent_card)
        return conn.execute(
            "SELECT 1 FROM decisions WHERE device_key=? AND kind=? AND feedback IN ('reject','ignore') "
            "AND resolved > ? LIMIT 1",
            (device, kind, now - self.cooldown_seconds * 3),
        ).fetchone() is not None

    def _public_decision(self, conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
        result = _safe(row)
        replay = conn.execute("SELECT event_time,summary FROM decision_replays WHERE decision_id=?",
                              (row["id"],)).fetchone()
        if replay:
            result.update(simulation=True, event_time=replay["event_time"], event_summary=replay["summary"])
        return result

    def calibration(self, *, device_id: str, domain: str | None = None) -> list[dict]:
        if not self.path.is_file():
            return []
        try:
            with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
                rows = conn.execute(
                    "SELECT d.kind, c.domain, c.trigger_source, d.feedback, d.feedback_reason, COUNT(*) "
                    "FROM decisions d JOIN decision_calibration c ON c.decision_id=d.id "
                    "WHERE d.device_key=? AND d.feedback IS NOT NULL AND d.resolved>? "
                    "AND (? IS NULL OR c.domain=?) GROUP BY 1,2,3,4,5",
                    (_digest("device", device_id), time.time() - 30 * 86400, domain, domain),
                ).fetchall()
        except sqlite3.Error:
            return []
        groups = {}
        for kind, group, source, feedback, reason, count in rows:
            item = groups.setdefault((kind, group, source), dict(kind=kind, domain=group, trigger_source=source,
                                                               accepted=0, ignored=0, false_alarms=0, rejected=0))
            key = {"accept": "accepted", "ignore": "ignored", "reject": "rejected"}.get(feedback)
            if key:
                item[key] += count
            if feedback == "reject" and reason == "no_need":
                item["false_alarms"] += count
        for item in groups.values():
            total = item["accepted"] + item["rejected"] + item["ignored"]
            rate = (3 + item["accepted"]) / (6 + total)
            item.update(acceptance_rate=item["accepted"] / total, false_alarm_rate=item["false_alarms"] / total,
                        threshold_offset=round(max(-0.07, min(0.12, (0.5 - rate) * 0.25)), 3))
        return list(groups.values())

    def observe(
        self, event: dict[str, Any], context: dict[str, Any], device_state: dict[str, Any],
        *, predict: Predictor | None = None, reward: Reward | None = None,
        simulated_at: datetime | None = None, current_state: Callable[[], dict] | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        event_clock = simulated_at.timestamp() if simulated_at else now
        event_id = event.get("event_id") or event.get("id")
        if (not event_id or not event.get("run_id") or not _trusted_state(event, device_state, event_clock)
                or not _clock_is_recent(event.get("end"), event_clock, 180)):
            return {"status": "silent", "reason": "stale_or_unverified_state"}
        if (event["device_id"] != context.get("device_id") or event["run_id"] != context.get("run_id")):
            return {"status": "silent", "reason": "different_source"}
        device = _digest("device", event["device_id"])
        routine = next(iter(context.get("routine_matches") or []), None)
        trigger_source = "routine" if routine else "intent"
        active = next(iter((context.get("short") or {}).get("sessions") or []), {})
        domain = str(active.get("domain") or event.get("app") or "unknown")[:80]
        key = _digest("event", device, event["run_id"], event_id, event.get("revision") or event["end"], "simulation") if simulated_at else _digest(
            "event", device, event["run_id"], event_id, event.get("revision") or event["end"])
        with self._write() as conn:
            self._expire(conn, now)
            existing = conn.execute("SELECT * FROM decisions WHERE event_key=?", (key,)).fetchone()
            if existing is not None:
                # Keep live deduplication intact. Replay can retry an evaluation after its window expires.
                if not simulated_at or existing["status"] != "silent" or existing["expires"] > now:
                    return self._public_decision(conn, existing)
                conn.execute("DELETE FROM decision_replays WHERE decision_id=?", (existing["id"],))
                conn.execute("DELETE FROM decisions WHERE id=?", (existing["id"],))
            reason = ""
            if device_state.get("screen_on") is False or any(device_state[field] for field in _INTERRUPTIONS):
                reason = "interruption"
            elif not _verified_event(event):
                reason = "unverified_event"
            elif not routine and not _supported_intent(event_id, context):
                reason = "unsupported_intent"
            elif self._cooldown(conn, device, now):
                reason = "cooldown"
            elif conn.execute(
                "SELECT 1 FROM decisions WHERE device_key=? AND status='evaluating' LIMIT 1", (device,),
            ).fetchone():
                return {"status": "silent", "reason": "evaluation_in_progress"}
            decision_id = uuid.uuid4().hex
            conn.execute(
                "INSERT INTO decisions(event_key,id,device_key,created,expires,status,reason) VALUES(?,?,?,?,?,?,?)",
                (key, decision_id, device, now, now + self.expiry_seconds,
                 "silent" if reason else "evaluating", reason),
            )
            if simulated_at:
                conn.execute("INSERT INTO decision_replays VALUES(?,?,?)",
                             (decision_id, event["end"], str(event.get("summary") or "")[:180]))
            if reason:
                row = conn.execute("SELECT * FROM decisions WHERE event_key=?", (key,)).fetchone()
                return self._public_decision(conn, row)

        # The prediction/gate may be slow. There is no SQLite write lock during model inference.
        reason = "no_task"
        accepted: tuple[str, float] | None = None
        probability = None
        try:
            raw = predict(event, context, device_state) if predict is not None else _rules(event, context)
            candidates = [item for item in (raw or []) if isinstance(item, dict) and item.get("kind") in _CATALOG]
            if routine and not candidates:
                candidates = [{"kind": "notes", "session_score": routine["confidence"], "acceptance_score": 0.76}]
            ranked = sorted(candidates[:self.max_candidates], key=lambda item: (
                0.7 * _score(item.get("session_score")) + 0.3 * _score(item.get("preference_score"))
            ), reverse=True)
            if ranked:
                reason = "reward_gate"
                threshold = min(1.0, self.threshold + (0.14 if device_state.get("focused") is True else 0))
                top = ranked[0]
                calibration = next((row for row in self.calibration(device_id=event["device_id"], domain=domain)
                                    if row["kind"] == top["kind"] and row["trigger_source"] == trigger_source), {})
                threshold = max(0.5, min(1, threshold + calibration.get("threshold_offset", 0)))
                top = {**top, "calibration": calibration}
                judged = reward(event, context, top) if reward is not None else top.get("acceptance_score")
                probability = _score(judged.get("acceptance_score") if isinstance(judged, dict) else judged)
                if probability > 0.0 and probability >= threshold:
                    accepted = (top["kind"], probability)
        except Exception:
            # Persist a fixed error code, without user data from an upstream exception.
            reason = "model_unavailable"

        final_state = current_state() if accepted and current_state else device_state
        finished = time.time()
        with self._write() as conn:
            self._expire(conn, finished)
            kind = accepted[0] if accepted else None
            completion_clock = event_clock if simulated_at else finished
            if accepted and (not _trusted_state(event, final_state, completion_clock)
                             or not _clock_is_recent(event.get("end"), completion_clock, 180)):
                reason, accepted = "stale_or_unverified_state", None
            if accepted and (final_state.get("screen_on") is False
                             or any(final_state[field] for field in _INTERRUPTIONS)):
                reason, accepted = "interruption", None
            if accepted and self._cooldown(conn, device, finished, kind):
                reason, accepted = "cooldown", None
            updated = conn.execute(
                "UPDATE decisions SET status=?, reason=?, kind=?, score=?, expires=? "
                "WHERE event_key=? AND status='evaluating'",
                ("push" if accepted else "silent", "passed" if accepted else reason,
                 kind if accepted else None, probability,
                 finished + self.expiry_seconds, key),
            )
            decision = conn.execute("SELECT * FROM decisions WHERE event_key=?", (key,)).fetchone()
            if accepted and updated.rowcount:
                short = context.get("short") or {}
                intent = short.get("dominant_short_term_intent") or {}
                event_ids = _identifiers([event_id, *(intent.get("event_ids") or [])], 8)
                frame_ids = _identifiers([*(intent.get("evidence_frame_ids") or []),
                                         *(event.get("owner_frame_ids") or []),
                                         *((routine or {}).get("evidence_frame_ids") or [])], 24)
                if routine:
                    event_ids = _identifiers([*event_ids, *(routine.get("evidence_event_ids") or [])], 12)
                if not simulated_at:
                    conn.execute("INSERT OR IGNORE INTO decision_calibration VALUES(?,?,?)",
                                 (decision["id"], domain, trigger_source))
                    if routine and routine.get("routine_id"):
                        conn.execute("INSERT INTO decision_routines VALUES(?,?)",
                                     (decision["id"], routine["routine_id"]))
                if event_ids and frame_ids:
                    conn.execute(
                        "INSERT INTO decision_evidence(decision_id, scope_key, event_ids, frame_ids) VALUES (?,?,?,?)",
                        (decision["id"], _digest("scope", event["device_id"], event["run_id"]),
                         json.dumps(event_ids), json.dumps(frame_ids)),
                    )
            return self._public_decision(conn, decision)

    def pending(self, limit: int = 10, *, device_id: str | None = None) -> list[dict[str, Any]]:
        now = time.time()
        if not self.path.is_file():
            return []
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM decisions WHERE status='push' AND feedback IS NULL AND expires>? "
                "AND (? IS NULL OR device_key=?) ORDER BY created DESC LIMIT ?",
                (now, device_id, _digest("device", device_id), min(50, max(1, limit))),
            ).fetchall()
            result = [self._public_decision(conn, row) for row in rows]
            for item in result:
                evidence = conn.execute(
                    "SELECT event_ids,frame_ids FROM decision_evidence WHERE decision_id=? LIMIT 1", (item["id"],),
                ).fetchone()
                if evidence:
                    item["event_ids"] = json.loads(evidence["event_ids"])[:12]
                    item["frame_ids"] = json.loads(evidence["frame_ids"])[:12]
            return result

    def settings(self) -> dict[str, Any]:
        last = None
        if self.path.is_file():
            with closing(sqlite3.connect(self.path, timeout=10)) as conn:
                row = conn.execute("SELECT MAX(created) FROM decisions WHERE status='push'").fetchone()
                last = row[0] if row else None
        now = time.time()
        remaining = max(0.0, (last or 0) + self.cooldown_seconds - now) if last else 0.0
        return {"threshold": self.threshold, "cooldown_seconds": self.cooldown_seconds,
                "last_push_at": last, "cooldown_remaining": round(remaining)}

    def feedback(
        self, decision_id: str, action: str, *, reason: str = "", device_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        if action not in _ACTIONS or reason not in _FEEDBACK_REASONS:
            raise DecisionError("invalid_feedback")
        if (action == "accept" and reason) or (action != "reject" and reason in {"no_need", "wrong_direction"}):
            raise DecisionError("invalid_feedback")
        now = time.time()
        with self._write() as conn:
            self._expire(conn, now)
            row = conn.execute(
                "SELECT d.* FROM decisions d LEFT JOIN decision_evidence e ON e.decision_id=d.id "
                "WHERE d.id=? AND (? IS NULL OR d.device_key=?) "
                "AND (? IS NULL OR e.scope_key IS NULL OR e.scope_key=?)",
                (decision_id, device_id, _digest("device", device_id), run_id, _digest("scope", device_id, run_id)),
            ).fetchone()
            if row is None or row["status"] != "push":
                raise DecisionError("not_found")
            if row["feedback"] is not None:
                if row["feedback"] == action and row["feedback_reason"] == reason:
                    return _safe(row)
                raise DecisionError("already_resolved")
            conn.execute(
                "UPDATE decisions SET feedback=?,feedback_reason=?,resolved=? WHERE id=?",
                (action, reason, now, decision_id),
            )
            return _safe(conn.execute("SELECT * FROM decisions WHERE id=?", (decision_id,)).fetchone())

    def accepted_evidence(self, decision_id: str, *, device_id: str, run_id: str) -> dict[str, list[str]]:
        with closing(sqlite3.connect(self.path, timeout=10)) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT e.event_ids,e.frame_ids FROM decision_evidence e JOIN decisions d ON d.id=e.decision_id "
                "WHERE d.id=? AND d.feedback='accept' AND e.scope_key=?",
                (decision_id, _digest("scope", device_id, run_id)),
            ).fetchone()
        return {"event_ids": json.loads(row["event_ids"]), "frame_ids": json.loads(row["frame_ids"])} if row else {}

    def mark_evidence_used(
        self, decision_id: str, *, device_id: str, run_id: str,
        event_ids: list[str], frame_ids: list[str],
    ) -> None:
        if not event_ids or not frame_ids:
            return
        scope = _digest("scope", device_id, run_id)
        with self._write() as conn:
            row = conn.execute(
                "SELECT e.event_ids,e.frame_ids FROM decision_evidence e JOIN decisions d ON d.id=e.decision_id "
                "WHERE d.id=? AND d.feedback='accept' AND e.scope_key=? AND e.verified_at IS NULL",
                (decision_id, scope),
            ).fetchone()
            if (not row or not set(event_ids) <= set(json.loads(row["event_ids"]))
                    or not set(frame_ids) <= set(json.loads(row["frame_ids"]))):
                return
            conn.execute(
                "UPDATE decision_evidence SET verified_at=?,verified_event_ids=?,verified_frame_ids=? "
                "WHERE decision_id=? AND scope_key=?",
                (time.time(), json.dumps(event_ids), json.dumps(frame_ids), decision_id, scope),
            )

    def routine_feedback(self) -> dict[str, list[str]]:
        if not self.path.is_file():
            return {}
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='decision_routines'").fetchone():
                return {}
            rows = conn.execute(
                "SELECT r.routine_id,d.feedback FROM decision_routines r JOIN decisions d ON d.id=r.decision_id "
                "WHERE d.status='push' AND d.feedback IS NOT NULL ORDER BY d.resolved,d.id"
            ).fetchall()
        result: dict[str, list[str]] = {}
        for routine_id, action in rows:
            result.setdefault(routine_id, []).append(action)
        return result

    def verified_outcomes(self, *, device_id: str, run_id: str) -> list[dict[str, Any]]:
        with closing(sqlite3.connect(self.path, timeout=10)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT d.id,d.kind,d.resolved,d.feedback,e.verified_at,"
                "COALESCE(e.verified_event_ids,e.event_ids) event_ids,"
                "COALESCE(e.verified_frame_ids,e.frame_ids) frame_ids "
                "FROM decision_evidence e JOIN decisions d ON d.id=e.decision_id "
                "WHERE e.scope_key=? AND ((e.verified_at IS NOT NULL AND d.feedback='accept') OR "
                "(d.feedback='reject' AND d.feedback_reason='wrong_direction' AND "
                "EXISTS (SELECT 1 FROM decision_calibration c WHERE c.decision_id=d.id))) "
                "ORDER BY d.resolved,d.id",
                (_digest("scope", device_id, run_id),),
            ).fetchall()
        return [{
            "id": row["id"], "kind": row["kind"], "resolved": row["resolved"], "verified_at": row["verified_at"],
            "feedback": row["feedback"], "event_ids": json.loads(row["event_ids"]),
            "frame_ids": json.loads(row["frame_ids"]),
        } for row in rows]

    def metrics(self, *, device_id: str | None = None) -> dict[str, int]:
        now = time.time()
        with self._write() as conn:
            self._expire(conn, now)
            rows = conn.execute(
                "SELECT d.status,d.feedback,d.feedback_reason,COUNT(*) AS count,"
                "COUNT(e.verified_at) AS verified FROM decisions d "
                "LEFT JOIN decision_evidence e ON e.decision_id=d.id "
                "WHERE (? IS NULL OR d.device_key=?) GROUP BY d.status,d.feedback,d.feedback_reason",
                (device_id, _digest("device", device_id)),
            )
            metrics = {"pushed": 0, "silent": 0, "accepted": 0, "rejected": 0, "ignored": 0,
                       "CD": 0, "FD": 0, "wrong_direction": 0}
            for row in rows:
                count = row["count"]
                if row["status"] == "silent":
                    metrics["silent"] += count
                elif row["status"] == "push":
                    metrics["pushed"] += count
                action = row["feedback"]
                if action == "accept":
                    metrics["accepted"] += count
                    metrics["CD"] += row["verified"]
                elif action == "reject":
                    metrics["rejected"] += count
                    if row["feedback_reason"] == "no_need":
                        metrics["FD"] += count
                    elif row["feedback_reason"] == "wrong_direction":
                        metrics["wrong_direction"] += count
                elif action == "ignore":
                    metrics["ignored"] += count
            return metrics


_BLANK_LINE = object()


def load_cases(text: str, *, jsonl: bool = False) -> list[Any]:
    """Read the two supported dataset formats without losing JSONL line numbers."""
    if jsonl:
        rows = []
        for number, line in enumerate(text.splitlines(), 1):
            try:
                rows.append(json.loads(line) if line.strip() else _BLANK_LINE)
            except json.JSONDecodeError as exc:
                raise ValueError(f"第 {number} 行 JSON 格式错误：{exc.msg}") from exc
        return rows
    raw = json.loads(text)
    rows = raw.get("cases") if isinstance(raw, dict) else raw
    if not isinstance(rows, list):
        raise ValueError('数据集需要 JSON 数组或 {"cases": [...]}')
    return rows


def evaluate(rows: list[Any]) -> dict[str, Any]:
    """Distinguish labeled silence from unknown need and report invalid labels."""
    counts = {"CD": 0, "NR": 0, "MN": 0, "FD": 0, "wrong_direction": 0, "unlabeled": 0}
    invalid = []
    total = 0
    for number, row in enumerate(rows, 1):
        if row is _BLANK_LINE:
            continue
        total += 1
        errors = {}
        if not isinstance(row, dict):
            errors["row"] = "必须是 JSON 对象"
        else:
            predicted, needed, accepted = row.get("pushed"), row.get("needed"), row.get("accepted")
            for key in ("pushed", "needed"):
                if type(row.get(key)) is not bool:
                    errors[key] = "必须提供布尔值 true 或 false"
            if (predicted is True and needed is True or "accepted" in row) and type(accepted) is not bool:
                errors["accepted"] = "必须提供布尔值 true 或 false"
        if errors:
            label = "unlabeled"
            if len(invalid) < 10:
                invalid.append({"line": number, "fields": errors})
        elif predicted:
            label = ("CD" if accepted else "wrong_direction") if needed else "FD"
        else:
            label = "MN" if needed else "NR"
        counts[label] += 1

    def rate(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    cd, fd, mn, wrong = (counts[key] for key in ("CD", "FD", "MN", "wrong_direction"))
    return {
        **counts, "total": total, "total_labeled": total - counts["unlabeled"],
        "false_alarm_rate": rate(fd, fd + counts["NR"]),
        "precision": rate(cd, cd + fd + wrong), "recall": rate(cd, cd + mn + wrong),
        "f1": rate(2 * cd, 2 * cd + fd + mn + 2 * wrong),
        "direction_accuracy": rate(cd, cd + wrong), "invalid_rows": invalid,
    }
