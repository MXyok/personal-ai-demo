"""SQLite 存储层：schema、迁移与仓储操作。"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from episodic_memory.util import json_dumps, now_iso, new_id

SCHEMA_VERSION = "1"

RELATION_TYPES = {"BEFORE", "AFTER", "CONTAINS", "RELATED_TO", "OVERLAPS"}

_DDL = """
CREATE TABLE IF NOT EXISTS schema_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS screenshots(
    screenshot_id TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL UNIQUE,
    image_path TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    captured_at TEXT NOT NULL,
    captured_epoch REAL NOT NULL,
    device_id TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'archive',
    status TEXT NOT NULL DEFAULT 'PENDING',
    error TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS screenshots_time ON screenshots(captured_epoch);
CREATE INDEX IF NOT EXISTS screenshots_status ON screenshots(status);

CREATE TABLE IF NOT EXISTS understandings(
    screenshot_id TEXT PRIMARY KEY REFERENCES screenshots(screenshot_id) ON DELETE CASCADE,
    app_name TEXT NOT NULL DEFAULT '',
    page TEXT NOT NULL DEFAULT '',
    activity_type TEXT NOT NULL DEFAULT '',
    activity_description TEXT NOT NULL DEFAULT '',
    topics_json TEXT NOT NULL DEFAULT '[]',
    entities_json TEXT NOT NULL DEFAULT '[]',
    content_summary TEXT NOT NULL DEFAULT '',
    visible_text TEXT NOT NULL DEFAULT '',
    visual_description TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL DEFAULT 0,
    model TEXT NOT NULL DEFAULT '',
    prompt_version TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS screenshot_entities(
    screenshot_id TEXT NOT NULL REFERENCES screenshots(screenshot_id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    norm TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'entity',
    PRIMARY KEY(screenshot_id, norm, kind)
);
CREATE INDEX IF NOT EXISTS shot_entity_norm ON screenshot_entities(norm, kind);
CREATE INDEX IF NOT EXISTS shot_entity_name ON screenshot_entities(name);

CREATE TABLE IF NOT EXISTS screenshot_apps(
    screenshot_id TEXT NOT NULL REFERENCES screenshots(screenshot_id) ON DELETE CASCADE,
    app TEXT NOT NULL,
    PRIMARY KEY(screenshot_id, app)
);
CREATE INDEX IF NOT EXISTS shot_app ON screenshot_apps(app);

CREATE TABLE IF NOT EXISTS screenshot_activities(
    screenshot_id TEXT NOT NULL REFERENCES screenshots(screenshot_id) ON DELETE CASCADE,
    activity TEXT NOT NULL,
    PRIMARY KEY(screenshot_id, activity)
);
CREATE INDEX IF NOT EXISTS shot_activity ON screenshot_activities(activity);

CREATE VIRTUAL TABLE IF NOT EXISTS screenshot_fts USING fts5(
    screenshot_id UNINDEXED,
    text,
    tokenize = 'unicode61'
);

CREATE TABLE IF NOT EXISTS screenshot_vectors(
    screenshot_id TEXT PRIMARY KEY REFERENCES screenshots(screenshot_id) ON DELETE CASCADE,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    model TEXT NOT NULL,
    identity TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS query_sessions(
    query_id TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    query_type TEXT NOT NULL DEFAULT '',
    time_range_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'running',
    answer TEXT NOT NULL DEFAULT '',
    sufficient INTEGER NOT NULL DEFAULT 0,
    gaps_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    finished_at TEXT,
    meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS retrieval_rounds(
    query_id TEXT NOT NULL REFERENCES query_sessions(query_id) ON DELETE CASCADE,
    round_no INTEGER NOT NULL,
    queries_json TEXT NOT NULL,
    stats_json TEXT NOT NULL DEFAULT '{}',
    decision_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    PRIMARY KEY(query_id, round_no)
);

CREATE TABLE IF NOT EXISTS retrieval_hits(
    query_id TEXT NOT NULL REFERENCES query_sessions(query_id) ON DELETE CASCADE,
    screenshot_id TEXT NOT NULL REFERENCES screenshots(screenshot_id) ON DELETE CASCADE,
    first_round INTEGER NOT NULL,
    channels_json TEXT NOT NULL DEFAULT '[]',
    score REAL NOT NULL DEFAULT 0,
    origin TEXT NOT NULL DEFAULT 'hit',
    first_seen_epoch REAL NOT NULL,
    PRIMARY KEY(query_id, screenshot_id)
);

CREATE TABLE IF NOT EXISTS events(
    event_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    query_id TEXT,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    start_time TEXT NOT NULL,
    end_time TEXT NOT NULL,
    start_epoch REAL NOT NULL,
    end_epoch REAL NOT NULL,
    confidence REAL NOT NULL DEFAULT 0,
    parent_event_id TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    model TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    meta_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS events_query ON events(query_id);
CREATE INDEX IF NOT EXISTS events_kind_time ON events(kind, start_epoch);

CREATE TABLE IF NOT EXISTS event_screenshots(
    event_id TEXT NOT NULL REFERENCES events(event_id) ON DELETE CASCADE,
    screenshot_id TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'evidence',
    position INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(event_id, screenshot_id)
);
CREATE INDEX IF NOT EXISTS event_shot_by_shot ON event_screenshots(screenshot_id);

CREATE TABLE IF NOT EXISTS event_entities(
    event_id TEXT NOT NULL REFERENCES events(event_id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    norm TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'entity',
    PRIMARY KEY(event_id, norm, kind)
);
CREATE INDEX IF NOT EXISTS event_entity_norm ON event_entities(norm, kind);

CREATE TABLE IF NOT EXISTS event_activities(
    event_id TEXT NOT NULL REFERENCES events(event_id) ON DELETE CASCADE,
    activity TEXT NOT NULL,
    PRIMARY KEY(event_id, activity)
);

CREATE TABLE IF NOT EXISTS event_apps(
    event_id TEXT NOT NULL REFERENCES events(event_id) ON DELETE CASCADE,
    app TEXT NOT NULL,
    PRIMARY KEY(event_id, app)
);

CREATE TABLE IF NOT EXISTS event_relations(
    relation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    from_event TEXT NOT NULL REFERENCES events(event_id) ON DELETE CASCADE,
    to_event TEXT NOT NULL REFERENCES events(event_id) ON DELETE CASCADE,
    relation TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0,
    evidence_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    UNIQUE(from_event, to_event, relation)
);

CREATE VIRTUAL TABLE IF NOT EXISTS event_fts USING fts5(
    event_id UNINDEXED,
    text,
    tokenize = 'unicode61'
);

CREATE TABLE IF NOT EXISTS event_vectors(
    event_id TEXT PRIMARY KEY REFERENCES events(event_id) ON DELETE CASCADE,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    model TEXT NOT NULL,
    identity TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_calls(
    call_id INTEGER PRIMARY KEY AUTOINCREMENT,
    query_id TEXT,
    stage TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_sha TEXT NOT NULL,
    response_text TEXT NOT NULL DEFAULT '',
    parsed_ok INTEGER NOT NULL DEFAULT 0,
    error TEXT NOT NULL DEFAULT '',
    elapsed_ms REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS llm_calls_query ON llm_calls(query_id, stage);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(_DDL)
    conn.execute(
        "INSERT INTO schema_meta(key, value) VALUES('schema_version', ?)"
        " ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (SCHEMA_VERSION,),
    )
    conn.commit()


def reset_db(path: str | Path) -> None:
    """显式重建：删除数据库文件（调用方必须确认）。"""
    target = Path(path)
    for suffix in ("", "-wal", "-shm"):
        item = Path(str(target) + suffix)
        if item.exists():
            item.unlink()


def _json_load(value: str, default: Any) -> Any:
    try:
        return json.loads(value) if value else default
    except (TypeError, ValueError):
        return default


class Repository:
    """所有业务表读写都从这里走，保证事务边界清晰。"""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    # ------------------------------------------------------------------ 事务
    @contextmanager
    def transaction(self, *, commit: bool = True) -> Iterator[sqlite3.Connection]:
        try:
            yield self.conn
            if commit:
                self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    # ------------------------------------------------------------------ 截图
    def upsert_screenshot(self, record: dict[str, Any], *, commit: bool = True) -> None:
        stamp = now_iso()
        self.conn.execute(
            "INSERT INTO screenshots(screenshot_id, sha256, image_path, rel_path, captured_at,"
            " captured_epoch, device_id, source, status, error, created_at, updated_at)"
            " VALUES(:screenshot_id, :sha256, :image_path, :rel_path, :captured_at,"
            " :captured_epoch, :device_id, :source, :status, :error, :created_at, :updated_at)"
            " ON CONFLICT(screenshot_id) DO UPDATE SET image_path=excluded.image_path,"
            " rel_path=excluded.rel_path, captured_at=excluded.captured_at,"
            " captured_epoch=excluded.captured_epoch, updated_at=excluded.updated_at",
            {**record, "error": record.get("error", ""), "created_at": stamp, "updated_at": stamp},
        )
        if commit:
            self.conn.commit()

    def get_screenshot(self, screenshot_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM screenshots WHERE screenshot_id = ?", (screenshot_id,)
        ).fetchone()
        return dict(row) if row else None

    def find_by_sha(self, sha256: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM screenshots WHERE sha256 = ?", (sha256,)
        ).fetchone()
        return dict(row) if row else None

    def iter_screenshots(
        self,
        *,
        limit: int = 0,
        since: str | None = None,
        until: str | None = None,
        status: str | None = None,
        with_understanding: bool | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if since:
            clauses.append("captured_at >= ?")
            params.append(since)
        if until:
            clauses.append("captured_at <= ?")
            params.append(until)
        if status:
            clauses.append("status = ?")
            params.append(status)
        if with_understanding is True:
            clauses.append("screenshot_id IN (SELECT screenshot_id FROM understandings)")
        elif with_understanding is False:
            clauses.append("screenshot_id NOT IN (SELECT screenshot_id FROM understandings)")
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = "SELECT * FROM screenshots" + where + " ORDER BY captured_epoch ASC"
        if limit and limit > 0:
            sql += f" LIMIT {int(limit)}"
        return [dict(row) for row in self.conn.execute(sql, params)]

    def set_status(self, screenshot_id: str, status: str, error: str = "",
                   *, commit: bool = True) -> None:
        self.conn.execute(
            "UPDATE screenshots SET status=?, error=?, updated_at=? WHERE screenshot_id=?",
            (status, error[:500], now_iso(), screenshot_id),
        )
        if commit:
            self.conn.commit()

    def count_screenshots(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM screenshots").fetchone()[0])

    # ------------------------------------------------------------------ 理解
    def save_understanding(self, item: dict[str, Any], *, commit: bool = True) -> None:
        payload = {
            "screenshot_id": item["screenshot_id"],
            "app_name": item.get("app_name") or "",
            "page": item.get("page") or "",
            "activity_type": item.get("activity_type") or "",
            "activity_description": item.get("activity_description") or "",
            "topics_json": json_dumps(item.get("topics") or []),
            "entities_json": json_dumps(item.get("entities") or []),
            "content_summary": item.get("content_summary") or "",
            "visible_text": (item.get("visible_text") or "")[:8000],
            "visual_description": item.get("visual_description") or "",
            "confidence": float(item.get("confidence") or 0.0),
            "model": item.get("model") or "",
            "prompt_version": item.get("prompt_version") or "",
            "source": item.get("source") or "",
            "created_at": now_iso(),
        }
        with self.transaction(commit=commit) as conn:
            conn.execute(
                "INSERT INTO understandings(screenshot_id, app_name, page, activity_type,"
                " activity_description, topics_json, entities_json, content_summary,"
                " visible_text, visual_description, confidence, model, prompt_version, source,"
                " created_at) VALUES(:screenshot_id, :app_name, :page, :activity_type,"
                " :activity_description, :topics_json, :entities_json, :content_summary,"
                " :visible_text, :visual_description, :confidence, :model, :prompt_version,"
                " :source, :created_at)"
                " ON CONFLICT(screenshot_id) DO UPDATE SET app_name=excluded.app_name,"
                " page=excluded.page, activity_type=excluded.activity_type,"
                " activity_description=excluded.activity_description,"
                " topics_json=excluded.topics_json, entities_json=excluded.entities_json,"
                " content_summary=excluded.content_summary, visible_text=excluded.visible_text,"
                " visual_description=excluded.visual_description, confidence=excluded.confidence,"
                " model=excluded.model, prompt_version=excluded.prompt_version,"
                " source=excluded.source, created_at=excluded.created_at",
                payload,
            )
            conn.execute(
                "DELETE FROM screenshot_entities WHERE screenshot_id=?", (item["screenshot_id"],)
            )
            conn.execute(
                "DELETE FROM screenshot_apps WHERE screenshot_id=?", (item["screenshot_id"],)
            )
            conn.execute(
                "DELETE FROM screenshot_activities WHERE screenshot_id=?", (item["screenshot_id"],)
            )
            for entity in item.get("entities") or []:
                conn.execute(
                    "INSERT OR IGNORE INTO screenshot_entities(screenshot_id, name, norm, kind)"
                    " VALUES(?, ?, ?, ?)",
                    (item["screenshot_id"], entity["name"], entity["norm"],
                     entity.get("kind") or "entity"),
                )
            app = item.get("app_name")
            if app:
                conn.execute(
                    "INSERT OR IGNORE INTO screenshot_apps(screenshot_id, app) VALUES(?, ?)",
                    (item["screenshot_id"], app),
                )
            activity = item.get("activity_type")
            if activity:
                conn.execute(
                    "INSERT OR IGNORE INTO screenshot_activities(screenshot_id, activity)"
                    " VALUES(?, ?)",
                    (item["screenshot_id"], activity),
                )

    def get_understanding(self, screenshot_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM understandings WHERE screenshot_id=?", (screenshot_id,)
        ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["topics"] = _json_load(item.pop("topics_json"), [])
        item["entities"] = _json_load(item.pop("entities_json"), [])
        return item

    def screenshot_entities(self, screenshot_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT name, norm, kind FROM screenshot_entities WHERE screenshot_id=?",
            (screenshot_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def screenshot_apps(self, screenshot_id: str) -> list[str]:
        rows = self.conn.execute(
            "SELECT app FROM screenshot_apps WHERE screenshot_id=?", (screenshot_id,)
        ).fetchall()
        return [row[0] for row in rows]

    # ------------------------------------------------------------------ 查询会话
    def create_query(self, question: str, query_type: str = "", time_range: dict | None = None,
                     meta: dict | None = None) -> str:
        query_id = new_id("q")
        self.conn.execute(
            "INSERT INTO query_sessions(query_id, question, query_type, time_range_json, status,"
            " created_at, meta_json) VALUES(?, ?, ?, ?, 'running', ?, ?)",
            (query_id, question, query_type, json_dumps(time_range or {}), now_iso(),
             json_dumps(meta or {})),
        )
        self.conn.commit()
        return query_id

    def finish_query(self, query_id: str, *, answer: str, sufficient: bool,
                     gaps: Sequence[str], status: str = "done", meta: dict | None = None) -> None:
        self.conn.execute(
            "UPDATE query_sessions SET status=?, answer=?, sufficient=?, gaps_json=?,"
            " finished_at=?, meta_json=? WHERE query_id=?",
            (status, answer, 1 if sufficient else 0, json_dumps(list(gaps)), now_iso(),
             json_dumps(meta or {}), query_id),
        )
        self.conn.commit()

    def update_query_plan(self, query_id: str, query_type: str,
                          time_range: dict | None, plan: dict) -> None:
        self.conn.execute(
            "UPDATE query_sessions SET query_type=?, time_range_json=?, meta_json=?"
            " WHERE query_id=?",
            (query_type, json_dumps(time_range or {}), json_dumps({"plan": plan}), query_id),
        )
        self.conn.commit()

    def get_query(self, query_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM query_sessions WHERE query_id=?", (query_id,)
        ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["time_range"] = _json_load(item.pop("time_range_json"), {})
        item["gaps"] = _json_load(item.pop("gaps_json"), [])
        item["meta"] = _json_load(item.pop("meta_json"), {})
        return item

    def save_round(self, query_id: str, round_no: int, queries: list[dict], stats: dict,
                   decision: dict) -> None:
        self.conn.execute(
            "INSERT INTO retrieval_rounds(query_id, round_no, queries_json, stats_json,"
            " decision_json, created_at) VALUES(?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(query_id, round_no) DO UPDATE SET queries_json=excluded.queries_json,"
            " stats_json=excluded.stats_json, decision_json=excluded.decision_json",
            (query_id, round_no, json_dumps(queries), json_dumps(stats),
             json_dumps(decision), now_iso()),
        )
        self.conn.commit()

    def add_hits(self, query_id: str, round_no: int, hits: Iterable[dict[str, Any]]) -> None:
        with self.transaction() as conn:
            for hit in hits:
                conn.execute(
                    "INSERT INTO retrieval_hits(query_id, screenshot_id, first_round,"
                    " channels_json, score, origin, first_seen_epoch)"
                    " VALUES(?, ?, ?, ?, ?, ?, ?)"
                    " ON CONFLICT(query_id, screenshot_id) DO UPDATE SET"
                    " channels_json=excluded.channels_json, score=excluded.score,"
                    " origin=excluded.origin, first_round=MIN(first_round, excluded.first_round)",
                    (query_id, hit["screenshot_id"], round_no,
                     json_dumps(sorted(set(hit.get("channels") or []))),
                     float(hit.get("score") or 0.0), hit.get("origin") or "hit",
                     float(hit.get("epoch") or 0.0)),
                )

    def get_hits(self, query_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM retrieval_hits WHERE query_id=? ORDER BY first_round, score DESC",
            (query_id,),
        ).fetchall()
        items = []
        for row in rows:
            item = dict(row)
            item["channels"] = _json_load(item.pop("channels_json"), [])
            items.append(item)
        return items

    # ------------------------------------------------------------------ 事件
    def insert_event(self, event: dict[str, Any], screenshots: Sequence[tuple[str, str, int]],
                     entities: Iterable[dict[str, Any]] = (),
                     activities: Iterable[str] = (), apps: Iterable[str] = ()) -> None:
        stamp = now_iso()
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO events(event_id, kind, query_id, title, summary, start_time,"
                " end_time, start_epoch, end_epoch, confidence, parent_event_id, status, model,"
                " created_at, updated_at, meta_json) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,"
                " ?, ?, ?)",
                (event["event_id"], event["kind"], event.get("query_id"),
                 event["title"], event["summary"], event["start_time"], event["end_time"],
                 float(event["start_epoch"]), float(event["end_epoch"]),
                 float(event.get("confidence") or 0.0), event.get("parent_event_id"),
                 event.get("status") or "active", event.get("model") or "", stamp, stamp,
                 json_dumps(event.get("meta") or {})),
            )
            for position, (screenshot_id, role, _index) in enumerate(screenshots):
                conn.execute(
                    "INSERT OR IGNORE INTO event_screenshots(event_id, screenshot_id, role,"
                    " position) VALUES(?, ?, ?, ?)",
                    (event["event_id"], screenshot_id, role, position),
                )
            for entity in entities:
                conn.execute(
                    "INSERT OR IGNORE INTO event_entities(event_id, name, norm, kind)"
                    " VALUES(?, ?, ?, ?)",
                    (event["event_id"], entity["name"], entity["norm"],
                     entity.get("kind") or "entity"),
                )
            for activity in activities:
                conn.execute(
                    "INSERT OR IGNORE INTO event_activities(event_id, activity) VALUES(?, ?)",
                    (event["event_id"], activity),
                )
            for app in apps:
                conn.execute(
                    "INSERT OR IGNORE INTO event_apps(event_id, app) VALUES(?, ?)",
                    (event["event_id"], app),
                )

    def add_relation(self, from_event: str, to_event: str, relation: str,
                     confidence: float, evidence: dict | None = None) -> None:
        if relation not in RELATION_TYPES:
            raise ValueError(f"未知事件关系：{relation}")
        self.conn.execute(
            "INSERT OR IGNORE INTO event_relations(from_event, to_event, relation, confidence,"
            " evidence_json, created_at) VALUES(?, ?, ?, ?, ?, ?)",
            (from_event, to_event, relation, confidence, json_dumps(evidence or {}), now_iso()),
        )
        self.conn.commit()

    def get_event(self, event_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM events WHERE event_id=?", (event_id,)).fetchone()
        return self._event_row(row) if row else None

    def events_for_query(self, query_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM events WHERE query_id=? ORDER BY start_epoch", (query_id,)
        ).fetchall()
        return [self._event_row(row) for row in rows]

    def event_screenshots(self, event_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT es.screenshot_id, es.role, es.position, s.captured_at, s.rel_path,"
            " s.image_path, u.content_summary, u.app_name"
            " FROM event_screenshots es JOIN screenshots s ON s.screenshot_id=es.screenshot_id"
            " LEFT JOIN understandings u ON u.screenshot_id=es.screenshot_id"
            " WHERE es.event_id=? ORDER BY es.position",
            (event_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def event_entities(self, event_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT name, norm, kind FROM event_entities WHERE event_id=?", (event_id,)
        ).fetchall()
        return [dict(row) for row in rows]

    def event_relations(self, event_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM event_relations WHERE from_event=? OR to_event=?",
            (event_id, event_id),
        ).fetchall()
        return [dict(row) for row in rows]

    def mark_stale_queries(self, before: str) -> int:
        cursor = self.conn.execute(
            "UPDATE query_sessions SET status='interrupted', finished_at=?"
            " WHERE status='running' AND created_at < ?", (now_iso(), before),
        )
        self.conn.commit()
        return cursor.rowcount

    def persistent_events(self, limit: int = 500) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM events WHERE kind='persistent' AND status='active'"
            " ORDER BY start_epoch DESC LIMIT ?", (limit,),
        ).fetchall()
        return [self._event_row(row) for row in rows]

    @staticmethod
    def _event_row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["meta"] = _json_load(item.pop("meta_json"), {})
        return item

    # ------------------------------------------------------------------ 审计
    def log_call(self, *, query_id: str | None, stage: str, model: str, prompt_sha: str,
                 response: str, parsed_ok: bool, error: str, elapsed_ms: float) -> None:
        self.conn.execute(
            "INSERT INTO llm_calls(query_id, stage, model, prompt_sha, response_text,"
            " parsed_ok, error, elapsed_ms, created_at) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (query_id, stage, model, prompt_sha, (response or "")[:6000],
             1 if parsed_ok else 0, error[:500], elapsed_ms, now_iso()),
        )
        self.conn.commit()

    def call_summary(self, query_id: str | None = None) -> dict[str, Any]:
        where = " WHERE query_id=?" if query_id else ""
        params = (query_id,) if query_id else ()
        row = self.conn.execute(
            "SELECT COUNT(*) AS calls, COALESCE(SUM(elapsed_ms),0) AS elapsed_ms,"
            " COALESCE(SUM(parsed_ok),0) AS parsed_ok FROM llm_calls" + where, params,
        ).fetchone()
        return dict(row)

    # ------------------------------------------------------------------ 索引重建
    def clear_derived_indexes(self) -> None:
        with self.transaction() as conn:
            conn.execute("DELETE FROM screenshot_fts")
            conn.execute("DELETE FROM screenshot_vectors")
            conn.execute("DELETE FROM event_fts")
            conn.execute("DELETE FROM event_vectors")


__all__ = ["RELATION_TYPES", "SCHEMA_VERSION", "Repository", "connect", "init_db",
           "reset_db"]


def sync_counts(path: Path) -> dict[str, Any]:
    """Read episodic watermarks without initializing or changing the database."""
    if not path.is_file():
        return {"available": False, "screenshots": 0, "events": 0}
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.2)) as conn:
            conn.execute("BEGIN")
            counts = {
                "screenshots": conn.execute("SELECT COUNT(*) FROM screenshots").fetchone()[0],
                "events": conn.execute("SELECT COUNT(*) FROM events WHERE status='active'").fetchone()[0],
            }
    except sqlite3.Error:
        return {"available": False, "screenshots": 0, "events": 0}
    return {"available": True, **counts}
