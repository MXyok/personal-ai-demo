"""检索库（派生数据、会话、请求、SSE、引用、反馈、审计）的 SQLite 存储。

源事件库是只读的；这里的 ``retrieval.sqlite3`` 是唯一写入位置。迁移按版本号
顺序执行，外键开启，WAL 模式，所有模型/网络调用都在数据库事务之外完成。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 2


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:20]}"


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def connect(path: str | Path, *, readonly: bool = False) -> sqlite3.Connection:
    target = Path(path)
    if not readonly:
        target.parent.mkdir(parents=True, exist_ok=True)
    uri = f"file:{target}?mode={'ro' if readonly else 'rwc'}"
    conn = sqlite3.connect(uri, uri=True, timeout=20.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=15000")
    if not readonly:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    return conn


_DDL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL,
    checksum TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS index_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS units (
    unit_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    fact_ids_json TEXT NOT NULL,
    frame_ids_json TEXT NOT NULL,
    observed_time TEXT NOT NULL,
    observed_ts REAL NOT NULL,
    seq INTEGER NOT NULL,
    actor_role TEXT NOT NULL DEFAULT 'unknown',
    action TEXT NOT NULL DEFAULT '',
    action_norm TEXT NOT NULL DEFAULT '',
    result_state TEXT NOT NULL DEFAULT '',
    app TEXT NOT NULL DEFAULT '',
    search_text TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    state_version INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_units_event ON units(run_id, event_id);
CREATE INDEX IF NOT EXISTS idx_units_time ON units(observed_ts);

CREATE VIRTUAL TABLE IF NOT EXISTS units_fts USING fts5(
    unit_id UNINDEXED,
    text,
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS unit_entities (
    unit_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    value_norm TEXT NOT NULL,
    value_raw TEXT NOT NULL,
    PRIMARY KEY (unit_id, kind, value_norm)
);
CREATE INDEX IF NOT EXISTS idx_unit_entities_value ON unit_entities(value_norm);

CREATE TABLE IF NOT EXISTS unit_embeddings (
    unit_id TEXT NOT NULL,
    identity TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (unit_id, identity)
);

CREATE TABLE IF NOT EXISTS source_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    request_id TEXT,
    source_identity TEXT NOT NULL,
    source_path TEXT NOT NULL,
    stream_id TEXT,
    device_id TEXT,
    run_id TEXT,
    state_version INTEGER,
    observed_seq INTEGER,
    stable_seq INTEGER,
    data_start TEXT,
    data_end TEXT,
    captured_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS event_versions (
    event_version_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    source_state_version INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_event_versions_event ON event_versions(run_id, event_id);

CREATE TABLE IF NOT EXISTS evidence_versions (
    evidence_version_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    frame_id TEXT NOT NULL,
    seq INTEGER,
    capture_time TEXT,
    capture_utc TEXT,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER,
    media_type TEXT,
    source_path TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (run_id, frame_id, sha256)
);

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    message_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user','assistant','system')),
    content TEXT NOT NULL,
    source_kind TEXT NOT NULL DEFAULT '',
    request_id TEXT,
    reply_to TEXT,
    claims_json TEXT,
    citations_json TEXT,
    verification_status TEXT NOT NULL DEFAULT '',
    answer_version TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, created_at);

CREATE TABLE IF NOT EXISTS query_requests (
    request_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
    client_request_id TEXT NOT NULL,
    question TEXT NOT NULL,
    timezone TEXT NOT NULL,
    now_iso TEXT NOT NULL,
    explicit_filters_json TEXT NOT NULL DEFAULT '{}',
    reference_json TEXT NOT NULL DEFAULT '{}',
    plan_json TEXT,
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued','running','clarifying','done','error','canceled','interrupted')),
    stage TEXT NOT NULL DEFAULT 'queued',
    source_snapshot_id TEXT,
    query_snapshot_id TEXT,
    user_message_id TEXT,
    assistant_message_id TEXT,
    rerun_of TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    error_code TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    cards_at TEXT,
    answer_at TEXT,
    finished_at TEXT,
    UNIQUE (conversation_id, client_request_id)
);
CREATE INDEX IF NOT EXISTS idx_requests_conversation ON query_requests(conversation_id, created_at);

CREATE TABLE IF NOT EXISTS request_events (
    request_id TEXT NOT NULL REFERENCES query_requests(request_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (request_id, seq)
);

CREATE TABLE IF NOT EXISTS query_snapshots (
    query_snapshot_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL REFERENCES query_requests(request_id) ON DELETE CASCADE,
    intent TEXT NOT NULL,
    filters_json TEXT NOT NULL,
    source_snapshot_id TEXT,
    cards_json TEXT NOT NULL,
    total_hits INTEGER NOT NULL DEFAULT 0,
    count_status TEXT NOT NULL DEFAULT 'exact',
    ranking TEXT NOT NULL DEFAULT '',
    coverage_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    feedback_id TEXT PRIMARY KEY,
    conversation_id TEXT REFERENCES conversations(conversation_id) ON DELETE SET NULL,
    request_id TEXT REFERENCES query_requests(request_id) ON DELETE SET NULL,
    message_id TEXT,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL,
    comment TEXT NOT NULL DEFAULT '',
    suggested_text TEXT NOT NULL DEFAULT '',
    original_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending','reviewed','rejected')),
    resolution TEXT,
    created_at TEXT NOT NULL,
    resolved_at TEXT
);

CREATE TABLE IF NOT EXISTS layered_query_refs (
    request_id TEXT NOT NULL REFERENCES query_requests(request_id) ON DELETE CASCADE,
    device_id TEXT NOT NULL, run_id TEXT NOT NULL, kind TEXT NOT NULL, ref_key TEXT NOT NULL,
    label TEXT NOT NULL, version INTEGER,
    PRIMARY KEY(request_id,kind,ref_key)
);
CREATE INDEX IF NOT EXISTS layered_query_refs_scope ON layered_query_refs(device_id,run_id);
CREATE INDEX IF NOT EXISTS query_feedback_request ON feedback(request_id,created_at);

CREATE TABLE IF NOT EXISTS retrieval_audit (
    audit_id TEXT PRIMARY KEY,
    request_id TEXT REFERENCES query_requests(request_id) ON DELETE SET NULL,
    stage TEXT NOT NULL,
    details_json TEXT NOT NULL,
    elapsed_ms INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
"""


def _checksum(sql: str) -> str:
    return hashlib.sha256(sql.encode("utf-8")).hexdigest()


def init_db(path: str | Path) -> None:
    """幂等创建/迁移检索库。并发启动时用 BEGIN IMMEDIATE 串行化。"""
    conn = connect(path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL, checksum TEXT NOT NULL)"
        )
        row = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
        applied = int(row[0] or 0) if row else 0
        if applied < SCHEMA_VERSION:
            for statement in _split_sql(_DDL):
                conn.execute(statement)
            if applied < 2:
                conn.execute("""
                    INSERT OR IGNORE INTO layered_query_refs
                    SELECT q.request_id,s.device_id,s.run_id,
                           CASE WHEN json_extract(c.value,'$.lupe_dimension')='routine' THEN 'lupe_routine'
                                ELSE 'lupe_preference' END,
                           json_extract(c.value,'$.lupe_key'),
                           COALESCE(json_extract(c.value,'$.display_summary'),json_extract(c.value,'$.lupe_key')),
                           json_extract(c.value,'$.lupe_version')
                    FROM query_requests q JOIN source_snapshots s ON s.snapshot_id=q.source_snapshot_id
                    JOIN messages m ON m.message_id=q.assistant_message_id,
                         json_each(CASE WHEN json_valid(m.citations_json) THEN m.citations_json ELSE '[]' END) c
                    WHERE CASE WHEN c.type='object' THEN json_extract(c.value,'$.type')='lupe'
                          AND json_extract(c.value,'$.lupe_key') IS NOT NULL ELSE 0 END
                """)
            conn.execute(
                "INSERT OR REPLACE INTO schema_migrations(version, applied_at, checksum) VALUES (?,?,?)",
                (SCHEMA_VERSION, utc_now(), _checksum(_DDL)),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _split_sql(sql: str) -> list[str]:
    # 简单 DDL 切分：本项目 DDL 不含触发器/字符串内分号。
    return [part.strip() for part in sql.split(";") if part.strip()]


def set_meta(conn: sqlite3.Connection, key: str, value: Any) -> None:
    conn.execute(
        "INSERT INTO index_meta(key,value,updated_at) VALUES (?,?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
        (key, canonical_json(value) if not isinstance(value, str) else value, utc_now()),
    )


def get_meta(conn: sqlite3.Connection, key: str, default: Any = None) -> Any:
    row = conn.execute("SELECT value FROM index_meta WHERE key=?", (key,)).fetchone()
    if row is None:
        return default
    value = row["value"]
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


def db_stats(path: str | Path) -> dict[str, Any]:
    if not Path(path).is_file():
        return {"exists": False}
    conn = connect(path, readonly=True)
    try:
        tables = {
            str(row[0])
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        counts = {}
        for table in ("units", "unit_embeddings", "conversations", "messages", "query_requests",
                      "request_events", "query_snapshots", "feedback", "event_versions",
                      "evidence_versions", "source_snapshots"):
            if table in tables:
                counts[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        return {"exists": True, "size": Path(path).stat().st_size, "counts": counts}
    finally:
        conn.close()


__all__ = [
    "SCHEMA_VERSION",
    "connect",
    "init_db",
    "utc_now",
    "new_id",
    "canonical_json",
    "sha256_json",
    "set_meta",
    "get_meta",
    "db_stats",
]
