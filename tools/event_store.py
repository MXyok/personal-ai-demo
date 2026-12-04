"""SQLite 业务状态、迁移、事务、租约和调用审计。

本模块只负责持久化基础设施，不调用模型。模型调用必须在事务外完成，
提交时再核对租约、状态版本和输入指纹。
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator
from uuid import uuid4

from src.config import Settings
from src.utils import ensure_dir, sha256_bytes, sha256_file

SCHEMA_VERSION = 1

#: 实现版本参与语义指纹；修改状态机或输出契约时递增。
IMPLEMENTATION_VERSION = "event-agg-1.0.1"

SCHEMA_SQL = r"""
BEGIN IMMEDIATE;

CREATE TABLE IF NOT EXISTS schema_meta (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS streams (
    stream_id TEXT PRIMARY KEY,
    device_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active','paused','ended')),
    active_run_id TEXT,
    pause_reason TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    stream_id TEXT NOT NULL REFERENCES streams(stream_id),
    parent_run_id TEXT REFERENCES runs(run_id),
    status TEXT NOT NULL CHECK (status IN ('active','paused','completed','superseded')),
    semantic_fingerprint TEXT NOT NULL,
    effective_config_json TEXT NOT NULL,
    model_identity_json TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    end_requested INTEGER NOT NULL DEFAULT 0 CHECK (end_requested IN (0,1)),
    recovery_start_seq INTEGER NOT NULL DEFAULT 1 CHECK (recovery_start_seq >= 1),
    rebuild_reason TEXT NOT NULL DEFAULT '',
    implementation_version TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE (run_id, stream_id)
);

CREATE TABLE IF NOT EXISTS blobs (
    sha256 TEXT PRIMARY KEY,
    evidence_path TEXT NOT NULL UNIQUE,
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    media_type TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS frames (
    frame_id TEXT PRIMARY KEY,
    stream_id TEXT NOT NULL REFERENCES streams(stream_id),
    source_key TEXT NOT NULL,
    first_capture_time TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (stream_id, source_key),
    UNIQUE (frame_id, stream_id)
);

CREATE TABLE IF NOT EXISTS batches (
    batch_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    manifest_hash TEXT NOT NULL,
    manifest_json TEXT NOT NULL,
    imported_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS run_frames (
    run_id TEXT NOT NULL,
    frame_id TEXT NOT NULL,
    stream_id TEXT NOT NULL,
    seq INTEGER NOT NULL CHECK (seq > 0),
    capture_time TEXT NOT NULL,
    capture_utc TEXT NOT NULL,
    order_key TEXT NOT NULL,
    source_path TEXT NOT NULL,
    sha256 TEXT NOT NULL REFERENCES blobs(sha256),
    ocr_text TEXT,
    description_text TEXT,
    input_metadata_json TEXT NOT NULL,
    input_hash TEXT NOT NULL,
    PRIMARY KEY (run_id, frame_id),
    UNIQUE (run_id, seq),
    FOREIGN KEY (run_id, stream_id) REFERENCES runs(run_id, stream_id),
    FOREIGN KEY (frame_id, stream_id) REFERENCES frames(frame_id, stream_id)
);

CREATE TABLE IF NOT EXISTS events (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    event_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open','closed')),
    start_frame_id TEXT NOT NULL,
    end_frame_id TEXT,
    start_seq INTEGER NOT NULL CHECK (start_seq > 0),
    end_seq INTEGER,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    subject_json TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    summary_state TEXT NOT NULL DEFAULT 'pending'
        CHECK (summary_state IN ('pending','ready','failed')),
    summary_revision INTEGER NOT NULL DEFAULT 0,
    continues_from TEXT,
    PRIMARY KEY (run_id, event_id),
    CHECK (continues_from IS NULL OR continues_from <> event_id),
    CHECK (end_seq IS NULL OR end_seq >= start_seq),
    FOREIGN KEY (run_id, start_frame_id) REFERENCES run_frames(run_id, frame_id),
    FOREIGN KEY (run_id, end_frame_id) REFERENCES run_frames(run_id, frame_id),
    FOREIGN KEY (run_id, continues_from) REFERENCES events(run_id, event_id)
);

CREATE UNIQUE INDEX IF NOT EXISTS one_open_event_per_run
    ON events(run_id) WHERE status = 'open';

CREATE TABLE IF NOT EXISTS frame_assignments (
    run_id TEXT NOT NULL,
    frame_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending','confirmed')),
    event_id TEXT,
    tentative_event_id TEXT,
    PRIMARY KEY (run_id, frame_id),
    CHECK ((status = 'confirmed' AND event_id IS NOT NULL
                                  AND tentative_event_id IS NULL)
        OR (status = 'pending' AND event_id IS NULL)),
    FOREIGN KEY (run_id, frame_id) REFERENCES run_frames(run_id, frame_id),
    FOREIGN KEY (run_id, event_id) REFERENCES events(run_id, event_id),
    FOREIGN KEY (run_id, tentative_event_id) REFERENCES events(run_id, event_id)
);

CREATE TABLE IF NOT EXISTS facts (
    run_id TEXT NOT NULL,
    fact_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active','corrected')),
    fact_json TEXT NOT NULL,
    observed_frame_id TEXT NOT NULL,
    supersedes_fact_id TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, fact_id),
    CHECK (supersedes_fact_id IS NULL OR supersedes_fact_id <> fact_id),
    FOREIGN KEY (run_id, event_id) REFERENCES events(run_id, event_id),
    FOREIGN KEY (run_id, observed_frame_id) REFERENCES run_frames(run_id, frame_id),
    FOREIGN KEY (run_id, supersedes_fact_id) REFERENCES facts(run_id, fact_id)
);

CREATE TABLE IF NOT EXISTS fact_evidence (
    run_id TEXT NOT NULL,
    fact_id TEXT NOT NULL,
    frame_id TEXT NOT NULL,
    PRIMARY KEY (run_id, fact_id, frame_id),
    FOREIGN KEY (run_id, fact_id) REFERENCES facts(run_id, fact_id),
    FOREIGN KEY (run_id, frame_id) REFERENCES run_frames(run_id, frame_id)
);

CREATE TABLE IF NOT EXISTS call_attempts (
    call_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    logical_step_key TEXT NOT NULL,
    stage TEXT NOT NULL,
    attempt_no INTEGER NOT NULL CHECK (attempt_no > 0),
    expected_state_version INTEGER NOT NULL,
    request_json TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    response_raw TEXT,
    status TEXT NOT NULL CHECK (status IN
        ('running','ok','transport_error','invalid','stale','interrupted')),
    error_json TEXT,
    elapsed_ms INTEGER,
    input_tokens INTEGER,
    output_tokens INTEGER,
    started_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS decisions (
    decision_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    decision_key TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('init','pair','lookback','review','finalize')),
    cursor_seq INTEGER NOT NULL,
    input_hash TEXT NOT NULL,
    expected_state_version INTEGER NOT NULL,
    observed_action TEXT NOT NULL CHECK (observed_action IN
        ('init','same','new','defer','finalize','review')),
    basis TEXT NOT NULL,
    normalized_response_json TEXT NOT NULL,
    call_ids_json TEXT NOT NULL,
    committed_at TEXT NOT NULL,
    UNIQUE (run_id, decision_key)
);

CREATE UNIQUE INDEX IF NOT EXISTS one_pair_decision_per_position
    ON decisions(run_id, cursor_seq) WHERE kind IN ('init','pair');

CREATE TABLE IF NOT EXISTS pending_intervals (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    pending_id TEXT NOT NULL,
    start_seq INTEGER NOT NULL,
    end_seq INTEGER NOT NULL,
    changed_count INTEGER NOT NULL DEFAULT 0,
    observations_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open','review','resolved')),
    lookback_count INTEGER NOT NULL DEFAULT 0,
    lookback_at TEXT,
    resolution_json TEXT,
    updated_at TEXT,
    PRIMARY KEY (run_id, pending_id),
    CHECK (start_seq > 0 AND end_seq >= start_seq AND changed_count >= 0)
);

CREATE UNIQUE INDEX IF NOT EXISTS one_unresolved_interval_per_run
    ON pending_intervals(run_id) WHERE status IN ('open','review');

CREATE TABLE IF NOT EXISTS review_items (
    run_id TEXT NOT NULL,
    review_id TEXT NOT NULL,
    pending_id TEXT,
    kind TEXT NOT NULL DEFAULT 'pending',
    reason TEXT NOT NULL,
    candidate_json TEXT NOT NULL DEFAULT '[]',
    state_version INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open','resolved')),
    resolution_json TEXT,
    operator TEXT,
    created_at TEXT NOT NULL,
    resolved_at TEXT,
    PRIMARY KEY (run_id, review_id),
    FOREIGN KEY (run_id, pending_id)
        REFERENCES pending_intervals(run_id, pending_id)
);

CREATE TABLE IF NOT EXISTS checkpoints (
    run_id TEXT PRIMARY KEY REFERENCES runs(run_id),
    state_version INTEGER NOT NULL DEFAULT 0,
    observed_seq INTEGER NOT NULL DEFAULT 0,
    stable_seq INTEGER NOT NULL DEFAULT 0,
    current_event_id TEXT,
    lease_owner TEXT,
    lease_epoch INTEGER NOT NULL DEFAULT 0,
    lease_expires_at TEXT,
    CHECK (stable_seq >= 0 AND observed_seq >= stable_seq),
    FOREIGN KEY (run_id, current_event_id) REFERENCES events(run_id, event_id)
);

CREATE TABLE IF NOT EXISTS export_jobs (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    export_revision TEXT NOT NULL,
    requested_state_version INTEGER NOT NULL,
    snapshot_state_version INTEGER,
    status TEXT NOT NULL CHECK (status IN
        ('pending','running','ready','failed','superseded')),
    snapshot_path TEXT,
    manifest_hash TEXT,
    last_error TEXT,
    created_at TEXT NOT NULL,
    finished_at TEXT,
    PRIMARY KEY (run_id, export_revision)
);

CREATE TABLE IF NOT EXISTS summary_jobs (
    run_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending','running','ready','failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    raw_json TEXT NOT NULL DEFAULT '{}',
    last_error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (run_id, event_id, revision),
    FOREIGN KEY (run_id, event_id) REFERENCES events(run_id, event_id)
);

CREATE TABLE IF NOT EXISTS derived_files (
    relative_path TEXT PRIMARY KEY,
    source_sha256 TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    scale REAL NOT NULL,
    jpeg_quality INTEGER NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    bytes INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS failures (
    failure_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    seq INTEGER,
    kind TEXT NOT NULL,
    phase TEXT NOT NULL,
    error_json TEXT NOT NULL,
    state_version INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open','resolved')),
    created_at TEXT NOT NULL,
    resolved_at TEXT
);

CREATE INDEX IF NOT EXISTS events_history ON events(run_id, status, last_seen);
CREATE INDEX IF NOT EXISTS frames_by_content ON run_frames(run_id, sha256);
CREATE INDEX IF NOT EXISTS calls_by_step ON call_attempts(run_id, logical_step_key, started_at);
CREATE INDEX IF NOT EXISTS facts_by_event ON facts(run_id, event_id, status);
CREATE INDEX IF NOT EXISTS assignments_by_event ON frame_assignments(run_id, event_id);
CREATE INDEX IF NOT EXISTS summary_by_event ON summary_jobs(run_id, event_id, status);

COMMIT;
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_iso(value: str) -> datetime:
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def hash_json(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex[:16]}"


class StoreError(RuntimeError):
    """存储层可恢复错误。"""


class LeaseBusy(StoreError):
    """同一流已有有效租约。"""


class StaleState(StoreError):
    """提交时租约、状态版本或输入指纹已变化。"""


class EventStore:
    """事件库连接与持久化原语。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db_path = settings.path("events.store", "data/event_store/events.sqlite3")
        self.evidence_root = settings.path("events.evidence_root", "data/event_store/evidence")
        self.derived_root = settings.path("events.derived_root", "data/event_store/derived")
        self.export_root = settings.path("events.export_root", "data/event_store/exports")
        self.busy_timeout_ms = int(settings.get("events.database.busy_timeout_ms", 5000))
        self.journal_mode = str(settings.get("events.database.journal_mode", "DELETE")).upper()
        self.lease_seconds = int(settings.get("events.database.lease_seconds", 120))

    # ------------------------------------------------------------------ 连接
    def connect(self, *, readonly: bool = False) -> sqlite3.Connection:
        ensure_dir(self.db_path.parent)
        if readonly:
            uri = f"file:{self.db_path.as_posix()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=self.busy_timeout_ms / 1000.0,
                                   isolation_level=None)
        else:
            conn = sqlite3.connect(self.db_path, timeout=self.busy_timeout_ms / 1000.0,
                                   isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
        if not readonly:
            try:
                conn.execute(f"PRAGMA journal_mode = {self.journal_mode}")
            except sqlite3.DatabaseError:
                pass
        return conn

    def initialize(self) -> int:
        ensure_dir(self.evidence_root)
        ensure_dir(self.derived_root)
        ensure_dir(self.export_root)
        ensure_dir(self.db_path.parent)
        conn = self.connect()
        try:
            existing = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_meta'"
            ).fetchone()
            if existing:
                row = conn.execute("SELECT MAX(version) AS v FROM schema_meta").fetchone()
                version = int(row["v"] or 0)
                if version > SCHEMA_VERSION:
                    raise StoreError(
                        f"数据库 schema 版本 {version} 高于当前程序支持的 {SCHEMA_VERSION}"
                    )
                if version == SCHEMA_VERSION:
                    return version
            conn.executescript(SCHEMA_SQL)
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta(version, applied_at) VALUES (?, ?)",
                (SCHEMA_VERSION, utc_now()),
            )
            return SCHEMA_VERSION
        finally:
            conn.close()

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect(readonly=False)
        try:
            conn.execute("BEGIN")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        conn = self.connect()
        try:
            return list(conn.execute(sql, tuple(params)))
        finally:
            conn.close()

    def query_one(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Row | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    # ------------------------------------------------------------------ 流与版本
    def get_stream(self, stream_id: str) -> sqlite3.Row | None:
        return self.query_one("SELECT * FROM streams WHERE stream_id = ?", (stream_id,))

    def ensure_stream(self, conn: sqlite3.Connection, stream_id: str, device_id: str) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM streams WHERE stream_id = ?", (stream_id,)).fetchone()
        if row is not None:
            return row
        conn.execute(
            "INSERT INTO streams(stream_id, device_id, status, active_run_id, pause_reason, created_at)"
            " VALUES (?, ?, 'active', NULL, NULL, ?)",
            (stream_id, device_id, utc_now()),
        )
        return conn.execute("SELECT * FROM streams WHERE stream_id = ?", (stream_id,)).fetchone()

    def get_run(self, run_id: str) -> sqlite3.Row | None:
        return self.query_one("SELECT * FROM runs WHERE run_id = ?", (run_id,))

    def active_run(self, stream_id: str) -> sqlite3.Row | None:
        stream = self.get_stream(stream_id)
        if stream is None or not stream["active_run_id"]:
            return None
        return self.get_run(stream["active_run_id"])

    def create_run(
        self,
        conn: sqlite3.Connection,
        *,
        stream_id: str,
        parent_run_id: str | None,
        semantic_fingerprint: str,
        effective_config: dict[str, Any],
        model_identity: dict[str, Any],
        prompt_hash: str,
        recovery_start_seq: int,
        rebuild_reason: str,
        end_requested: int = 0,
    ) -> str:
        run_id = new_id("run")
        conn.execute(
            "INSERT INTO runs(run_id, stream_id, parent_run_id, status, semantic_fingerprint,"
            " effective_config_json, model_identity_json, prompt_hash, end_requested,"
            " recovery_start_seq, rebuild_reason, implementation_version, created_at)"
            " VALUES (?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id, stream_id, parent_run_id, semantic_fingerprint,
                canonical_json(effective_config), canonical_json(model_identity), prompt_hash,
                int(end_requested), int(recovery_start_seq), rebuild_reason,
                IMPLEMENTATION_VERSION, utc_now(),
            ),
        )
        conn.execute(
            "INSERT INTO checkpoints(run_id, state_version, observed_seq, stable_seq,"
            " current_event_id, lease_owner, lease_epoch, lease_expires_at)"
            " VALUES (?, 0, 0, 0, NULL, NULL, 0, NULL)",
            (run_id,),
        )
        return run_id

    def set_active_run(self, conn: sqlite3.Connection, stream_id: str, run_id: str) -> None:
        conn.execute(
            "UPDATE runs SET status = 'superseded' WHERE stream_id = ? AND run_id <> ?"
            " AND status IN ('active','paused')",
            (stream_id, run_id),
        )
        conn.execute(
            "UPDATE streams SET active_run_id = ?, status = 'active', pause_reason = NULL"
            " WHERE stream_id = ?",
            (run_id, stream_id),
        )

    def set_stream_status(self, conn: sqlite3.Connection, stream_id: str, status: str,
                          pause_reason: str | None = None) -> None:
        conn.execute(
            "UPDATE streams SET status = ?, pause_reason = ? WHERE stream_id = ?",
            (status, pause_reason, stream_id),
        )

    def set_run_status(self, conn: sqlite3.Connection, run_id: str, status: str) -> None:
        conn.execute("UPDATE runs SET status = ? WHERE run_id = ?", (status, run_id))

    # ------------------------------------------------------------------ checkpoints
    def checkpoint(self, run_id: str) -> sqlite3.Row:
        row = self.query_one("SELECT * FROM checkpoints WHERE run_id = ?", (run_id,))
        if row is None:
            raise StoreError(f"运行版本缺少 checkpoint：{run_id}")
        return row

    def update_checkpoint(
        self,
        conn: sqlite3.Connection,
        run_id: str,
        *,
        expected_version: int,
        state_version: int,
        observed_seq: int,
        stable_seq: int,
        current_event_id: str | None,
        lease_owner: str,
        lease_epoch: int,
    ) -> None:
        cur = conn.execute(
            "UPDATE checkpoints SET state_version = ?, observed_seq = ?, stable_seq = ?,"
            " current_event_id = ? WHERE run_id = ? AND state_version = ?"
            " AND lease_owner = ? AND lease_epoch = ?",
            (state_version, observed_seq, stable_seq, current_event_id, run_id,
             expected_version, lease_owner, lease_epoch),
        )
        if cur.rowcount != 1:
            raise StaleState("提交时状态版本、租约或处理位置已变化")

    # ------------------------------------------------------------------ 租约
    def acquire_lease(self, run_id: str, owner: str) -> int:
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM checkpoints WHERE run_id = ?", (run_id,)).fetchone()
            if row is None:
                raise StoreError(f"运行版本不存在：{run_id}")
            now = datetime.now(timezone.utc)
            expires = row["lease_expires_at"]
            if row["lease_owner"] and row["lease_owner"] != owner and expires:
                try:
                    alive = parse_iso(expires) > now
                except ValueError:
                    alive = False
                if alive:
                    raise LeaseBusy(
                        f"时间流租约由 {row['lease_owner']} 持有，至 {expires}"
                    )
            epoch = int(row["lease_epoch"]) + 1
            new_expiry = (now + timedelta(seconds=self.lease_seconds)).isoformat(timespec="seconds")
            conn.execute(
                "UPDATE checkpoints SET lease_owner = ?, lease_epoch = ?, lease_expires_at = ?"
                " WHERE run_id = ?",
                (owner, epoch, new_expiry, run_id),
            )
            return epoch

    def renew_lease(self, run_id: str, owner: str, epoch: int) -> bool:
        now = datetime.now(timezone.utc)
        expiry = (now + timedelta(seconds=self.lease_seconds)).isoformat(timespec="seconds")
        with self.transaction() as conn:
            cur = conn.execute(
                "UPDATE checkpoints SET lease_expires_at = ? WHERE run_id = ?"
                " AND lease_owner = ? AND lease_epoch = ?",
                (expiry, run_id, owner, epoch),
            )
            return cur.rowcount == 1

    def release_lease(self, run_id: str, owner: str, epoch: int) -> None:
        try:
            with self.transaction() as conn:
                conn.execute(
                    "UPDATE checkpoints SET lease_owner = NULL, lease_expires_at = NULL"
                    " WHERE run_id = ? AND lease_owner = ? AND lease_epoch = ?",
                    (run_id, owner, epoch),
                )
        except sqlite3.Error:
            pass

    def verify_lease(self, conn: sqlite3.Connection, run_id: str, owner: str, epoch: int) -> None:
        row = conn.execute("SELECT * FROM checkpoints WHERE run_id = ?", (run_id,)).fetchone()
        if row is None or row["lease_owner"] != owner or int(row["lease_epoch"]) != int(epoch):
            raise StaleState("租约已被接管，旧响应不能提交")

    # ------------------------------------------------------------------ 调用审计
    def start_call(
        self,
        *,
        run_id: str,
        logical_step_key: str,
        stage: str,
        attempt_no: int,
        expected_state_version: int,
        request: dict[str, Any],
    ) -> str:
        call_id = new_id("call")
        request_json = canonical_json(request)
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO call_attempts(call_id, run_id, logical_step_key, stage, attempt_no,"
                " expected_state_version, request_json, request_hash, response_raw, status,"
                " error_json, elapsed_ms, input_tokens, output_tokens, started_at, finished_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, 'running', NULL, NULL, NULL, NULL, ?, NULL)",
                (call_id, run_id, logical_step_key, stage, attempt_no, expected_state_version,
                 request_json, sha256_bytes(request_json.encode("utf-8")), utc_now()),
            )
        return call_id

    def finish_call(
        self,
        call_id: str,
        *,
        status: str,
        response_raw: str | None = None,
        error: str | None = None,
        elapsed_ms: int | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> None:
        with self.transaction() as conn:
            conn.execute(
                "UPDATE call_attempts SET status = ?, response_raw = ?, error_json = ?,"
                " elapsed_ms = ?, input_tokens = ?, output_tokens = ?, finished_at = ?"
                " WHERE call_id = ? AND status = 'running'",
                (status, response_raw, canonical_json({"error": error}) if error else None,
                 elapsed_ms, input_tokens, output_tokens, utc_now(), call_id),
            )

    def annotate_call(self, call_id: str, *, status: str, error: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                "UPDATE call_attempts SET status = ?, error_json = ? WHERE call_id = ?",
                (status, canonical_json({"error": error}), call_id),
            )

    def mark_running_calls_interrupted(self, run_id: str) -> int:
        with self.transaction() as conn:
            cur = conn.execute(
                "UPDATE call_attempts SET status = 'interrupted', finished_at = ?,"
                " error_json = ? WHERE run_id = ? AND status = 'running'",
                (utc_now(), canonical_json({"error": "进程中断，调用未完成"}), run_id),
            )
            return cur.rowcount

    def mark_calls_stale(self, call_ids: Iterable[str]) -> None:
        ids = [c for c in call_ids if c]
        if not ids:
            return
        with self.transaction() as conn:
            conn.executemany(
                "UPDATE call_attempts SET status = 'stale',"
                " error_json = COALESCE(error_json, ?) WHERE call_id = ?",
                [(canonical_json({"error": "提交时租约或状态版本已变化"}), c) for c in ids],
            )

    # ------------------------------------------------------------------ 派生图
    def save_derived(
        self,
        data: bytes,
        *,
        source_sha256: str,
        scale: float,
        jpeg_quality: int,
        width: int,
        height: int,
    ) -> dict[str, Any]:
        digest = sha256_bytes(data)
        rel = Path("sha256") / digest[:2] / f"{digest}_s{scale:g}_q{jpeg_quality}.jpg"
        path = self.derived_root / rel
        ensure_dir(path.parent)
        if path.exists():
            if sha256_file(path) != digest:
                raise StoreError(f"派生图已有文件内容不符：{path}")
        else:
            fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".part")
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                if sha256_file(tmp) != digest:
                    raise StoreError("派生图写入后哈希不符")
                os.replace(tmp, path)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        with self.transaction() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO derived_files(relative_path, source_sha256, sha256,"
                " scale, jpeg_quality, width, height, bytes, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (rel.as_posix(), source_sha256, digest, float(scale), int(jpeg_quality),
                 int(width), int(height), len(data), utc_now()),
            )
        return {"relative_path": rel.as_posix(), "sha256": digest, "bytes": len(data),
                "width": width, "height": height, "scale": scale, "jpeg_quality": jpeg_quality}

    def save_failure(
        self,
        *,
        run_id: str,
        seq: int | None,
        kind: str,
        phase: str,
        error: Any,
        state_version: int,
    ) -> str:
        failure_id = new_id("failure")
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO failures(failure_id, run_id, seq, kind, phase, error_json,"
                " state_version, status, created_at, resolved_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?, NULL)",
                (failure_id, run_id, seq, kind, phase, canonical_json(error),
                 state_version, utc_now()),
            )
        return failure_id

    def resolve_failures(self, run_id: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                "UPDATE failures SET status = 'resolved', resolved_at = ?"
                " WHERE run_id = ? AND status = 'open'",
                (utc_now(), run_id),
            )


class Lease:
    """流消费租约，带后台续期。"""

    def __init__(self, store: EventStore, run_id: str, owner: str | None = None) -> None:
        self.store = store
        self.run_id = run_id
        self.owner = owner or new_id("owner")
        self.epoch = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def acquire(self) -> "Lease":
        self.epoch = self.store.acquire_lease(self.run_id, self.owner)
        self._thread = threading.Thread(target=self._heartbeat, name=f"lease-{self.run_id}",
                                        daemon=True)
        self._thread.start()
        return self

    def _heartbeat(self) -> None:
        interval = max(1.0, self.store.lease_seconds / 3.0)
        while not self._stop.wait(interval):
            try:
                if not self.store.renew_lease(self.run_id, self.owner, self.epoch):
                    return
            except sqlite3.Error:
                continue

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.store.release_lease(self.run_id, self.owner, self.epoch)

    def __enter__(self) -> "Lease":
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


class CallObserver:
    """把一次逻辑模型请求的每次 HTTP 尝试写入 call_attempts。"""

    def __init__(
        self,
        store: EventStore,
        *,
        run_id: str,
        logical_step_key: str,
        stage: str,
        expected_state_version: int,
        request_base: dict[str, Any],
    ) -> None:
        self.store = store
        self.run_id = run_id
        self.logical_step_key = logical_step_key
        self.stage = stage
        self.expected_state_version = expected_state_version
        self.request_base = request_base
        self.attempt_no = 0
        self.call_ids: list[str] = []
        self.last_call_id: str | None = None

    def start(self, body: dict[str, Any], attempt_no: int) -> str:
        self.attempt_no += 1
        request = dict(self.request_base)
        request["transport_attempt"] = int(attempt_no)
        request["logical_attempt"] = self.attempt_no
        request["request_format"] = body.get("format")
        call_id = self.store.start_call(
            run_id=self.run_id,
            logical_step_key=self.logical_step_key,
            stage=self.stage,
            attempt_no=self.attempt_no,
            expected_state_version=self.expected_state_version,
            request=request,
        )
        self.call_ids.append(call_id)
        self.last_call_id = call_id
        return call_id

    def finish(self, call_id: str | None, status: str, *, payload: dict[str, Any] | None = None,
               error: str | None = None, elapsed_ms: int | None = None) -> None:
        if call_id is None:
            return
        response = None
        input_tokens = output_tokens = None
        if payload is not None:
            choices = payload.get("choices") or []
            if choices:
                message = choices[0].get("message") or {}
                usage = payload.get("usage") or {}
                input_tokens = usage.get("prompt_tokens")
                output_tokens = usage.get("completion_tokens")
            else:
                message = payload.get("message") or {}
                input_tokens = payload.get("prompt_eval_count")
                output_tokens = payload.get("eval_count")
            response = str(message.get("content") or "")
        self.store.finish_call(
            call_id,
            status=status,
            response_raw=response,
            error=error,
            elapsed_ms=elapsed_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    def annotate(self, status: str, error: str) -> None:
        if self.last_call_id:
            self.store.annotate_call(self.last_call_id, status=status, error=error)
