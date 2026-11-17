"""画像派生的独立表结构与迁移。

所有表都在现有检索库 ``data/retrieval/retrieval.sqlite3`` 中，以 ``profile_``
前缀隔离；迁移前显式备份（见 :func:`backup_database`）。这里不触碰检索库的
``units`` / ``messages`` / ``query_*`` 等表，也不写源事件库。
"""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from retrieval.db import connect, utc_now

PROFILE_SCHEMA_VERSION = 1

PROFILE_DDL = """
CREATE TABLE IF NOT EXISTS profile_schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL,
    checksum TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS profile_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS profile_concepts (
    concept_id TEXT PRIMARY KEY,
    concept_type TEXT NOT NULL CHECK (concept_type IN ('interest','preference','pattern','intent','other')),
    canonical_name TEXT NOT NULL,
    normalized_key TEXT NOT NULL,
    aliases_json TEXT NOT NULL DEFAULT '[]',
    merge_basis TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','merged','split','removed')),
    merged_into TEXT,
    parent_concept_id TEXT,
    rules_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (concept_type, normalized_key)
);
CREATE INDEX IF NOT EXISTS idx_profile_concepts_type ON profile_concepts(concept_type, status);

CREATE TABLE IF NOT EXISTS profile_concept_aliases (
    alias_id TEXT PRIMARY KEY,
    concept_id TEXT NOT NULL REFERENCES profile_concepts(concept_id),
    alias TEXT NOT NULL,
    normalized TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'rule',
    basis TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE (concept_id, normalized)
);
CREATE INDEX IF NOT EXISTS idx_profile_alias_norm ON profile_concept_aliases(normalized);

CREATE TABLE IF NOT EXISTS profile_concept_merges (
    merge_id TEXT PRIMARY KEY,
    from_concept_id TEXT NOT NULL,
    into_concept_id TEXT NOT NULL,
    basis TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'rule',
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','reverted')),
    created_at TEXT NOT NULL,
    reverted_at TEXT,
    CHECK (from_concept_id <> into_concept_id)
);

CREATE TABLE IF NOT EXISTS profile_event_features (
    run_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    features_json TEXT NOT NULL,
    extractor TEXT NOT NULL DEFAULT 'rule',
    model TEXT NOT NULL DEFAULT '',
    prompt_version TEXT NOT NULL DEFAULT '',
    rules_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, event_id)
);

CREATE TABLE IF NOT EXISTS profile_scope_state (
    scope_key TEXT PRIMARY KEY,
    scope_json TEXT NOT NULL,
    current_snapshot_json TEXT NOT NULL,
    watermark_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'unknown'
        CHECK (status IN ('unknown','queued','running','done','needs_update','error')),
    last_job_id TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS profile_assertions (
    assertion_id TEXT PRIMARY KEY,
    concept_id TEXT NOT NULL REFERENCES profile_concepts(concept_id),
    assertion_type TEXT NOT NULL CHECK (assertion_type IN ('interest','preference','pattern','intent','memory')),
    object_label TEXT NOT NULL DEFAULT '',
    scene_label TEXT NOT NULL DEFAULT '',
    identity_key TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active'
        CHECK (status IN ('active','needs_update','removed','merged')),
    removed_reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (identity_key)
);
CREATE INDEX IF NOT EXISTS idx_profile_assertions_type ON profile_assertions(assertion_type, status);

CREATE TABLE IF NOT EXISTS profile_assertion_versions (
    version_id TEXT PRIMARY KEY,
    assertion_id TEXT NOT NULL REFERENCES profile_assertions(assertion_id),
    scope_key TEXT NOT NULL,
    version_no INTEGER NOT NULL,
    text TEXT NOT NULL,
    maturity TEXT NOT NULL CHECK (maturity IN ('candidate','supported')),
    support_level TEXT NOT NULL CHECK (support_level IN ('limited','some','strong')),
    intent_stage TEXT NOT NULL DEFAULT 'unknown'
        CHECK (intent_stage IN ('unknown','in_progress','completed','abandoned')),
    user_state TEXT NOT NULL DEFAULT 'unconfirmed'
        CHECK (user_state IN ('unconfirmed','confirmed','negated')),
    validity TEXT NOT NULL DEFAULT 'current'
        CHECK (validity IN ('current','superseded','stale','removed')),
    review_state TEXT NOT NULL DEFAULT 'none'
        CHECK (review_state IN ('none','needs_review','needs_update')),
    review_reason TEXT NOT NULL DEFAULT '',
    scope_json TEXT NOT NULL,
    source_snapshot_json TEXT NOT NULL,
    support_count INTEGER NOT NULL DEFAULT 0,
    distinct_action_types INTEGER NOT NULL DEFAULT 0,
    grouping_rule TEXT NOT NULL,
    rules_version TEXT NOT NULL,
    prompt_version TEXT NOT NULL DEFAULT '',
    model_identity_json TEXT NOT NULL DEFAULT '{}',
    alternatives_json TEXT NOT NULL DEFAULT '[]',
    counter_evidence_json TEXT NOT NULL DEFAULT '[]',
    coverage_json TEXT NOT NULL DEFAULT '{}',
    verification_json TEXT NOT NULL DEFAULT '{}',
    content_fingerprint TEXT NOT NULL DEFAULT '',
    generated_at TEXT NOT NULL,
    supersedes_version_id TEXT,
    UNIQUE (assertion_id, scope_key, version_no)
);
CREATE INDEX IF NOT EXISTS idx_profile_versions_scope ON profile_assertion_versions(scope_key, validity);

CREATE TABLE IF NOT EXISTS profile_assertion_scope_state (
    assertion_id TEXT NOT NULL REFERENCES profile_assertions(assertion_id),
    scope_key TEXT NOT NULL,
    current_version_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'current'
        CHECK (status IN ('current','needs_update','removed')),
    updated_at TEXT NOT NULL,
    PRIMARY KEY (assertion_id, scope_key)
);

CREATE TABLE IF NOT EXISTS profile_support_units (
    unit_id TEXT PRIMARY KEY,
    assertion_id TEXT NOT NULL,
    scope_key TEXT NOT NULL,
    grouping_key TEXT NOT NULL,
    concept_id TEXT NOT NULL,
    event_ids_json TEXT NOT NULL,
    fact_ids_json TEXT NOT NULL,
    frame_ids_json TEXT NOT NULL,
    primary_event_id TEXT NOT NULL,
    primary_fact_id TEXT NOT NULL,
    primary_frame_id TEXT NOT NULL DEFAULT '',
    primary_sha256 TEXT NOT NULL DEFAULT '',
    first_observed TEXT NOT NULL,
    last_observed TEXT NOT NULL,
    bucket_start TEXT NOT NULL,
    dedupe_reason TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (assertion_id, scope_key, grouping_key)
);

CREATE TABLE IF NOT EXISTS profile_evidence_links (
    link_id TEXT PRIMARY KEY,
    version_id TEXT NOT NULL REFERENCES profile_assertion_versions(version_id),
    unit_id TEXT,
    role TEXT NOT NULL CHECK (role IN ('support','counter','context')),
    evidence_type TEXT NOT NULL CHECK (evidence_type IN ('fact','frame','memory','override')),
    run_id TEXT NOT NULL DEFAULT '',
    event_id TEXT NOT NULL DEFAULT '',
    fact_id TEXT NOT NULL DEFAULT '',
    frame_id TEXT NOT NULL DEFAULT '',
    sha256 TEXT NOT NULL DEFAULT '',
    observed_time TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL DEFAULT '',
    memory_id TEXT,
    override_id TEXT,
    locator_json TEXT NOT NULL DEFAULT '{}',
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_profile_ev_version ON profile_evidence_links(version_id, role);

CREATE TABLE IF NOT EXISTS profile_derivation_links (
    derivation_id TEXT PRIMARY KEY,
    parent_version_id TEXT NOT NULL,
    child_version_id TEXT NOT NULL,
    relation TEXT NOT NULL DEFAULT 'supports',
    leaf_evidence_ids_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    CHECK (parent_version_id <> child_version_id),
    UNIQUE (parent_version_id, child_version_id)
);

CREATE TABLE IF NOT EXISTS intent_steps (
    step_id TEXT PRIMARY KEY,
    version_id TEXT NOT NULL REFERENCES profile_assertion_versions(version_id),
    step_no INTEGER NOT NULL,
    action TEXT NOT NULL,
    object_label TEXT NOT NULL DEFAULT '',
    observed_time TEXT NOT NULL,
    stage_before TEXT NOT NULL DEFAULT 'unknown',
    stage_after TEXT NOT NULL DEFAULT 'unknown',
    fact_id TEXT NOT NULL DEFAULT '',
    frame_ids_json TEXT NOT NULL DEFAULT '[]',
    basis TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_intent_steps_version ON intent_steps(version_id, step_no);

CREATE TABLE IF NOT EXISTS profile_memories (
    memory_id TEXT PRIMARY KEY,
    statement_text TEXT NOT NULL,
    normalized_json TEXT NOT NULL,
    effective_from TEXT NOT NULL,
    effective_to TEXT,
    revoked_at TEXT,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','revoked','superseded')),
    source_kind TEXT NOT NULL DEFAULT 'explicit_remember',
    conversation_id TEXT,
    message_id TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_profile_memories_status ON profile_memories(status, effective_from);

CREATE TABLE IF NOT EXISTS profile_overrides (
    override_id TEXT PRIMARY KEY,
    assertion_id TEXT NOT NULL,
    action TEXT NOT NULL
        CHECK (action IN ('confirm','negate','modify','remove','restore','merge','split','clarify')),
    new_text TEXT NOT NULL DEFAULT '',
    scope_json TEXT NOT NULL DEFAULT '{}',
    user_source TEXT NOT NULL DEFAULT 'web',
    target_version_id TEXT,
    applied_version_id TEXT,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','revoked')),
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    revoked_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_profile_overrides_assertion ON profile_overrides(assertion_id, status);

CREATE TABLE IF NOT EXISTS profile_analysis_jobs (
    job_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    scope_key TEXT NOT NULL,
    scope_json TEXT NOT NULL,
    source_snapshot_json TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued','running','done','error','interrupted','canceled')),
    priority TEXT NOT NULL DEFAULT 'profile',
    progress_json TEXT NOT NULL DEFAULT '{}',
    error TEXT,
    retries INTEGER NOT NULL DEFAULT 0,
    requested_by TEXT NOT NULL DEFAULT 'api',
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    heartbeat_at TEXT,
    UNIQUE (fingerprint)
);
CREATE INDEX IF NOT EXISTS idx_profile_jobs_status ON profile_analysis_jobs(status, created_at);

CREATE TABLE IF NOT EXISTS profile_watermarks (
    scope_key TEXT PRIMARY KEY,
    source_run_id TEXT NOT NULL,
    source_state_version INTEGER NOT NULL,
    observed_seq INTEGER NOT NULL,
    stable_seq INTEGER NOT NULL,
    data_start TEXT,
    data_end TEXT,
    rules_version TEXT NOT NULL,
    prompt_version TEXT NOT NULL DEFAULT '',
    model_identity_json TEXT NOT NULL DEFAULT '{}',
    assertions_supported INTEGER NOT NULL DEFAULT 0,
    assertions_candidate INTEGER NOT NULL DEFAULT 0,
    coverage_json TEXT NOT NULL DEFAULT '{}',
    last_success_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS profile_verification_cache (
    cache_key TEXT PRIMARY KEY,
    run_id TEXT NOT NULL DEFAULT '',
    event_id TEXT NOT NULL DEFAULT '',
    fact_id TEXT NOT NULL DEFAULT '',
    frame_id TEXT NOT NULL DEFAULT '',
    sha256 TEXT NOT NULL,
    fact_hash TEXT NOT NULL,
    conclusion_hash TEXT NOT NULL,
    model TEXT NOT NULL,
    model_digest TEXT NOT NULL DEFAULT '',
    prompt_version TEXT NOT NULL,
    rules_version TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('supports','contradicts','unclear','error')),
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    last_used_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS profile_query_refs (
    ref_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    message_id TEXT,
    assertion_version_id TEXT NOT NULL,
    evidence_link_id TEXT,
    answer_version TEXT NOT NULL DEFAULT '',
    snapshot_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    UNIQUE (request_id, assertion_version_id)
);

CREATE TABLE IF NOT EXISTS profile_events (
    event_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    scope_key TEXT NOT NULL DEFAULT '',
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
"""


def _checksum(sql: str) -> str:
    return hashlib.sha256(sql.encode("utf-8")).hexdigest()


def init_profile_db(path: str | Path, *, backup: bool = False) -> dict[str, Any]:
    """幂等创建画像表。

    ``backup=True`` 时先对现有文件做 SQLite 在线备份，返回备份路径。
    只新增 ``profile_*`` 表，不删除或改写既有表。
    """
    target = Path(path)
    backup_path = None
    if backup and target.is_file():
        backup_dir = target.parent / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")
        backup_path = backup_dir / f"{target.stem}_{stamp}_pre_profile_migration.sqlite3"
        backup_database(target, backup_path)
    conn = connect(target)
    created = 0
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS profile_schema_migrations ("
            "version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL, checksum TEXT NOT NULL)"
        )
        row = conn.execute("SELECT MAX(version) FROM profile_schema_migrations").fetchone()
        applied = int(row[0] or 0) if row else 0
        for statement in _split_sql(PROFILE_DDL):
            existing = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type IN ('table','index') AND name=?",
                (_object_name(statement),),
            ).fetchone()
            conn.execute(statement)
            if existing is None and statement.upper().startswith("CREATE TABLE"):
                created += 1
        if applied < PROFILE_SCHEMA_VERSION:
            conn.execute(
                "INSERT OR REPLACE INTO profile_schema_migrations(version, applied_at, checksum) "
                "VALUES (?,?,?)",
                (PROFILE_SCHEMA_VERSION, utc_now(), _checksum(PROFILE_DDL)),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return {
        "db": str(target),
        "backup": str(backup_path) if backup_path else None,
        "applied_version": max(applied, PROFILE_SCHEMA_VERSION),
        "created_tables": created,
    }


def _object_name(statement: str) -> str:
    parts = statement.split()
    for index, part in enumerate(parts):
        if part.upper() in {"TABLE", "INDEX"} and index + 1 < len(parts):
            rest = parts[index + 1:]
            if rest and rest[0].upper() == "IF":
                rest = rest[3:]
            if rest:
                return rest[0].strip('"')
    return ""


def _split_sql(sql: str) -> list[str]:
    return [part.strip() for part in sql.split(";") if part.strip()]


def backup_database(source: str | Path, target: str | Path) -> Path:
    src = sqlite3.connect(str(source), timeout=30.0)
    dst = sqlite3.connect(str(target), timeout=30.0)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    return Path(target)


def profile_stats(path: str | Path) -> dict[str, Any]:
    if not Path(path).is_file():
        return {"exists": False}
    conn = connect(path, readonly=True)
    try:
        tables = {
            str(row[0])
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        counts: dict[str, int] = {}
        for table in (
            "profile_concepts", "profile_assertions", "profile_assertion_versions",
            "profile_support_units", "profile_evidence_links", "profile_memories",
            "profile_overrides", "profile_analysis_jobs", "profile_verification_cache",
            "profile_query_refs", "profile_event_features",
        ):
            if table in tables:
                counts[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        return {"exists": True, "counts": counts}
    finally:
        conn.close()


__all__ = [
    "PROFILE_SCHEMA_VERSION",
    "PROFILE_DDL",
    "init_profile_db",
    "backup_database",
    "profile_stats",
]
