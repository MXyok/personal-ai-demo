"""检索单元投影与增量索引。

* 单元粒度：每个 active 事实一个单元；无 active 事实的事件生成事件级单元。
* 文本：事件摘要 + 主体/事实 JSON + 证据帧描述 + OCR（有界）。
* 关键词：中文预分词后写入 FTS5；实体/型号/@昵称另存精确索引。
* 语义：Qwen3-Embedding 本地编码，L2 归一化后存 float32 BLOB。
* 增量：content_hash 未变不重写、不重编码；事实纠正/摘要变化触发更新；
  active_run 切换时清空重建。检索库损坏不会写源库。
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable

import numpy as np

from retrieval.config import RetrievalConfig
from retrieval.db import connect, get_meta, init_db, set_meta, sha256_json, utc_now
from retrieval.embedding import EmbeddingService, get_embedding_service
from retrieval.source import SourceData, SourceReader, SourceSnapshot, parse_iso
from retrieval.tokenize import (
    TOKENIZER_VERSION,
    entity_terms_for_document,
    extract_entities,
    fts_match_expr,
    normalize,
    tokenize_document,
    tokenize_query,
)

LOGGER = logging.getLogger("retrieval.index")

_ACTION_MAP = {
    "查看": "view", "浏览": "view", "看": "view", "阅读": "view",
    "打开": "open", "启动": "open",
    "输入": "draft_input", "编辑": "draft_input", "填写": "draft_input", "草稿": "draft_input",
    "发送": "send", "发出": "send", "回复": "send",
    "完成": "complete", "提交": "complete", "支付": "complete", "购买": "complete",
    "接收": "receive", "收到": "receive",
    "点赞": "like", "收藏": "save", "搜索": "search", "分享": "share",
}
_RESULT_MAP = {
    "已发送": "sent", "发送成功": "sent", "已成功发送": "sent",
    "草稿": "draft", "未发送": "draft", "输入中": "draft",
    "已完成": "succeeded", "完成": "succeeded", "成功": "succeeded",
    "失败": "failed", "未完成": "failed",
}


def map_action(value: str) -> str:
    text = str(value or "").strip()
    for key, norm in _ACTION_MAP.items():
        if key in text:
            return norm
    return text


def map_result(value: str) -> str:
    text = str(value or "").strip()
    for key, norm in _RESULT_MAP.items():
        if key in text:
            return norm
    return text


def map_actor(subject: str) -> str:
    text = str(subject or "").strip()
    if not text:
        return "unknown"
    if text in {"机主", "我", "本人", "用户"} or "机主" in text:
        return "self"
    if "发布者" in text or "作者" in text or "博主" in text:
        return "publisher"
    if text in {"对方", "他人", "联系人", "好友"} or "对方" in text:
        return "counterparty"
    return "unknown"


@dataclass
class Unit:
    unit_id: str
    run_id: str
    event_id: str
    fact_ids: list[str]
    frame_ids: list[str]
    observed_time: str
    observed_ts: float
    seq: int
    actor_role: str
    action: str
    action_norm: str
    result_state: str
    app: str
    search_text: str
    content_hash: str
    state_version: int
    entities: list[tuple[str, str, str]] = field(default_factory=list)
    tokens: set[str] = field(default_factory=set)
    core_tokens: set[str] = field(default_factory=set)
    primary_tokens: set[str] = field(default_factory=set)


@dataclass
class SyncResult:
    snapshot: SourceSnapshot | None
    unit_count: int = 0
    embedded_count: int = 0
    new_units: int = 0
    updated_units: int = 0
    deleted_units: int = 0
    elapsed_ms: int = 0
    embedding_error: str | None = None
    semantic_available: bool = False
    rebuilt: bool = False

    def public(self) -> dict[str, Any]:
        return {
            "unit_count": self.unit_count,
            "embedded_count": self.embedded_count,
            "new_units": self.new_units,
            "updated_units": self.updated_units,
            "deleted_units": self.deleted_units,
            "elapsed_ms": self.elapsed_ms,
            "embedding_error": self.embedding_error,
            "semantic_available": self.semantic_available,
            "rebuilt": self.rebuilt,
        }


class RetrievalIndex:
    """检索库的迁移、增量同步与检索访问。"""

    def __init__(
        self,
        config: RetrievalConfig,
        source: SourceReader,
        embedder: EmbeddingService | None = None,
    ) -> None:
        self.config = config
        self.source = source
        self.embedder = embedder or get_embedding_service(config)
        self.db_path = config.state_db
        self._sync_lock = threading.RLock()
        self._write_lock = threading.RLock()
        self._watcher: threading.Thread | None = None
        self._last_sync: SyncResult | None = None
        self._last_error: str | None = None
        self._doc_terms: dict[str, set[str]] = {}
        self._core_terms: dict[str, set[str]] = {}
        self._primary_terms: dict[str, set[str]] = {}
        config.ensure_dirs()
        init_db(self.db_path)

    # ------------------------------------------------------------------ 同步
    def sync(self, *, force: bool = False, rebuild: bool = False) -> SyncResult:
        started = time.perf_counter()
        with self._sync_lock:
            data = self.source.load_current(force=True)
            snap = data.snapshot
            conn = connect(self.db_path)
            try:
                meta_run = get_meta(conn, "run_id")
                if rebuild or (meta_run and meta_run != snap.run_id):
                    self._wipe(conn)
                    conn.commit()
                    rebuild = True
                units = self._build_units(data)
                with self._write_lock:
                    self._doc_terms = {unit.unit_id: set(unit.tokens) for unit in units}
                    self._core_terms = {unit.unit_id: set(unit.core_tokens) for unit in units}
                    self._primary_terms = {unit.unit_id: set(unit.primary_tokens) for unit in units}
                existing = {
                    str(row["unit_id"]): str(row["content_hash"])
                    for row in conn.execute("SELECT unit_id, content_hash FROM units")
                }
                current_ids = {unit.unit_id for unit in units}
                stale = sorted(set(existing) - current_ids)
                changed = [unit for unit in units if existing.get(unit.unit_id) != unit.content_hash]
                new_count = sum(1 for unit in changed if unit.unit_id not in existing)
                upd_count = len(changed) - new_count
                with self._write_lock:
                    conn.execute("BEGIN IMMEDIATE")
                    for unit_id in stale:
                        self._delete_unit(conn, unit_id)
                    for unit in changed:
                        self._write_unit(conn, unit)
                    set_meta(conn, "run_id", snap.run_id)
                    set_meta(conn, "stream_id", snap.stream_id)
                    set_meta(conn, "device_id", snap.device_id)
                    set_meta(conn, "source_path", str(snap.source_path))
                    set_meta(conn, "source_identity", snap.source_identity)
                    set_meta(conn, "state_version", snap.state_version)
                    set_meta(conn, "observed_seq", snap.observed_seq)
                    set_meta(conn, "stable_seq", snap.stable_seq)
                    set_meta(conn, "data_start", snap.data_start)
                    set_meta(conn, "data_end", snap.data_end)
                    set_meta(conn, "tokenizer_version", TOKENIZER_VERSION)
                    set_meta(conn, "last_sync_at", utc_now())
                    conn.commit()

                embedding_error = None
                embedded = self._embed_missing(units)
                if self.embedder.error:
                    embedding_error = self.embedder.error
                self._last_sync = SyncResult(
                    snapshot=snap,
                    unit_count=len(units),
                    embedded_count=embedded,
                    new_units=new_count,
                    updated_units=upd_count,
                    deleted_units=len(stale),
                    elapsed_ms=int((time.perf_counter() - started) * 1000),
                    embedding_error=embedding_error,
                    semantic_available=self.embedder.available,
                    rebuilt=rebuild,
                )
                self._last_error = None
                return self._last_sync
            except Exception as exc:  # noqa: BLE001
                self._last_error = str(exc)
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def ensure_fresh(self) -> SyncResult:
        """查询前调用：源 state_version 变化就增量同步（不等索引轮询）。"""
        snapshot = self.source.snapshot()
        conn = connect(self.db_path, readonly=True)
        try:
            indexed = get_meta(conn, "state_version")
            indexed_run = get_meta(conn, "run_id")
        finally:
            conn.close()
        if indexed_run != snapshot.run_id or indexed != snapshot.state_version or self._last_sync is None:
            return self.sync()
        return self._last_sync or self.sync()

    def _wipe(self, conn: sqlite3.Connection) -> None:
        with self._write_lock:
            conn.execute("DELETE FROM units")
            conn.execute("DELETE FROM units_fts")
            conn.execute("DELETE FROM unit_entities")
            conn.execute("DELETE FROM unit_embeddings")
            for key in ("state_version", "embedded_count", "embedding_identity"):
                conn.execute("DELETE FROM index_meta WHERE key=?", (key,))

    def _delete_unit(self, conn: sqlite3.Connection, unit_id: str) -> None:
        conn.execute("DELETE FROM units WHERE unit_id=?", (unit_id,))
        conn.execute("DELETE FROM units_fts WHERE unit_id=?", (unit_id,))
        conn.execute("DELETE FROM unit_entities WHERE unit_id=?", (unit_id,))
        conn.execute("DELETE FROM unit_embeddings WHERE unit_id=?", (unit_id,))

    def _write_unit(self, conn: sqlite3.Connection, unit: Unit) -> None:
        conn.execute(
            """INSERT INTO units(unit_id,run_id,event_id,fact_ids_json,frame_ids_json,observed_time,
                   observed_ts,seq,actor_role,action,action_norm,result_state,app,search_text,
                   content_hash,state_version,updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(unit_id) DO UPDATE SET
                   run_id=excluded.run_id,event_id=excluded.event_id,fact_ids_json=excluded.fact_ids_json,
                   frame_ids_json=excluded.frame_ids_json,observed_time=excluded.observed_time,
                   observed_ts=excluded.observed_ts,seq=excluded.seq,actor_role=excluded.actor_role,
                   action=excluded.action,action_norm=excluded.action_norm,result_state=excluded.result_state,
                   app=excluded.app,search_text=excluded.search_text,content_hash=excluded.content_hash,
                   state_version=excluded.state_version,updated_at=excluded.updated_at""",
            (
                unit.unit_id, unit.run_id, unit.event_id, json.dumps(unit.fact_ids, ensure_ascii=False),
                json.dumps(unit.frame_ids, ensure_ascii=False), unit.observed_time, unit.observed_ts,
                unit.seq, unit.actor_role, unit.action, unit.action_norm, unit.result_state, unit.app,
                unit.search_text, unit.content_hash, unit.state_version, utc_now(),
            ),
        )
        conn.execute("DELETE FROM units_fts WHERE unit_id=?", (unit.unit_id,))
        tokens = unit.tokens or set(tokenize_document(unit.search_text))
        conn.execute(
            "INSERT INTO units_fts(unit_id,text) VALUES (?,?)",
            (unit.unit_id, " ".join(sorted(tokens))),
        )
        conn.execute("DELETE FROM unit_entities WHERE unit_id=?", (unit.unit_id,))
        for kind, norm, raw in unit.entities:
            conn.execute(
                "INSERT OR IGNORE INTO unit_entities(unit_id,kind,value_norm,value_raw) VALUES (?,?,?,?)",
                (unit.unit_id, kind, norm, raw),
            )
        # 文本变化后旧向量作废；缺失的向量由 _embed_missing 补。
        conn.execute("DELETE FROM unit_embeddings WHERE unit_id=?", (unit.unit_id,))

    # ------------------------------------------------------------------ 单元
    def _build_units(self, data: SourceData) -> list[Unit]:
        snap = data.snapshot
        units: list[Unit] = []
        for event in data.event_rows:
            event_id = str(event["event_id"])
            facts = data.facts_by_event.get(event_id, [])
            if facts:
                for fact in facts:
                    unit = self._fact_unit(data, event, fact)
                    if unit is not None:
                        units.append(unit)
            else:
                unit = self._event_unit(data, event)
                if unit is not None:
                    units.append(unit)
        return units

    def _fact_unit(self, data: SourceData, event: dict[str, Any], fact: dict[str, Any]) -> Unit | None:
        snap = data.snapshot
        event_id = str(event.get("event_id"))
        fact_json = fact.get("fact") or {}
        evidence_ids = [str(fid) for fid in fact_json.get("evidence_frame_ids") or [] if fid in data.frames]
        observed_id = str(fact.get("observed_frame_id") or "")
        confirmed_members = set(data.event_members.get(event_id, []))
        if observed_id not in confirmed_members:
            # 待定帧/未确认归属不属于确定行为；不能进入检索。
            return None
        frame_ids: list[str] = []
        for fid in [*evidence_ids, observed_id]:
            if fid and fid in data.frames and fid not in frame_ids:
                frame_ids.append(fid)
        observed_frame = data.frames.get(observed_id) or (
            data.frames.get(frame_ids[0]) if frame_ids else None
        )
        observed_time = (
            str(observed_frame["capture_time"]) if observed_frame else str(event.get("first_seen") or "")
        )
        observed_ts = _ts(observed_time)
        seq = int(observed_frame["seq"]) if observed_frame else int(event.get("start_seq") or 0)
        if not observed_time:
            return None
        subject_json = _safe_json(event.get("subject_json"), {})
        subject = str(fact_json.get("subject") or "")
        action = str(fact_json.get("action") or "")
        obj = str(fact_json.get("object") or "")
        result = str(fact_json.get("result") or "")
        app = str(subject_json.get("app") or "")
        actor_role = map_actor(subject)
        action_norm = map_action(action)
        result_state = map_result(result)
        summary = str(event.get("summary") or "")
        description_parts: list[str] = []
        ocr_parts: list[str] = []
        for fid in frame_ids[:3]:
            text = data.evidence_text.get(fid) or {}
            if text.get("description"):
                description_parts.append(text["description"][:900])
            if text.get("ocr"):
                ocr_parts.append(text["ocr"][:1400])
        content_object = str(subject_json.get("content_subject") or "")
        search_text = "\n".join(
            part
            for part in [
                f"事件摘要：{summary}" if summary else "",
                f"应用：{app}" if app else "",
                f"页面对象：{subject_json.get('object') or ''}" if subject_json.get("object") else "",
                f"内容主题：{content_object}" if content_object else "",
                f"主体：{subject} 动作：{action} 对象：{obj} 结果：{result}",
                f"证据描述：{' '.join(description_parts)}" if description_parts else "",
                f"截图文字：{' '.join(ocr_parts)}" if ocr_parts else "",
            ]
            if part
        )
        if len(search_text) < 12:
            return None
        entity_values = [
            app, obj, content_object, subject if actor_role != "self" else "",
            str(subject_json.get("object") or ""),
        ]
        entity_values.extend(_safe_list(fact_json.get("entities")))
        entities = entity_terms_for_document(entity_values)
        for kind, raw in _derived_entities(summary + "\n" + obj + "\n" + " ".join(description_parts)):
            norm = normalize(raw)
            if len(norm) >= 2 and all(item[1] != norm for item in entities):
                entities.append((kind, norm, raw))
        doc_tokens = set(tokenize_document(search_text))
        core_text = "\n".join(
            part for part in [
                summary, app, obj, content_object,
                f"{subject} {action} {obj} {result}", " ".join(description_parts),
            ] if part
        )
        core_tokens = set(tokenize_document(core_text))
        primary_text = "\n".join(
            part for part in [
                summary, app, obj, content_object,
                f"{subject} {action} {obj} {result}",
                str(subject_json.get("object") or ""),
            ] if part
        )
        primary_tokens = set(tokenize_document(primary_text))
        content_hash = sha256_json(
            {
                "summary": summary,
                "subject_json": subject_json,
                "fact": fact_json,
                "frame_ids": frame_ids,
                "evidence_text": {fid: data.evidence_text.get(fid) for fid in frame_ids[:3]},
                "actor_role": actor_role,
                "action_norm": action_norm,
                "result_state": result_state,
            }
        )
        fact_id = str(fact.get("fact_id") or "")
        unit_id = "u-" + hashlib.sha256(
            f"{snap.run_id}|{event_id}|{fact_id}".encode("utf-8")
        ).hexdigest()[:24]
        return Unit(
            unit_id=unit_id,
            run_id=snap.run_id,
            event_id=event_id,
            fact_ids=[fact_id] if fact_id else [],
            frame_ids=frame_ids,
            observed_time=observed_time,
            observed_ts=observed_ts,
            seq=seq,
            actor_role=actor_role,
            action=action,
            action_norm=action_norm,
            result_state=result_state,
            app=app,
            search_text=search_text,
            content_hash=content_hash,
            state_version=snap.state_version,
            entities=entities,
            tokens=doc_tokens,
            core_tokens=core_tokens,
            primary_tokens=primary_tokens,
        )

    def _event_unit(self, data: SourceData, event: dict[str, Any]) -> Unit | None:
        snap = data.snapshot
        event_id = str(event["event_id"])
        summary = str(event.get("summary") or "")
        subject_json = _safe_json(event.get("subject_json"), {})
        members = data.event_members.get(event_id, [])
        if not members:
            return None
        frame_ids = members[:3]
        description = ""
        ocr = ""
        for fid in frame_ids:
            text = data.evidence_text.get(fid) or {}
            description += (text.get("description") or "")[:700]
            ocr += (text.get("ocr") or "")[:900]
        search_text = "\n".join(
            part
            for part in [
                f"事件摘要：{summary}" if summary else "",
                f"主体信息：{json.dumps(subject_json, ensure_ascii=False)}",
                f"证据描述：{description}" if description else "",
                f"截图文字：{ocr}" if ocr else "",
            ]
            if part
        )
        if len(search_text) < 12:
            return None
        entities = entity_terms_for_document(
            [str(subject_json.get("app") or ""), str(subject_json.get("object") or ""),
             str(subject_json.get("content_subject") or "")]
        )
        first = data.frames.get(frame_ids[0]) if frame_ids else None
        observed_time = str(first["capture_time"]) if first else str(event.get("first_seen") or "")
        doc_tokens = set(tokenize_document(search_text))
        core_text = "\n".join(
            part for part in [summary, description, json.dumps(subject_json, ensure_ascii=False)] if part
        )
        core_tokens = set(tokenize_document(core_text))
        primary_tokens = set(tokenize_document("\n".join(
            part for part in [summary, json.dumps(subject_json, ensure_ascii=False)] if part
        )))
        content_hash = sha256_json({"summary": summary, "subject_json": subject_json, "frames": frame_ids})
        unit_id = "u-" + hashlib.sha256(f"{snap.run_id}|{event_id}|event".encode("utf-8")).hexdigest()[:24]
        return Unit(
            unit_id=unit_id,
            run_id=snap.run_id,
            event_id=event_id,
            fact_ids=[],
            frame_ids=frame_ids,
            observed_time=observed_time,
            observed_ts=_ts(observed_time),
            seq=int(first["seq"]) if first else int(event.get("start_seq") or 0),
            actor_role=map_actor(str(subject_json.get("owner_action") or "")),
            action=str(subject_json.get("owner_action") or ""),
            action_norm=map_action(str(subject_json.get("owner_action") or "")),
            result_state="",
            app=str(subject_json.get("app") or ""),
            search_text=search_text,
            content_hash=content_hash,
            state_version=snap.state_version,
            entities=entities,
            tokens=doc_tokens,
            core_tokens=core_tokens,
            primary_tokens=primary_tokens,
        )

    # ------------------------------------------------------------------ 向量
    def _embed_missing(self, units: Iterable[Unit]) -> int:
        if not self.embedder.available:
            try:
                self.embedder.ensure_loaded()
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("embedding 不可用：%s", exc)
                return 0
        identity = self.embedder.identity_id()
        unit_map = {unit.unit_id: unit for unit in units}
        conn = connect(self.db_path)
        try:
            have = {
                str(row["unit_id"])
                for row in conn.execute(
                    "SELECT unit_id FROM unit_embeddings WHERE identity=?", (identity,)
                )
            }
            missing = [unit for unit in units if unit.unit_id not in have]
            if not missing:
                return 0
            embedded = 0
            for start in range(0, len(missing), 16):
                batch = missing[start:start + 16]
                try:
                    vectors = self.embedder.encode_documents([unit.search_text for unit in batch])
                except Exception as exc:  # noqa: BLE001
                    LOGGER.warning("embedding 编码失败：%s", exc)
                    break
                with self._write_lock:
                    conn.execute("BEGIN IMMEDIATE")
                    for unit, vector in zip(batch, vectors):
                        conn.execute(
                            "INSERT OR REPLACE INTO unit_embeddings(unit_id,identity,dim,vector,content_hash,created_at) "
                            "VALUES (?,?,?,?,?,?)",
                            (
                                unit.unit_id, identity, int(vector.shape[0]),
                                np.asarray(vector, dtype=np.float32).tobytes(),
                                unit.content_hash, utc_now(),
                            ),
                        )
                        embedded += 1
                    conn.commit()
            set_meta(conn, "embedding_identity", identity)
            set_meta(conn, "embedded_count", int(
                conn.execute(
                    "SELECT COUNT(*) FROM unit_embeddings WHERE identity=?", (identity,)
                ).fetchone()[0]
            ))
            conn.commit()
            return embedded
        finally:
            conn.close()

    def ensure_vectors(self, unit_ids: Iterable[str]) -> int:
        """查询时补编码缺失/过期向量（新事实立即可查的语义路径）。"""
        ids = [str(uid) for uid in unit_ids]
        if not ids or not self.embedder.available:
            return 0
        identity = self.embedder.identity_id()
        conn = connect(self.db_path)
        try:
            present = {
                str(row["unit_id"])
                for row in conn.execute(
                    f"SELECT unit_id FROM unit_embeddings WHERE identity=? AND unit_id IN "
                    f"({','.join('?' for _ in ids)})",
                    [identity, *ids],
                )
            }
            missing = [uid for uid in ids if uid not in present]
            if not missing:
                return 0
        finally:
            conn.close()
        units = [self.get_unit(uid) for uid in missing]
        valid = []
        for unit in units:
            if unit is None:
                continue
            valid.append(
                Unit(
                    unit_id=unit["unit_id"], run_id=unit["run_id"], event_id=unit["event_id"],
                    fact_ids=[], frame_ids=[], observed_time=unit["observed_time"],
                    observed_ts=unit["observed_ts"], seq=unit["seq"], actor_role=unit["actor_role"],
                    action=unit["action"], action_norm=unit["action_norm"],
                    result_state=unit["result_state"], app=unit["app"],
                    search_text=unit["search_text"], content_hash=unit["content_hash"],
                    state_version=unit["state_version"],
                )
            )
        # _embed_missing 会重新确认 identity，按内容哈希写入。
        return self._embed_missing(valid)

    # ------------------------------------------------------------------ 读取
    def state(self) -> dict[str, Any]:
        conn = connect(self.db_path, readonly=True)
        try:
            meta = {
                str(row["key"]): row["value"]
                for row in conn.execute("SELECT key,value FROM index_meta")
            }
            unit_count = int(conn.execute("SELECT COUNT(*) FROM units").fetchone()[0])
            vector_count = int(conn.execute("SELECT COUNT(*) FROM unit_embeddings").fetchone()[0])
            fts_count = int(conn.execute("SELECT COUNT(*) FROM units_fts").fetchone()[0])
        finally:
            conn.close()
        return {
            "unit_count": unit_count,
            "vector_count": vector_count,
            "fts_count": fts_count,
            "meta": meta,
            "embedding": self.embedder.state(),
            "last_error": self._last_error,
            "tokenizer_version": TOKENIZER_VERSION,
        }

    def units_in_range(self, start_ts: float | None, end_ts: float | None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM units"
        params: list[Any] = []
        clauses = []
        if start_ts is not None:
            clauses.append("observed_ts >= ?")
            params.append(float(start_ts))
        if end_ts is not None:
            clauses.append("observed_ts < ?")
            params.append(float(end_ts))
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        conn = connect(self.db_path, readonly=True)
        try:
            return [dict(row) for row in conn.execute(sql, params)]
        finally:
            conn.close()

    def overlap(self, unit_id: str, terms: list[str], *, core: bool = False,
                primary: bool = False) -> float:
        if not terms:
            return 0.0
        source = self._primary_terms if primary else (self._core_terms if core else self._doc_terms)
        tokens = source.get(unit_id)
        if tokens is None:
            unit = self.get_unit(unit_id) or {}
            tokens = set(tokenize_document(str(unit.get("search_text") or "")))
        hits = sum(1 for term in set(terms) if term in tokens)
        return hits / len(set(terms))

    def lexical_search(self, terms: list[str], limit: int | None = None) -> list[str]:
        expr = fts_match_expr(terms)
        if not expr:
            return []
        conn = connect(self.db_path, readonly=True)
        try:
            rows = conn.execute(
                "SELECT unit_id FROM units_fts WHERE units_fts MATCH ? ORDER BY bm25(units_fts) LIMIT ?",
                (expr, int(limit or self.config.lexical_top_k)),
            ).fetchall()
            return [str(row["unit_id"]) for row in rows]
        except sqlite3.OperationalError as exc:
            LOGGER.warning("FTS 查询失败：%s", exc)
            return []
        finally:
            conn.close()

    def entity_search(self, entities: list[dict[str, str]]) -> list[str]:
        if not entities:
            return []
        conn = connect(self.db_path, readonly=True)
        ordered: list[str] = []
        seen: set[str] = set()
        try:
            for entity in entities:
                norm = normalize(entity.get("norm") or entity.get("value") or "")
                if len(norm) < 2:
                    continue
                variants = {norm}
                if norm.startswith("@"):
                    variants.add(norm[1:])
                else:
                    variants.add("@" + norm)
                for variant in variants:
                    rows = conn.execute(
                        "SELECT DISTINCT unit_id FROM unit_entities "
                        "WHERE value_norm=? OR value_norm LIKE ? LIMIT 1000",
                        (variant, f"%{variant}%"),
                    ).fetchall()
                    for row in rows:
                        uid = str(row["unit_id"])
                        if uid not in seen:
                            seen.add(uid)
                            ordered.append(uid)
        finally:
            conn.close()
        return ordered

    def load_vectors(self) -> tuple[list[str], np.ndarray]:
        identity = self.embedder.identity_id()
        conn = connect(self.db_path, readonly=True)
        try:
            rows = conn.execute(
                "SELECT unit_id, dim, vector FROM unit_embeddings WHERE identity=?", (identity,)
            ).fetchall()
        finally:
            conn.close()
        ids: list[str] = []
        vectors: list[np.ndarray] = []
        for row in rows:
            dim = int(row["dim"] or 0)
            data = row["vector"]
            if not data or dim <= 0 or len(data) != dim * 4:
                continue
            ids.append(str(row["unit_id"]))
            vectors.append(np.frombuffer(data, dtype=np.float32))
        if not vectors:
            return [], np.zeros((0, 0), dtype=np.float32)
        return ids, np.vstack(vectors)

    def get_unit(self, unit_id: str) -> dict[str, Any] | None:
        conn = connect(self.db_path, readonly=True)
        try:
            row = conn.execute("SELECT * FROM units WHERE unit_id=?", (unit_id,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def get_units(self, unit_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        ids = [str(uid) for uid in unit_ids]
        if not ids:
            return {}
        conn = connect(self.db_path, readonly=True)
        try:
            rows = conn.execute(
                f"SELECT * FROM units WHERE unit_id IN ({','.join('?' for _ in ids)})", ids
            ).fetchall()
            return {str(row["unit_id"]): dict(row) for row in rows}
        finally:
            conn.close()

    # ------------------------------------------------------------------ 轮询
    def start_watcher(self) -> None:
        if self._watcher and self._watcher.is_alive():
            return

        def loop() -> None:
            while True:
                try:
                    self.sync()
                except Exception as exc:  # noqa: BLE001
                    self._last_error = str(exc)
                    LOGGER.warning("索引轮询失败：%s", exc)
                time.sleep(max(0.5, self.config.index_poll_seconds))

        self._watcher = threading.Thread(target=loop, name="retrieval-index-watcher", daemon=True)
        self._watcher.start()

    def wait_initial(self, timeout: float = 120.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._last_sync is not None:
                return True
            try:
                self.sync()
                return True
            except Exception as exc:  # noqa: BLE001
                self._last_error = str(exc)
                time.sleep(1.0)
        return False


# ---------------------------------------------------------------------- 工具
def _safe_json(value: Any, default: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value or "null") or default
    except (TypeError, ValueError):
        return default


def _safe_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _ts(value: str | None) -> float:
    dt = parse_iso(value)
    return dt.timestamp() if dt else 0.0


def _derived_entities(text: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for entity in extract_entities(text):
        out.append((str(entity["kind"]), str(entity["value"])))
    return out


__all__ = [
    "RetrievalIndex",
    "SyncResult",
    "Unit",
    "map_action",
    "map_result",
    "map_actor",
]
