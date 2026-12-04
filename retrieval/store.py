"""会话、请求、SSE 事件、引用快照、反馈和审计的持久化。

边界：

* 源事件库只读；这里写 ``retrieval.sqlite3``；
* 请求幂等键 ``(conversation_id, client_request_id)`` 唯一，重发不重复写用户
  消息、不重复推理；
* 每个请求的 SSE 事件带递增 seq 持久化，断线可按 Last-Event-ID 重放；
* 事件/证据版本按内容寻址，历史回答绑定当时的 run/fact/frame/sha；
* 删除会话清理消息/请求/引用/流缓存，但不删除源事件、证据和独立反馈。
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from retrieval.config import RetrievalConfig
from retrieval.db import canonical_json, connect, init_db, new_id, utc_now
from retrieval.query import RetrievalResult
from retrieval.tokenize import tokenize_query


class StoreError(RuntimeError):
    def __init__(self, message: str, *, code: str = "store_error") -> None:
        super().__init__(message)
        self.code = code


class RetrievalStore:
    def __init__(self, config: RetrievalConfig) -> None:
        self.config = config
        self.db_path = config.state_db
        init_db(self.db_path)

    # ------------------------------------------------------------------ 会话
    def create_conversation(self, title: str = "新对话") -> dict[str, Any]:
        conversation_id = new_id("conv")
        now = utc_now()
        conn = connect(self.db_path)
        try:
            conn.execute(
                "INSERT INTO conversations(conversation_id,title,created_at,updated_at) VALUES (?,?,?,?)",
                (conversation_id, title.strip()[:80] or "新对话", now, now),
            )
            conn.commit()
        finally:
            conn.close()
        return self.get_conversation(conversation_id) or {}

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        conn = connect(self.db_path, readonly=True)
        try:
            row = conn.execute(
                "SELECT * FROM conversations WHERE conversation_id=?", (conversation_id,)
            ).fetchone()
            if row is None:
                return None
            item = dict(row)
            item["message_count"] = int(
                conn.execute(
                    "SELECT COUNT(*) FROM messages WHERE conversation_id=?", (conversation_id,)
                ).fetchone()[0]
            )
            return item
        finally:
            conn.close()

    def list_conversations(self, limit: int = 100) -> list[dict[str, Any]]:
        conn = connect(self.db_path, readonly=True)
        try:
            rows = conn.execute(
                "SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id=c.conversation_id) "
                "AS message_count FROM conversations c ORDER BY c.updated_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def touch_conversation(self, conversation_id: str) -> None:
        conn = connect(self.db_path)
        try:
            conn.execute(
                "UPDATE conversations SET updated_at=? WHERE conversation_id=?", (utc_now(), conversation_id)
            )
            conn.commit()
        finally:
            conn.close()

    def delete_conversation(self, conversation_id: str) -> dict[str, Any]:
        conn = connect(self.db_path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            exists = conn.execute(
                "SELECT 1 FROM conversations WHERE conversation_id=?", (conversation_id,)
            ).fetchone()
            if not exists:
                raise StoreError("会话不存在", code="not_found")
            if conn.execute(
                "SELECT 1 FROM query_requests WHERE conversation_id=? AND status='running'",
                (conversation_id,),
            ).fetchone():
                raise StoreError("该会话仍在生成回答，请先取消或等待结束", code="conversation_busy")
            requests = conn.execute(
                "SELECT COUNT(*) FROM query_requests WHERE conversation_id=?", (conversation_id,)
            ).fetchone()[0]
            messages = conn.execute(
                "SELECT COUNT(*) FROM messages WHERE conversation_id=?", (conversation_id,)
            ).fetchone()[0]
            # sources/feedback 不随会话删除；feedback.request_id 由外键 SET NULL。
            conn.execute("DELETE FROM conversations WHERE conversation_id=?", (conversation_id,))
            conn.commit()
            return {"deleted": True, "conversation_id": conversation_id,
                    "requests_deleted": int(requests), "messages_deleted": int(messages)}
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------ 消息
    def add_statement(self, conversation_id: str, content: str) -> dict[str, Any]:
        if not self.get_conversation(conversation_id):
            raise StoreError("会话不存在", code="not_found")
        message_id = new_id("msg")
        now = utc_now()
        conn = connect(self.db_path)
        try:
            conn.execute(
                "INSERT INTO messages(message_id,conversation_id,role,content,source_kind,created_at) "
                "VALUES (?,?,'user',?,'user_statement',?)",
                (message_id, conversation_id, content, now),
            )
            conn.execute(
                "UPDATE conversations SET updated_at=? WHERE conversation_id=?", (now, conversation_id)
            )
            conn.commit()
        finally:
            conn.close()
        return self.get_message(message_id) or {}

    def get_message(self, message_id: str) -> dict[str, Any] | None:
        conn = connect(self.db_path, readonly=True)
        try:
            row = conn.execute("SELECT * FROM messages WHERE message_id=?", (message_id,)).fetchone()
            return self._message_row(row) if row else None
        finally:
            conn.close()

    def list_messages(self, conversation_id: str, limit: int = 200) -> list[dict[str, Any]]:
        conn = connect(self.db_path, readonly=True)
        try:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id=? ORDER BY datetime(created_at), rowid LIMIT ?",
                (conversation_id, int(limit)),
            ).fetchall()
            messages = [self._message_row(row) for row in rows]
            for message in messages:
                if message.get("request_id"):
                    request = conn.execute(
                        "SELECT query_snapshot_id,question FROM query_requests WHERE request_id=?",
                        (message["request_id"],),
                    ).fetchone()
                    if request and request["query_snapshot_id"]:
                        snap = conn.execute(
                            "SELECT cards_json,total_hits FROM query_snapshots WHERE query_snapshot_id=?",
                            (request["query_snapshot_id"],),
                        ).fetchone()
                        if snap:
                            cards = json.loads(snap["cards_json"] or "[]")
                            message["cards"] = cards[: self.config.page_size]
                            message["query_snapshot_id"] = request["query_snapshot_id"]
                            message["total_hits"] = snap["total_hits"]
                    if message["role"] == "assistant" and request:
                        message["query_question"] = request["question"]
                        cards_event = conn.execute(
                            "SELECT payload_json FROM request_events WHERE request_id=? AND type='cards' "
                            "ORDER BY seq DESC LIMIT 1", (message["request_id"],),
                        ).fetchone()
                        if cards_event:
                            message["applied_context"] = json.loads(cards_event["payload_json"]).get("applied_context")
                        answer_event = conn.execute(
                            "SELECT payload_json FROM request_events WHERE request_id=? AND type='citations' "
                            "ORDER BY seq DESC LIMIT 1", (message["request_id"],),
                        ).fetchone()
                        if answer_event:
                            payload = json.loads(answer_event["payload_json"])
                            for key in ("reasoning_notes", "images", "elapsed_ms", "mode", "model",
                                        "model_digest", "prompt_version", "prompt_sha256"):
                                if key in payload:
                                    message[key] = payload[key]
            return messages
        finally:
            conn.close()

    def _message_row(self, row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        for key in ("claims_json", "citations_json"):
            value = item.pop(key, None)
            target = key.replace("_json", "")
            try:
                item[target] = json.loads(value) if value else []
            except (TypeError, ValueError):
                item[target] = []
        return item

    # ------------------------------------------------------------------ 请求
    def create_request(
        self,
        conversation_id: str,
        question: str,
        *,
        client_request_id: str | None,
        timezone: str,
        explicit_filters: dict[str, Any] | None = None,
        reference: dict[str, Any] | None = None,
        rerun_of: str | None = None,
    ) -> dict[str, Any]:
        if not self.get_conversation(conversation_id):
            raise StoreError("会话不存在", code="not_found")
        client_request_id = (client_request_id or new_id("cli")).strip()[:120]
        now = utc_now()
        conn = connect(self.db_path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT * FROM query_requests WHERE conversation_id=? AND client_request_id=?",
                (conversation_id, client_request_id),
            ).fetchone()
            if existing is not None:
                conn.rollback()
                item = dict(existing)
                item["idempotent_replay"] = True
                return item
            request_id = new_id("req")
            message_id = new_id("msg")
            conn.execute(
                "INSERT INTO messages(message_id,conversation_id,role,content,source_kind,request_id,created_at) "
                "VALUES (?,?,'user',?,'user_question',?,?)",
                (message_id, conversation_id, question, request_id, now),
            )
            conn.execute(
                "INSERT INTO query_requests(request_id,conversation_id,client_request_id,question,timezone,"
                "now_iso,explicit_filters_json,reference_json,status,stage,user_message_id,rerun_of,created_at) "
                "VALUES (?,?,?,?,?,?,?,?,'queued','queued',?,?,?)",
                (
                    request_id, conversation_id, client_request_id, question, timezone, now,
                    canonical_json(explicit_filters or {}), canonical_json(reference or {}),
                    message_id, rerun_of, now,
                ),
            )
            title = question.strip().replace("\n", " ")[:30]
            conn.execute(
                "UPDATE conversations SET title=CASE WHEN title='' OR title='新对话' THEN ? ELSE title END,"
                " updated_at=? WHERE conversation_id=?",
                (title or "新对话", now, conversation_id),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM query_requests WHERE request_id=?", (request_id,)).fetchone()
            return dict(row)
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def get_request(self, request_id: str) -> dict[str, Any] | None:
        conn = connect(self.db_path, readonly=True)
        try:
            row = conn.execute("SELECT * FROM query_requests WHERE request_id=?", (request_id,)).fetchone()
            if row is None:
                return None
            item = dict(row)
            for key in ("explicit_filters_json", "reference_json"):
                target = key.replace("_json", "")
                try:
                    item[target] = json.loads(item.pop(key) or "{}")
                except (TypeError, ValueError):
                    item[target] = {}
            try:
                item["plan"] = json.loads(item.pop("plan_json") or "null")
            except (TypeError, ValueError):
                item["plan"] = None
            return item
        finally:
            conn.close()

    def update_request(self, request_id: str, **fields: Any) -> None:
        allowed = {
            "status", "stage", "plan_json", "source_snapshot_id", "query_snapshot_id",
            "assistant_message_id", "cancel_requested", "error_code", "error_message",
            "started_at", "cards_at", "answer_at", "finished_at",
        }
        updates = {key: value for key, value in fields.items() if key in allowed}
        if not updates:
            return
        conn = connect(self.db_path)
        try:
            conn.execute(
                "UPDATE query_requests SET " + ", ".join(f"{key}=?" for key in updates)
                + " WHERE request_id=?",
                [*updates.values(), request_id],
            )
            conn.commit()
        finally:
            conn.close()

    def set_cancel(self, request_id: str) -> None:
        conn = connect(self.db_path)
        try:
            conn.execute(
                "UPDATE query_requests SET cancel_requested=1 WHERE request_id=? AND status IN "
                "('queued','running','clarifying')",
                (request_id,),
            )
            conn.commit()
        finally:
            conn.close()

    def is_cancel_requested(self, request_id: str) -> bool:
        conn = connect(self.db_path, readonly=True)
        try:
            row = conn.execute(
                "SELECT cancel_requested FROM query_requests WHERE request_id=?", (request_id,)
            ).fetchone()
            return bool(row and row[0])
        finally:
            conn.close()

    def recover_interrupted(self) -> int:
        conn = connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT request_id FROM query_requests WHERE status IN ('queued','running')"
            ).fetchall()
            now = utc_now()
            for row in rows:
                request_id = str(row["request_id"])
                conn.execute(
                    "UPDATE query_requests SET status='interrupted', stage='interrupted', finished_at=?, "
                    "error_code='service_restart', error_message='服务重启，请求中断，可重新发送' "
                    "WHERE request_id=?",
                    (now, request_id),
                )
                seq = self._next_seq(conn, request_id)
                conn.execute(
                    "INSERT INTO request_events(request_id,seq,type,payload_json,created_at) VALUES (?,?,?,?,?)",
                    (request_id, seq, "error", canonical_json({
                        "error_code": "service_restart",
                        "message": "服务重启，请求中断；已保留会话和已有结果，可重试。",
                        "retryable": True,
                    }), now),
                )
            conn.commit()
            return len(rows)
        finally:
            conn.close()

    def finish_request(
        self,
        request_id: str,
        *,
        status: str,
        assistant_message_id: str | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> None:
        self.update_request(
            request_id, status=status, finished_at=utc_now(),
            assistant_message_id=assistant_message_id,
            error_code=error_code, error_message=error_message,
        )

    def save_answer_message(
        self,
        request_id: str,
        conversation_id: str,
        *,
        text: str,
        claims: list[dict[str, Any]],
        citations: list[dict[str, Any]],
        verification_status: str,
        answer_version: str,
        request_status: str = "done",
    ) -> str:
        message_id = new_id("msg")
        now = utc_now()
        conn = connect(self.db_path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "INSERT INTO messages(message_id,conversation_id,role,content,source_kind,request_id,"
                "claims_json,citations_json,verification_status,answer_version,created_at) "
                "VALUES (?,?,'assistant',?,'assistant',?,?,?,?,?,?)",
                (
                    message_id, conversation_id, text, request_id,
                    canonical_json(claims), canonical_json(citations), verification_status,
                    answer_version, now,
                ),
            )
            refs = [(request_id,
                     "lupe_routine" if item.get("lupe_dimension") == "routine" else "lupe_preference",
                     item["lupe_key"], item.get("display_summary") or item["lupe_key"], item.get("lupe_version"),
                     request_id)
                    for item in citations if item.get("type") == "lupe" and item.get("lupe_key")]
            conn.executemany(
                "INSERT OR IGNORE INTO layered_query_refs "
                "SELECT ?,s.device_id,s.run_id,?,?,?,? FROM query_requests q "
                "JOIN source_snapshots s ON s.snapshot_id=q.source_snapshot_id WHERE q.request_id=?",
                refs,
            )
            conn.execute(
                "UPDATE query_requests SET assistant_message_id=?, status=?, stage='done', "
                "answer_at=?, finished_at=? WHERE request_id=?",
                (message_id, request_status, now, now, request_id),
            )
            conn.execute(
                "UPDATE conversations SET updated_at=? WHERE conversation_id=?", (now, conversation_id)
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return message_id

    # ------------------------------------------------------------------ 快照
    def save_snapshot(self, result: RetrievalResult) -> tuple[str, list[dict[str, Any]]]:
        """快速保存源快照、查询快照和卡片 JSON。

        事件/证据版本由 :meth:`persist_event_versions` 单独写入；先推送卡片，
        再在后台持久化详情版本，避免概览数百张卡时把首卡拖到数秒以上。
        """
        query_snapshot_id = new_id("qs")
        now = utc_now()
        snapshot = result.snapshot
        cards = []
        conn = connect(self.db_path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "INSERT OR IGNORE INTO source_snapshots(snapshot_id,source_identity,source_path,stream_id,"
                "device_id,run_id,state_version,observed_seq,stable_seq,data_start,data_end,captured_at,payload_json) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    snapshot.snapshot_id, snapshot.source_identity, snapshot.source_path, snapshot.stream_id,
                    snapshot.device_id, snapshot.run_id, snapshot.state_version, snapshot.observed_seq,
                    snapshot.stable_seq, snapshot.data_start, snapshot.data_end, snapshot.captured_at,
                    canonical_json(snapshot.public()),
                ),
            )
            for card in result.cards:
                public_card = {key: value for key, value in card.items() if key != "event_payload"}
                public_card["query_snapshot_id"] = query_snapshot_id
                cards.append(public_card)
            conn.execute(
                "INSERT INTO query_snapshots(query_snapshot_id,request_id,intent,filters_json,"
                "source_snapshot_id,cards_json,total_hits,count_status,ranking,coverage_json,created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    query_snapshot_id, _current_request_id(result),
                    result.plan.intent, canonical_json(result.plan.to_dict()),
                    snapshot.snapshot_id, canonical_json(cards), result.total_hits,
                    result.count_status, result.ranking, canonical_json(result.coverage), now,
                ),
            )
            conn.execute(
                "UPDATE query_requests SET query_snapshot_id=?, source_snapshot_id=?, plan_json=? "
                "WHERE request_id=?",
                (query_snapshot_id, snapshot.snapshot_id, canonical_json(result.plan.to_dict()),
                 _current_request_id(result)),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return query_snapshot_id, cards

    def persist_event_versions(self, result: RetrievalResult, *, start: int = 0,
                               limit: int | None = None) -> int:
        """写入事件/证据版本（内容寻址、幂等）。可在卡片推送后后台执行。"""
        now = utc_now()
        snapshot = result.snapshot
        cards = result.cards[start:] if limit is None else result.cards[start:start + limit]
        written = 0
        conn = connect(self.db_path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            for card in cards:
                payload = card.get("event_payload") or {}
                event_version_id = str(card.get("event_version_id") or "")
                if event_version_id and payload:
                    conn.execute(
                        "INSERT OR IGNORE INTO event_versions(event_version_id,run_id,event_id,"
                        "source_state_version,payload_json,created_at) VALUES (?,?,?,?,?,?)",
                        (
                            event_version_id, str(card.get("run_id") or snapshot.run_id),
                            str(card.get("event_id")), int(snapshot.state_version),
                            canonical_json(payload), now,
                        ),
                    )
                    written += 1
                for frame in _card_frames(payload, card):
                    evidence_version_id = str(frame.get("evidence_version_id") or "")
                    sha = str(frame.get("sha256") or "")
                    if not evidence_version_id or len(sha) != 64:
                        continue
                    conn.execute(
                        "INSERT OR IGNORE INTO evidence_versions(evidence_version_id,run_id,frame_id,seq,"
                        "capture_time,capture_utc,sha256,size_bytes,media_type,source_path,created_at) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            evidence_version_id, str(card.get("run_id") or snapshot.run_id),
                            str(frame.get("frame_id")), frame.get("seq"), frame.get("capture_time"),
                            frame.get("capture_utc"), sha, None, "image/jpeg",
                            frame.get("source_path"), now,
                        ),
                    )
            conn.commit()
            return written
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def card_page(self, query_snapshot_id: str, cursor: int = 0, limit: int | None = None) -> dict[str, Any]:
        page_size = int(limit or self.config.page_size)
        conn = connect(self.db_path, readonly=True)
        try:
            row = conn.execute(
                "SELECT cards_json,total_hits,count_status,ranking,filters_json,coverage_json,source_snapshot_id,"
                "intent FROM query_snapshots WHERE query_snapshot_id=?",
                (query_snapshot_id,),
            ).fetchone()
            if row is None:
                raise StoreError("查询快照不存在", code="not_found")
            cards = json.loads(row["cards_json"] or "[]")
            cursor = max(0, int(cursor))
            page = cards[cursor:cursor + page_size]
            return {
                "query_snapshot_id": query_snapshot_id,
                "cards": page,
                "cursor": cursor,
                "next_cursor": cursor + len(page) if cursor + len(page) < len(cards) else None,
                "total_hits": row["total_hits"],
                "count_status": row["count_status"],
                "ranking": row["ranking"],
                "intent": row["intent"],
                "coverage": json.loads(row["coverage_json"] or "{}"),
                "source_snapshot_id": row["source_snapshot_id"],
            }
        finally:
            conn.close()

    def get_event_version(self, event_version_id: str) -> dict[str, Any] | None:
        conn = connect(self.db_path, readonly=True)
        try:
            row = conn.execute(
                "SELECT payload_json,created_at FROM event_versions WHERE event_version_id=?",
                (event_version_id,),
            ).fetchone()
            if row is None:
                return None
            payload = json.loads(row["payload_json"])
            payload["created_at"] = row["created_at"]
            return payload
        finally:
            conn.close()

    def get_evidence_version(self, evidence_version_id: str) -> dict[str, Any] | None:
        conn = connect(self.db_path, readonly=True)
        try:
            row = conn.execute(
                "SELECT * FROM evidence_versions WHERE evidence_version_id=?", (evidence_version_id,)
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def ensure_evidence_version(self, run_id: str, frame: dict[str, Any]) -> str:
        evidence_version_id = str(frame.get("evidence_version_id") or "")
        if not evidence_version_id:
            raise StoreError("缺少证据版本 ID", code="invalid_evidence")
        conn = connect(self.db_path)
        try:
            conn.execute(
                "INSERT OR IGNORE INTO evidence_versions(evidence_version_id,run_id,frame_id,seq,capture_time,"
                "capture_utc,sha256,size_bytes,media_type,source_path,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    evidence_version_id, run_id, frame.get("frame_id"), frame.get("seq"),
                    frame.get("capture_time"), frame.get("capture_utc"), frame.get("sha256"),
                    None, "image/jpeg", frame.get("source_path"), utc_now(),
                ),
            )
            conn.commit()
        finally:
            conn.close()
        return evidence_version_id

    # ------------------------------------------------------------------ SSE
    def append_event(self, request_id: str, event_type: str, payload: dict[str, Any]) -> int:
        now = utc_now()
        conn = connect(self.db_path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            seq = self._next_seq(conn, request_id)
            conn.execute(
                "INSERT INTO request_events(request_id,seq,type,payload_json,created_at) VALUES (?,?,?,?,?)",
                (request_id, seq, event_type, canonical_json(payload), now),
            )
            conn.commit()
            return seq
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _next_seq(self, conn: sqlite3.Connection, request_id: str) -> int:
        row = conn.execute(
            "SELECT COALESCE(MAX(seq),0)+1 FROM request_events WHERE request_id=?", (request_id,)
        ).fetchone()
        return int(row[0])

    def events_after(self, request_id: str, after_seq: int = 0, limit: int = 500) -> list[dict[str, Any]]:
        conn = connect(self.db_path, readonly=True)
        try:
            rows = conn.execute(
                "SELECT seq,type,payload_json,created_at FROM request_events "
                "WHERE request_id=? AND seq>? ORDER BY seq LIMIT ?",
                (request_id, int(after_seq), int(limit)),
            ).fetchall()
            out = []
            for row in rows:
                try:
                    payload = json.loads(row["payload_json"])
                except (TypeError, ValueError):
                    payload = {}
                out.append({"seq": row["seq"], "type": row["type"], "payload": payload,
                            "created_at": row["created_at"]})
            return out
        finally:
            conn.close()

    # ------------------------------------------------------------------ 上下文
    def conversation_context(self, conversation_id: str, exclude_request_id: str | None = None) -> dict[str, Any]:
        conn = connect(self.db_path, readonly=True)
        try:
            question_rows = conn.execute(
                "SELECT content,request_id FROM messages WHERE conversation_id=? AND role='user' "
                "AND source_kind='user_question' AND (? IS NULL OR request_id<>?) "
                "ORDER BY datetime(created_at) DESC, rowid DESC LIMIT 8",
                (conversation_id, exclude_request_id, exclude_request_id),
            ).fetchall()
            last_question_row = None
            for candidate in question_rows:
                if _has_topic_question(str(candidate["content"] or "")):
                    last_question_row = candidate
                    break
            if last_question_row is None and question_rows:
                last_question_row = question_rows[0]
            immediate_row = question_rows[0] if question_rows else None
            last_assistant = conn.execute(
                "SELECT * FROM messages WHERE conversation_id=? AND role='assistant' "
                "ORDER BY datetime(created_at) DESC, rowid DESC LIMIT 1",
                (conversation_id,),
            ).fetchone()
            statements = [
                str(row["content"])
                for row in conn.execute(
                    "SELECT content FROM messages WHERE conversation_id=? AND role='user' "
                    "AND source_kind='user_statement' ORDER BY datetime(created_at) DESC, rowid DESC LIMIT 5",
                    (conversation_id,),
                )
            ]
            last_cards: list[dict[str, Any]] = []
            snapshot_id = None
            selected_event_id = None
            selected_event_version_id = None
            if immediate_row is not None and immediate_row["request_id"]:
                ref_req = conn.execute(
                    "SELECT plan_json FROM query_requests WHERE request_id=?",
                    (immediate_row["request_id"],),
                ).fetchone()
                if ref_req and ref_req["plan_json"]:
                    try:
                        ref_plan = json.loads(ref_req["plan_json"])
                        selected_event_id = ref_plan.get("reference_event_id")
                        selected_event_version_id = ref_plan.get("reference_event_version_id")
                    except (TypeError, ValueError):
                        pass
            if last_assistant is not None and last_assistant["request_id"]:
                req = conn.execute(
                    "SELECT query_snapshot_id FROM query_requests WHERE request_id=?",
                    (last_assistant["request_id"],),
                ).fetchone()
                if req and req["query_snapshot_id"]:
                    snapshot_id = req["query_snapshot_id"]
                    snap = conn.execute(
                        "SELECT cards_json FROM query_snapshots WHERE query_snapshot_id=?",
                        (snapshot_id,),
                    ).fetchone()
                    if snap:
                        all_cards = json.loads(snap["cards_json"] or "[]")
                        last_cards = [_card_brief(card) for card in all_cards[:10]]
            return {
                "last_question": last_question_row["content"] if last_question_row else "",
                "last_request_id": last_question_row["request_id"] if last_question_row else None,
                "last_cards": last_cards,
                "last_snapshot_id": snapshot_id,
                "selected_event_id": selected_event_id,
                "selected_event_version_id": selected_event_version_id,
                "user_statements": statements,
            }
        finally:
            conn.close()

    # ------------------------------------------------------------------ 反馈
    def layered_query_refs(self, request_id: str) -> list[dict]:
        conn = connect(self.db_path, readonly=True)
        try:
            return [dict(row) for row in conn.execute(
                "SELECT * FROM layered_query_refs WHERE request_id=? ORDER BY kind,ref_key", (request_id,),
            )]
        finally:
            conn.close()

    def layered_feedback(self, device_id: str, run_id: str) -> dict:
        conn = connect(self.db_path, readonly=True)
        try:
            rows = conn.execute("""
                WITH votes AS (
                    SELECT r.kind,r.ref_key, f.kind AS vote,
                           ROW_NUMBER() OVER (PARTITION BY r.request_id,r.kind,r.ref_key
                                              ORDER BY f.rowid DESC) AS seq
                    FROM layered_query_refs r JOIN query_requests q USING(request_id)
                    JOIN feedback f USING(request_id)
                    WHERE r.device_id=? AND r.run_id=? AND f.target_type='answer'
                      AND f.kind IN ('thumbs_up','thumbs_down','preference_inaccurate')
                      AND f.created_at>=strftime('%Y-%m-%dT%H:%M:%S','now','-30 days')
                      AND (f.message_id IS NULL OR f.message_id=q.assistant_message_id)
                      AND (f.conversation_id IS NULL OR f.conversation_id=q.conversation_id)
                )
                SELECT kind,ref_key,SUM(vote='thumbs_up') positive,SUM(vote<>'thumbs_up') negative
                FROM votes WHERE seq=1 GROUP BY kind,ref_key
            """, (device_id, run_id)).fetchall()
            return {(row["kind"], row["ref_key"]): dict(row) for row in rows}
        finally:
            conn.close()

    def add_feedback(
        self,
        *,
        conversation_id: str | None,
        request_id: str | None,
        message_id: str | None,
        target_type: str,
        target_id: str,
        kind: str,
        comment: str,
        suggested_text: str = "",
        original: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        feedback_id = new_id("fb")
        conn = connect(self.db_path)
        try:
            conn.execute(
                "INSERT INTO feedback(feedback_id,conversation_id,request_id,message_id,target_type,target_id,"
                "kind,comment,suggested_text,original_json,status,created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,'pending',?)",
                (
                    feedback_id, conversation_id, request_id, message_id, target_type, target_id,
                    kind, comment, suggested_text, canonical_json(original or {}), utc_now(),
                ),
            )
            conn.commit()
        finally:
            conn.close()
        return self.get_feedback(feedback_id) or {}

    def get_feedback(self, feedback_id: str) -> dict[str, Any] | None:
        conn = connect(self.db_path, readonly=True)
        try:
            row = conn.execute("SELECT * FROM feedback WHERE feedback_id=?", (feedback_id,)).fetchone()
            if row is None:
                return None
            item = dict(row)
            try:
                item["original"] = json.loads(item.pop("original_json") or "{}")
            except (TypeError, ValueError):
                item["original"] = {}
            return item
        finally:
            conn.close()

    def list_feedback(self, limit: int = 100) -> list[dict[str, Any]]:
        conn = connect(self.db_path, readonly=True)
        try:
            rows = conn.execute(
                "SELECT * FROM feedback ORDER BY created_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
            out = []
            for row in rows:
                item = dict(row)
                try:
                    item["original"] = json.loads(item.pop("original_json") or "{}")
                except (TypeError, ValueError):
                    item["original"] = {}
                out.append(item)
            return out
        finally:
            conn.close()

    # ------------------------------------------------------------------ 审计
    def audit(self, request_id: str | None, stage: str, details: dict[str, Any], elapsed_ms: int = 0) -> None:
        conn = connect(self.db_path)
        try:
            conn.execute(
                "INSERT INTO retrieval_audit(audit_id,request_id,stage,details_json,elapsed_ms,created_at) "
                "VALUES (?,?,?,?,?,?)",
                (new_id("audit"), request_id, stage, canonical_json(details), int(elapsed_ms), utc_now()),
            )
            conn.commit()
        finally:
            conn.close()

    def request_timing(self, request_id: str) -> dict[str, Any] | None:
        conn = connect(self.db_path, readonly=True)
        try:
            row = conn.execute(
                "SELECT request_id,status,stage,created_at,started_at,cards_at,answer_at,finished_at,"
                "source_snapshot_id,query_snapshot_id,error_code,error_message,cancel_requested "
                "FROM query_requests WHERE request_id=?",
                (request_id,),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()


_FOLLOWUP_NOISE = {
    "什么", "怎么", "如何", "这个", "那个", "这篇", "那篇", "这些", "那些", "它",
    "后来", "然后", "之后", "接着", "继续", "相关", "记录", "内容", "还有", "别的",
    "打开", "全部", "截图", "第一", "第二", "第三", "一篇", "一张", "一条", "一段",
    "讲的", "说的", "价格", "多少", "哪个", "哪里", "时候",
}


def _has_topic_question(text: str) -> bool:
    import re as _re

    cleaned = _re.sub(r"第[一二三四五六七八九十\d]+[个张条篇次段]", " ", str(text or ""))
    terms = [term for term in tokenize_query(cleaned) if len(term) >= 2]
    return any(term not in _FOLLOWUP_NOISE for term in terms)


def _current_request_id(result: RetrievalResult) -> str:
    request_id = getattr(result, "request_id", None)
    if not request_id:
        raise StoreError("检索结果未绑定 request_id，不能保存快照", code="missing_request_id")
    return str(request_id)


def _card_frames(payload: dict[str, Any], card: dict[str, Any]) -> Iterable[dict[str, Any]]:
    seen: set[str] = set()
    for collection in (payload.get("frames") or [], payload.get("pending_frames") or [],
                       card.get("matched_frames") or []):
        for frame in collection:
            key = str(frame.get("evidence_version_id") or frame.get("sha256") or "")
            if key and key not in seen:
                seen.add(key)
                yield frame


def _card_brief(card: dict[str, Any]) -> dict[str, Any]:
    return {
        "event_version_id": card.get("event_version_id"),
        "event_id": card.get("event_id"),
        "summary": card.get("summary"),
        "matched_observed_time": card.get("matched_observed_time"),
        "last_seen": card.get("last_seen"),
        "matched_frames": (card.get("matched_frames") or [])[:1],
        "app": card.get("app"),
    }


__all__ = ["RetrievalStore", "StoreError"]
