"""检索问答确定性测试夹具：最小事件库、证据图片和假 embedding。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from retrieval.config import RetrievalConfig

CST = timezone(timedelta(hours=8))

_SCHEMA = """
CREATE TABLE streams (stream_id TEXT PRIMARY KEY, device_id TEXT NOT NULL, status TEXT NOT NULL,
  active_run_id TEXT, pause_reason TEXT, created_at TEXT NOT NULL);
CREATE TABLE runs (run_id TEXT PRIMARY KEY, stream_id TEXT NOT NULL, parent_run_id TEXT,
  status TEXT NOT NULL, semantic_fingerprint TEXT NOT NULL, effective_config_json TEXT NOT NULL,
  model_identity_json TEXT NOT NULL, prompt_hash TEXT NOT NULL, end_requested INTEGER NOT NULL DEFAULT 0,
  recovery_start_seq INTEGER NOT NULL DEFAULT 1, rebuild_reason TEXT NOT NULL DEFAULT '',
  implementation_version TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL);
CREATE TABLE checkpoints (run_id TEXT PRIMARY KEY, state_version INTEGER NOT NULL DEFAULT 0,
  observed_seq INTEGER NOT NULL DEFAULT 0, stable_seq INTEGER NOT NULL DEFAULT 0, current_event_id TEXT,
  lease_owner TEXT, lease_epoch INTEGER NOT NULL DEFAULT 0, lease_expires_at TEXT);
CREATE TABLE blobs (sha256 TEXT PRIMARY KEY, evidence_path TEXT NOT NULL UNIQUE, size_bytes INTEGER NOT NULL,
  media_type TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE frames (frame_id TEXT PRIMARY KEY, stream_id TEXT NOT NULL, source_key TEXT NOT NULL,
  first_capture_time TEXT, created_at TEXT NOT NULL, UNIQUE (stream_id, source_key));
CREATE TABLE run_frames (run_id TEXT NOT NULL, frame_id TEXT NOT NULL, stream_id TEXT NOT NULL,
  seq INTEGER NOT NULL, capture_time TEXT NOT NULL, capture_utc TEXT NOT NULL, order_key TEXT NOT NULL,
  source_path TEXT NOT NULL, sha256 TEXT NOT NULL, ocr_text TEXT, description_text TEXT,
  input_metadata_json TEXT NOT NULL, input_hash TEXT NOT NULL, PRIMARY KEY (run_id, frame_id));
CREATE TABLE events (run_id TEXT NOT NULL, event_id TEXT NOT NULL, status TEXT NOT NULL,
  start_frame_id TEXT NOT NULL, end_frame_id TEXT, start_seq INTEGER NOT NULL, end_seq INTEGER,
  first_seen TEXT NOT NULL, last_seen TEXT NOT NULL, subject_json TEXT NOT NULL, summary TEXT NOT NULL DEFAULT '',
  summary_state TEXT NOT NULL DEFAULT 'pending', summary_revision INTEGER NOT NULL DEFAULT 0,
  continues_from TEXT, PRIMARY KEY (run_id, event_id));
CREATE TABLE facts (run_id TEXT NOT NULL, fact_id TEXT NOT NULL, event_id TEXT NOT NULL, status TEXT NOT NULL,
  fact_json TEXT NOT NULL, observed_frame_id TEXT NOT NULL, supersedes_fact_id TEXT,
  created_at TEXT NOT NULL, PRIMARY KEY (run_id, fact_id));
CREATE TABLE fact_evidence (run_id TEXT NOT NULL, fact_id TEXT NOT NULL, frame_id TEXT NOT NULL,
  PRIMARY KEY (run_id, fact_id, frame_id));
CREATE TABLE frame_assignments (run_id TEXT NOT NULL, frame_id TEXT NOT NULL, status TEXT NOT NULL,
  event_id TEXT, tentative_event_id TEXT, PRIMARY KEY (run_id, frame_id));
CREATE TABLE pending_intervals (run_id TEXT NOT NULL, pending_id TEXT NOT NULL, start_seq INTEGER NOT NULL,
  end_seq INTEGER NOT NULL, changed_count INTEGER NOT NULL DEFAULT 0, observations_json TEXT NOT NULL,
  status TEXT NOT NULL, lookback_count INTEGER NOT NULL DEFAULT 0, lookback_at TEXT, resolution_json TEXT,
  updated_at TEXT, PRIMARY KEY (run_id, pending_id));
CREATE TABLE failures (failure_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, seq INTEGER, kind TEXT NOT NULL,
  phase TEXT NOT NULL, error_json TEXT NOT NULL, state_version INTEGER NOT NULL, status TEXT NOT NULL,
  created_at TEXT NOT NULL, resolved_at TEXT);
CREATE TABLE review_items (run_id TEXT NOT NULL, review_id TEXT NOT NULL, pending_id TEXT, kind TEXT NOT NULL,
  reason TEXT NOT NULL, candidate_json TEXT NOT NULL, state_version INTEGER NOT NULL, status TEXT NOT NULL,
  resolution_json TEXT, operator TEXT, created_at TEXT NOT NULL, resolved_at TEXT,
  PRIMARY KEY (run_id, review_id));
CREATE TABLE schema_meta (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
"""


def _iso(dt: datetime) -> str:
    return dt.astimezone(CST).isoformat(timespec="seconds")


def make_image(path: Path, seed: int) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    color = ((seed * 37) % 200 + 30, (seed * 67) % 200 + 30, (seed * 97) % 200 + 30)
    Image.new("RGB", (90, 160), color).save(path, format="JPEG", quality=80)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_fixture(
    root: Path,
    events: list[dict[str, Any]],
    *,
    device_id: str = "phone-01",
    run_id: str = "run-test-1",
    active_run_id: str | None = None,
    state_version: int = 10,
) -> Path:
    """构建一个只读源库；events 每个元素描述事件、帧和事实。

    event::

        {"event_id": "e1", "summary": "...", "app": "微信", "status": "closed",
         "frames": [{"time": "2026-11-10T10:00:00+08:00", "desc": "...", "ocr": "...",
                     "pending": false}],
         "last_seen": "optional",
         "facts": [{"fact_id": "f1", "subject": "机主", "action": "查看",
                    "object": "微信聊天界面", "result": "", "status": "active",
                    "evidence_index": 0, "observed_index": 0}]}
    """
    root.mkdir(parents=True, exist_ok=True)
    db = root / "events.sqlite3"
    if db.exists():
        db.unlink()
    evidence_root = root / "evidence" / "sha256"
    evidence_root.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db)
    try:
        conn.executescript(_SCHEMA)
        conn.execute(
            "INSERT INTO streams(stream_id,device_id,status,active_run_id,created_at) VALUES (?,?,'active',NULL,?)",
            (device_id, device_id, _iso(datetime(2026, 11, 10, 9, 0, tzinfo=CST))),
        )
        conn.execute(
            "INSERT INTO runs(run_id,stream_id,status,semantic_fingerprint,effective_config_json,"
            "model_identity_json,prompt_hash,created_at) VALUES (?,?, 'active','fp','{}','{}','p',?)",
            (run_id, device_id, _iso(datetime(2026, 11, 10, 9, 0, tzinfo=CST))),
        )
        seq = 0
        last_event_id = None
        for event_spec in events:
            event_id = str(event_spec["event_id"])
            last_event_id = event_id
            frame_ids: list[str] = []
            first_frame = None
            last_frame = None
            for index, frame_spec in enumerate(event_spec.get("frames") or []):
                seq += 1
                frame_id = f"frame-{event_id}-{index}"
                capture = frame_spec.get("time") or _iso(
                    datetime(2026, 11, 10, 9, 0, tzinfo=CST) + timedelta(minutes=seq)
                )
                capture_dt = datetime.fromisoformat(capture)
                if capture_dt.tzinfo is None:
                    capture_dt = capture_dt.replace(tzinfo=CST)
                temp_path = evidence_root / "_tmp" / f"{event_id}-{index}.jpg"
                sha = make_image(temp_path, seq)
                image_path = evidence_root / sha[:2] / f"{sha}.jpg"
                image_path.parent.mkdir(parents=True, exist_ok=True)
                temp_path.replace(image_path)
                conn.execute(
                    "INSERT OR IGNORE INTO blobs(sha256,evidence_path,size_bytes,media_type,created_at) "
                    "VALUES (?,?,?,?,?)",
                    (sha, str(image_path), image_path.stat().st_size, "image/jpeg", _iso(capture_dt)),
                )
                conn.execute(
                    "INSERT INTO frames(frame_id,stream_id,source_key,first_capture_time,created_at) "
                    "VALUES (?,?,?,?,?)",
                    (frame_id, device_id, f"{event_id}-{index}.jpg", capture, _iso(capture_dt)),
                )
                conn.execute(
                    "INSERT INTO run_frames(run_id,frame_id,stream_id,seq,capture_time,capture_utc,order_key,"
                    "source_path,sha256,ocr_text,description_text,input_metadata_json,input_hash) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        run_id, frame_id, device_id, seq, capture,
                        capture_dt.astimezone(timezone.utc).isoformat(timespec="seconds"),
                        capture, f"{event_id}-{index}.jpg", sha, frame_spec.get("ocr") or "",
                        frame_spec.get("desc") or "", "{}", sha,
                    ),
                )
                frame_ids.append(frame_id)
                if first_frame is None:
                    first_frame = frame_id
                last_frame = frame_id
            if not frame_ids:
                continue
            start_seq = seq - len(frame_ids) + 1
            first_seen = str((event_spec.get("frames") or [{}])[0].get("time") or _iso(
                datetime(2026, 11, 10, 9, 0, tzinfo=CST) + timedelta(minutes=start_seq)
            ))
            last_seen = event_spec.get("last_seen") or str(
                (event_spec.get("frames") or [{}])[-1].get("time") or first_seen
            )
            subject = {
                "app": event_spec.get("app") or "",
                "object": event_spec.get("object") or "",
                "owner_action": event_spec.get("owner_action") or "",
                "content_subject": event_spec.get("content_subject") or "",
            }
            conn.execute(
                "INSERT INTO events(run_id,event_id,status,start_frame_id,end_frame_id,start_seq,end_seq,"
                "first_seen,last_seen,subject_json,summary,summary_state,summary_revision,continues_from) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,'ready',0,?)",
                (
                    run_id, event_id, event_spec.get("status") or "closed", first_frame,
                    None if event_spec.get("status") == "open" else last_frame,
                    start_seq, None if event_spec.get("status") == "open" else seq,
                    first_seen, last_seen, json.dumps(subject, ensure_ascii=False),
                    event_spec.get("summary") or "", event_spec.get("continues_from"),
                ),
            )
            for frame_index, frame_id in enumerate(frame_ids):
                pending = bool((event_spec.get("frames") or [])[frame_index].get("pending"))
                conn.execute(
                    "INSERT INTO frame_assignments(run_id,frame_id,status,event_id,tentative_event_id) "
                    "VALUES (?,?,?,?,?)",
                    (
                        run_id, frame_id, "pending" if pending else "confirmed",
                        None if pending else event_id,
                        event_id if pending else None,
                    ),
                )
            for fact_index, fact_spec in enumerate(event_spec.get("facts") or []):
                fact_id = str(fact_spec.get("fact_id") or f"{event_id}-f{fact_index + 1}")
                evidence_index = int(fact_spec.get("evidence_index") or 0)
                observed_index = int(fact_spec.get("observed_index") or 0)
                evidence_frame = frame_ids[min(evidence_index, len(frame_ids) - 1)]
                observed_frame = frame_ids[min(observed_index, len(frame_ids) - 1)]
                fact_json = {
                    "subject": fact_spec.get("subject") or "机主",
                    "action": fact_spec.get("action") or "查看",
                    "object": fact_spec.get("object") or "",
                    "result": fact_spec.get("result") or "",
                    "op": "add",
                    "scope": "new",
                    "evidence_frame_ids": [evidence_frame],
                }
                conn.execute(
                    "INSERT INTO facts(run_id,fact_id,event_id,status,fact_json,observed_frame_id,"
                    "supersedes_fact_id,created_at) VALUES (?,?,?,?,?,?,?,?)",
                    (
                        run_id, fact_id, event_id, fact_spec.get("status") or "active",
                        json.dumps(fact_json, ensure_ascii=False), observed_frame,
                        fact_spec.get("supersedes_fact_id"), _iso(datetime(2026, 11, 10, 9, 0, tzinfo=CST)),
                    ),
                )
                conn.execute(
                    "INSERT INTO fact_evidence(run_id,fact_id,frame_id) VALUES (?,?,?)",
                    (run_id, fact_id, evidence_frame),
                )
        conn.execute(
            "INSERT INTO checkpoints(run_id,state_version,observed_seq,stable_seq,current_event_id,lease_epoch) "
            "VALUES (?,?,?,?,?,1)",
            (run_id, state_version, seq, seq, last_event_id),
        )
        conn.execute("INSERT INTO schema_meta(version,applied_at) VALUES (1,?)", (_iso(datetime.now(CST)),))
        conn.execute("UPDATE streams SET active_run_id=? WHERE stream_id=?", (active_run_id or run_id, device_id))
        conn.commit()
    finally:
        conn.close()
    return db


def make_config(
    root: Path,
    db: Path,
    *,
    run_id: str | None = None,
    device_id: str = "phone-01",
    **overrides: Any,
) -> RetrievalConfig:
    embedding = {
        "model": "Qwen/Qwen3-Embedding-0.6B",
        "model_path": str(root / "model"),
        "revision": "test-revision",
        "local_files_only": True,
        "max_length": 512,
        "batch_size": 8,
        "device": "cpu",
        "dtype": "float32",
    }
    embedding.update(overrides.pop("embedding", {}) or {})
    vlm = {
        "model": "qwen3-vl-8b-local:latest",
        "base_url": "http://127.0.0.1:9",
        "num_ctx": 8192,
        "temperature": 0.0,
        "max_images": 2,
        "image_scale": 0.5,
        "image_quality": 90,
    }
    vlm.update(overrides.pop("vlm", {}) or {})
    return RetrievalConfig(
        root=root,
        source_db=db,
        source_label="fixture",
        is_acceptance_fixture=False,
        state_db=root / "retrieval.sqlite3",
        thumbnails_dir=root / "thumbnails",
        timezone="Asia/Shanghai",
        default_device_id=device_id,
        source_run_id=run_id,
        default_recent_hours=24,
        just_now_minutes=30,
        page_size=10,
        lexical_top_k=1000,
        vector_top_k=1000,
        rrf_rank_constant=60,
        min_semantic_score=0.30,
        strong_semantic_score=0.58,
        latest_semantic_score=0.80,
        min_lexical_overlap=0.5,
        max_cards=500,
        index_poll_seconds=2,
        first_cards_target_seconds=3,
        complete_answer_target_seconds=15,
        answer_timeout_seconds=60,
        embedding=embedding,
        vlm=vlm,
        scheduler={},
        web={"scheduler_url": "http://127.0.0.1:9"},
    )


class FakeEmbedder:
    """确定性字符袋向量；只用于流程/排序测试，不冒充真实模型结果。"""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim
        self.available = True
        self.error = None
        self._loaded = True

    def identity(self) -> dict[str, Any]:
        return {
            "model": "fake-embedding", "revision": "test", "dimension": self.dim,
            "normalize": "l2", "pooling": "last_token", "query_instruction": "",
            "max_length": 512, "dtype": "float32", "tokenizer": "test",
            "model_path": "/fake", "source": "fixture", "local_files_only": True,
        }

    def identity_id(self) -> str:
        return f"fake-embedding@test|dim={self.dim}|norm=l2|test"

    def state(self) -> dict[str, Any]:
        return {"available": True, "error": None, "dimension": self.dim, "identity": self.identity_id()}

    def ensure_loaded(self) -> None:
        return None

    def _encode(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for index, char in enumerate(str(text)):
                matrix[row, (ord(char) * 31 + index) % self.dim] += 1.0
                matrix[row, (ord(char) * 17 + index * 3) % self.dim] += 0.5
            norm = np.linalg.norm(matrix[row])
            if norm:
                matrix[row] /= norm
        return matrix

    def encode_documents(self, texts):
        return self._encode(list(texts))

    def encode_query(self, question: str):
        return self._encode([question])[0]


__all__ = ["build_fixture", "make_config", "FakeEmbedder", "CST", "_iso"]
