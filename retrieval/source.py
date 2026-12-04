"""只读对接正式事件库（SQLite）。

原则：

* 以 ``mode=ro`` + ``query_only`` 打开源库，绝不执行 journal_mode/写操作；
* 一次读取在短事务中完成，固定 active_run_id、checkpoint 与事件/事实集合；
* 源库繁忙时做有界重试；失败时抛出 :class:`SourceUnavailable`，由调用方显示
  已有快照或错误，不冒充最新数据；
* 证据图片按 SHA-256 在证据池中定位，服务端只返回允许根目录内的文件。
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SourceUnavailable(RuntimeError):
    """源库不可读、无活动流或快照失败。"""


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _json(value: str | None, default: Any) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


@dataclass
class SourceSnapshot:
    snapshot_id: str
    source_path: str
    source_identity: str
    stream_id: str
    device_id: str
    run_id: str
    active_run_id: str
    run_status: str
    state_version: int
    observed_seq: int
    stable_seq: int
    current_event_id: str | None
    captured_at: str
    data_start: str | None
    data_end: str | None
    frame_count: int
    max_seq: int
    event_count: int
    fact_count: int
    corrected_fact_count: int
    pending_frame_count: int
    confirmed_frame_count: int
    open_failure_count: int
    open_review_count: int
    pending_intervals: list[dict[str, Any]] = field(default_factory=list)
    stream_status: str = "active"

    @property
    def unprocessed_frames(self) -> int:
        return max(0, self.max_seq - self.stable_seq)

    def public(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "source_path": self.source_path,
            "source_identity": self.source_identity,
            "stream_id": self.stream_id,
            "device_id": self.device_id,
            "run_id": self.run_id,
            "active_run_id": self.active_run_id,
            "run_status": self.run_status,
            "run_override": self.run_id != self.active_run_id,
            "state_version": self.state_version,
            "observed_seq": self.observed_seq,
            "stable_seq": self.stable_seq,
            "current_event_id": self.current_event_id,
            "captured_at": self.captured_at,
            "data_start": self.data_start,
            "data_end": self.data_end,
            "frame_count": self.frame_count,
            "max_seq": self.max_seq,
            "event_count": self.event_count,
            "fact_count": self.fact_count,
            "corrected_fact_count": self.corrected_fact_count,
            "pending_frame_count": self.pending_frame_count,
            "confirmed_frame_count": self.confirmed_frame_count,
            "open_failure_count": self.open_failure_count,
            "open_review_count": self.open_review_count,
            "pending_intervals": self.pending_intervals,
            "stream_status": self.stream_status,
            "unprocessed_frames": self.unprocessed_frames,
        }


@dataclass
class SourceData:
    snapshot: SourceSnapshot
    event_rows: list[dict[str, Any]]
    facts_by_event: dict[str, list[dict[str, Any]]]
    fact_frame_ids: dict[str, list[str]]
    frames: dict[str, dict[str, Any]]
    event_members: dict[str, list[str]]
    tentative_members: dict[str, list[str]]
    evidence_text: dict[str, dict[str, str]]
    blobs: dict[str, dict[str, Any]]
    event_continues_to: dict[str, list[str]] = field(default_factory=dict)


class SourceReader:
    """正式事件库的只读快照读取器（线程安全，带浅缓存）。"""

    def __init__(
        self,
        db_path: str | Path,
        *,
        evidence_root: str | Path | None = None,
        configured_device_id: str | None = None,
        configured_run_id: str | None = None,
        retries: int = 3,
        retry_backoff: float = 0.5,
    ) -> None:
        self.db_path = Path(db_path).resolve()
        self.evidence_root = (
            Path(evidence_root).resolve()
            if evidence_root
            else (PROJECT_ROOT / "data" / "event_store" / "evidence")
        )
        self.configured_device_id = configured_device_id
        self.configured_run_id = configured_run_id
        self.retries = max(1, int(retries))
        self.retry_backoff = retry_backoff
        self._lock = threading.RLock()
        self._cache: SourceData | None = None
        self._cache_at = 0.0
        self._last_error: str | None = None

    # ------------------------------------------------------------------ 连接
    def _connect(self) -> sqlite3.Connection:
        if not self.db_path.is_file():
            raise SourceUnavailable(f"源事件库不存在：{self.db_path}")
        uri = f"file:{self.db_path}?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=15.0, check_same_thread=False)
        except sqlite3.Error as exc:
            raise SourceUnavailable(f"无法以只读方式打开源事件库：{exc}") from exc
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=1")
        conn.execute("PRAGMA busy_timeout=10000")
        return conn

    def _read(self, fn):
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                conn = self._connect()
                try:
                    return fn(conn)
                finally:
                    conn.close()
            except SourceUnavailable:
                raise
            except sqlite3.OperationalError as exc:
                last = exc
                if attempt + 1 < self.retries:
                    time.sleep(self.retry_backoff * (attempt + 1))
                    continue
                raise SourceUnavailable(f"源事件库读取失败（已重试）：{exc}") from exc
        raise SourceUnavailable(f"源事件库读取失败：{last}")

    # ------------------------------------------------------------------ 快照
    def snapshot(self) -> SourceSnapshot:
        def read(conn: sqlite3.Connection) -> SourceSnapshot:
            conn.execute("BEGIN")
            try:
                return self._read_snapshot(conn)
            finally:
                conn.rollback()

        return self._read(read)

    def _select_stream(self, conn: sqlite3.Connection) -> sqlite3.Row:
        rows = conn.execute("SELECT * FROM streams ORDER BY created_at").fetchall()
        if not rows:
            raise SourceUnavailable("源事件库没有时间流（streams 为空）")
        if self.configured_device_id:
            for row in rows:
                if row["device_id"] == self.configured_device_id or row["stream_id"] == self.configured_device_id:
                    return row
            active = [row for row in rows if row["active_run_id"]]
            raise SourceUnavailable(
                f"配置设备 {self.configured_device_id!r} 不在源库中；"
                f"可用设备：{', '.join(str(r['device_id']) for r in rows)}"
            )
        for row in rows:
            if row["active_run_id"]:
                return row
        return rows[-1]

    def _read_snapshot(self, conn: sqlite3.Connection) -> SourceSnapshot:
        stream = self._select_stream(conn)
        active_run_id = stream["active_run_id"]
        run_id = self.configured_run_id or active_run_id
        if not run_id:
            raise SourceUnavailable("时间流没有活动运行版本（active_run_id 为空）")
        run = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if run is None:
            raise SourceUnavailable(f"运行版本 {run_id} 不存在")
        if str(run["stream_id"]) != str(stream["stream_id"]):
            raise SourceUnavailable(
                f"指定运行版本 {run_id} 属于 {run['stream_id']}，不是当前流 {stream['stream_id']}"
            )
        ck = conn.execute("SELECT * FROM checkpoints WHERE run_id=?", (run_id,)).fetchone()
        if ck is None:
            raise SourceUnavailable(f"运行版本 {run_id} 没有 checkpoint")
        counts = conn.execute(
            "SELECT COUNT(*) n, MIN(capture_time) a, MAX(capture_time) b, MAX(seq) m FROM run_frames WHERE run_id=?",
            (run_id,),
        ).fetchone()
        event_count = conn.execute("SELECT COUNT(*) FROM events WHERE run_id=?", (run_id,)).fetchone()[0]
        fact_rows = conn.execute(
            "SELECT status, COUNT(*) n FROM facts WHERE run_id=? GROUP BY status", (run_id,)
        ).fetchall()
        fact_count = sum(int(r["n"]) for r in fact_rows)
        corrected = sum(int(r["n"]) for r in fact_rows if r["status"] == "corrected")
        assign = conn.execute(
            "SELECT status, COUNT(*) n FROM frame_assignments WHERE run_id=? GROUP BY status", (run_id,)
        ).fetchall()
        pending = sum(int(r["n"]) for r in assign if r["status"] == "pending")
        confirmed = sum(int(r["n"]) for r in assign if r["status"] == "confirmed")
        failures = conn.execute(
            "SELECT COUNT(*) FROM failures WHERE run_id=? AND status='open'", (run_id,)
        ).fetchone()[0]
        reviews = conn.execute(
            "SELECT COUNT(*) FROM review_items WHERE run_id=? AND status='open'", (run_id,)
        ).fetchone()[0]
        intervals = [
            dict(row)
            for row in conn.execute(
                "SELECT pending_id,start_seq,end_seq,changed_count,status,lookback_count FROM pending_intervals "
                "WHERE run_id=? AND status<>'resolved' ORDER BY start_seq",
                (run_id,),
            )
        ]
        stat = os.stat(self.db_path)
        identity = {
            "path": str(self.db_path),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "run_id": run_id,
            "state_version": int(ck["state_version"]),
            "observed_seq": int(ck["observed_seq"]),
            "stable_seq": int(ck["stable_seq"]),
            "schema_meta": int(
                (conn.execute("SELECT MAX(version) FROM schema_meta").fetchone() or [0])[0] or 0
            ),
        }
        snapshot_id = "snap-" + hashlib.sha256(
            json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:20]
        return SourceSnapshot(
            snapshot_id=snapshot_id,
            source_path=str(self.db_path),
            source_identity=json.dumps(identity, sort_keys=True, ensure_ascii=False),
            stream_id=str(stream["stream_id"]),
            device_id=str(stream["device_id"]),
            run_id=str(run_id),
            active_run_id=str(active_run_id or ""),
            run_status=str(run["status"]),
            state_version=int(ck["state_version"]),
            observed_seq=int(ck["observed_seq"]),
            stable_seq=int(ck["stable_seq"]),
            current_event_id=ck["current_event_id"],
            captured_at=datetime.now().astimezone().isoformat(timespec="seconds"),
            data_start=counts["a"],
            data_end=counts["b"],
            frame_count=int(counts["n"]),
            max_seq=int(counts["m"] or 0),
            event_count=int(event_count),
            fact_count=int(fact_count),
            corrected_fact_count=int(corrected),
            pending_frame_count=int(pending),
            confirmed_frame_count=int(confirmed),
            open_failure_count=int(failures),
            open_review_count=int(reviews),
            pending_intervals=intervals,
            stream_status=str(stream["status"]),
        )

    # ------------------------------------------------------------------ 全量当前版本
    def load_current(self, *, force: bool = False, cache_ttl: float = 30.0) -> SourceData:
        """读取当前版本的事件、active 事实、成员帧与证据元数据。

        先用一次短快照核对 run/state_version；相同则复用缓存，避免每个问题都
        重读 8000+ 帧。状态变化/新事实提交会立即失效，不牺牲“下一次查询可查”。
        """
        with self._lock:
            if not force and self._cache is not None:
                try:
                    current = self.snapshot()
                    if (
                        current.run_id == self._cache.snapshot.run_id
                        and current.state_version == self._cache.snapshot.state_version
                        and (time.monotonic() - self._cache_at) < cache_ttl
                    ):
                        return self._cache
                except SourceUnavailable:
                    # 源暂时不可读时保留已有快照与错误状态，不冒充最新。
                    self._last_error = "源库暂时不可读；本次使用已有快照"
                    return self._cache
            data = self._read(self._load_current)
            self._cache = data
            self._cache_at = time.monotonic()
            self._last_error = None
            return data

    def _load_current(self, conn: sqlite3.Connection) -> SourceData:
        conn.execute("BEGIN")
        try:
            return self._load_current_tx(conn)
        finally:
            conn.rollback()

    def _load_current_tx(self, conn: sqlite3.Connection) -> SourceData:
        snap = self._read_snapshot(conn)
        run_id = snap.run_id
        event_rows = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM events WHERE run_id=? ORDER BY start_seq", (run_id,)
            )
        ]
        facts_by_event: dict[str, list[dict[str, Any]]] = {row["event_id"]: [] for row in event_rows}
        fact_frame_ids: dict[str, list[str]] = {}
        facts = conn.execute(
            "SELECT * FROM facts WHERE run_id=? AND status='active' ORDER BY created_at, fact_id",
            (run_id,),
        ).fetchall()
        for row in facts:
            item = dict(row)
            item["fact"] = _json(item.pop("fact_json", None), {})
            facts_by_event.setdefault(item["event_id"], []).append(item)
            fact_frame_ids[item["fact_id"]] = []
        evidence_rows = conn.execute(
            "SELECT fact_id, frame_id FROM fact_evidence WHERE run_id=?", (run_id,)
        ).fetchall()
        for row in evidence_rows:
            fact_frame_ids.setdefault(row["fact_id"], []).append(str(row["frame_id"]))

        frames: dict[str, dict[str, Any]] = {}
        for row in conn.execute(
            "SELECT frame_id,seq,capture_time,capture_utc,order_key,sha256,source_path,input_hash,input_metadata_json "
            "FROM run_frames WHERE run_id=? ORDER BY seq",
            (run_id,),
        ):
            frames[str(row["frame_id"])] = dict(row)

        event_members: dict[str, list[str]] = {row["event_id"]: [] for row in event_rows}
        tentative_members: dict[str, list[str]] = {}
        for row in conn.execute(
            "SELECT frame_id,status,event_id,tentative_event_id FROM frame_assignments WHERE run_id=? ORDER BY frame_id",
            (run_id,),
        ):
            if row["status"] == "confirmed" and row["event_id"]:
                event_members.setdefault(str(row["event_id"]), []).append(str(row["frame_id"]))
            elif row["status"] == "pending" and row["tentative_event_id"]:
                tentative_members.setdefault(str(row["tentative_event_id"]), []).append(str(row["frame_id"]))
        for event_id, members in event_members.items():
            members.sort(key=lambda fid: int(frames.get(fid, {}).get("seq") or 0))

        evidence_text: dict[str, dict[str, str]] = {}
        targets = {fid for ids in fact_frame_ids.values() for fid in ids}
        targets.update(str(fact["observed_frame_id"]) for facts_for_event in facts_by_event.values()
                       for fact in facts_for_event if fact.get("observed_frame_id"))
        needed = targets.copy()
        for members in event_members.values():
            for i, fid in enumerate(members):
                if fid in targets:
                    needed.update(members[max(0, i - 4):i])
        evidence_frame_ids = sorted(needed)
        for start in range(0, len(evidence_frame_ids), 400):
            chunk = evidence_frame_ids[start:start + 400]
            marks = ",".join("?" for _ in chunk)
            for row in conn.execute(
                f"SELECT frame_id,description_text,ocr_text FROM run_frames "
                f"WHERE run_id=? AND frame_id IN ({marks})",
                [run_id, *chunk],
            ):
                evidence_text[str(row["frame_id"])] = {
                    "description": row["description_text"] or "",
                    "ocr": row["ocr_text"] or "",
                }

        shas = sorted({str(row["sha256"]) for row in frames.values()})
        blobs: dict[str, dict[str, Any]] = {}
        for start in range(0, len(shas), 500):
            chunk = shas[start:start + 500]
            marks = ",".join("?" for _ in chunk)
            for row in conn.execute(
                f"SELECT sha256,evidence_path,size_bytes,media_type FROM blobs WHERE sha256 IN ({marks})",
                chunk,
            ):
                blobs[str(row["sha256"])] = dict(row)

        continues_to: dict[str, list[str]] = {}
        for row in event_rows:
            parent = row.get("continues_from")
            if parent:
                continues_to.setdefault(str(parent), []).append(str(row["event_id"]))

        return SourceData(
            snapshot=snap,
            event_rows=event_rows,
            facts_by_event=facts_by_event,
            fact_frame_ids=fact_frame_ids,
            frames=frames,
            event_members=event_members,
            tentative_members=tentative_members,
            evidence_text=evidence_text,
            blobs=blobs,
            event_continues_to=continues_to,
        )

    # ------------------------------------------------------------------ 事件详情
    def frame_texts(self, run_id: str, frame_ids: list[str]) -> dict[str, dict[str, str]]:
        def read(conn: sqlite3.Connection) -> dict[str, dict[str, str]]:
            result = {}
            conn.execute("BEGIN")
            for start in range(0, len(frame_ids), 400):
                batch = frame_ids[start:start + 400]
                marks = ",".join("?" for _ in batch)
                rows = conn.execute(
                    f"SELECT frame_id,description_text,ocr_text FROM run_frames "
                    f"WHERE run_id=? AND frame_id IN ({marks})", [run_id, *batch],
                )
                for row in rows:
                    result[row["frame_id"]] = {
                        "description": row["description_text"] or "", "ocr": row["ocr_text"] or "",
                    }
            return result

        return self._read(read)

    def load_event_detail(self, run_id: str, event_id: str) -> dict[str, Any] | None:
        def read(conn: sqlite3.Connection) -> dict[str, Any] | None:
            conn.execute("BEGIN")
            try:
                event = conn.execute(
                    "SELECT * FROM events WHERE run_id=? AND event_id=?", (run_id, event_id)
                ).fetchone()
                if event is None:
                    return None
                facts = [
                    {**dict(row), "fact": _json(row["fact_json"], {})}
                    for row in conn.execute(
                        "SELECT * FROM facts WHERE run_id=? AND event_id=? ORDER BY created_at, fact_id",
                        (run_id, event_id),
                    )
                ]
                members = [
                    dict(row)
                    for row in conn.execute(
                        "SELECT rf.frame_id,rf.seq,rf.capture_time,rf.capture_utc,rf.order_key,"
                        "rf.sha256,rf.source_path,rf.description_text,rf.ocr_text,"
                        "a.status assignment_status,a.tentative_event_id "
                        "FROM run_frames rf JOIN frame_assignments a "
                        "ON a.run_id=rf.run_id AND a.frame_id=rf.frame_id "
                        "WHERE rf.run_id=? AND (a.event_id=? OR a.tentative_event_id=?) "
                        "ORDER BY rf.seq",
                        (run_id, event_id, event_id),
                    )
                ]
                chain = [
                    dict(row)
                    for row in conn.execute(
                        "WITH RECURSIVE chain(run_id,event_id,depth) AS ("
                        " SELECT run_id,continues_from,1 FROM events WHERE run_id=? AND event_id=?"
                        " UNION ALL SELECT e.run_id,e.continues_from,chain.depth+1 FROM events e"
                        " JOIN chain ON e.run_id=chain.run_id AND e.event_id=chain.event_id"
                        " WHERE e.continues_from IS NOT NULL AND chain.depth<50"
                        ") SELECT c.event_id,c.depth,e.first_seen,e.last_seen,e.summary,e.status "
                        "FROM chain c JOIN events e ON e.run_id=c.run_id AND e.event_id=c.event_id "
                        "ORDER BY c.depth",
                        (run_id, event_id),
                    )
                ]
                children = [
                    dict(row)
                    for row in conn.execute(
                        "SELECT event_id,first_seen,last_seen,summary,status FROM events "
                        "WHERE run_id=? AND continues_from=? ORDER BY start_seq",
                        (run_id, event_id),
                    )
                ]
                return {
                    "event": dict(event),
                    "facts": facts,
                    "frames": members,
                    "continues_chain": chain,
                    "continues_to": children,
                }
            finally:
                conn.rollback()

        return self._read(read)

    # ------------------------------------------------------------------ 证据
    def evidence_path(self, sha256: str, stored_path: str | None = None) -> Path | None:
        sha = (sha256 or "").strip().lower()
        if len(sha) != 64 or any(ch not in "0123456789abcdef" for ch in sha):
            return None
        candidates = [
            self.evidence_root / "sha256" / sha[:2] / f"{sha}.jpg",
            self.evidence_root / "sha256" / sha[:2] / f"{sha}.jpeg",
            self.evidence_root / "sha256" / sha[:2] / f"{sha}.png",
        ]
        if stored_path:
            path = Path(stored_path)
            candidates.append(path)
        allowed_roots = [self.evidence_root.resolve(), PROJECT_ROOT.resolve()]
        for path in candidates:
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if not resolved.is_file():
                continue
            if not any(resolved == root or root in resolved.parents for root in allowed_roots):
                continue
            return resolved
        return None

    def diagnostics(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "source_db": str(self.db_path),
            "source_exists": self.db_path.is_file(),
            "last_error": self._last_error,
        }
        try:
            snap = self.snapshot()
            info.update(snap.public())
            info["ok"] = True
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)
            info.update({"ok": False, "last_error": str(exc)})
        return info


__all__ = [
    "SourceReader",
    "SourceSnapshot",
    "SourceData",
    "SourceUnavailable",
    "parse_iso",
    "PROJECT_ROOT",
]
