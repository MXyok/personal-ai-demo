"""事件聚合状态机：same/new/defer、回填、回看、复核、接续、摘要和恢复。

模型调用在数据库写事务外完成；每次提交在 BEGIN IMMEDIATE 内核对租约、
状态版本和输入指纹。程序分配事件、事实和判定 ID。
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from src.config import Settings
from src.utils import atomic_write_text
from tools.event_context import (
    ContextLimit,
    build_init_context,
    build_lookback_context,
    build_pair_context,
    build_summary_context,
    facts_for_event,
    original_time,
    pending_state,
)
from tools.event_ingest import IngestResult, PreparedBatch
from tools.event_judge import (
    EventJudge,
    EntryContinuityConflict,
    ImageRef,
    ModelCallError,
    ModelResponseError,
    summary_guard,
)
from tools.event_store import (
    EventStore,
    Lease,
    LeaseBusy,
    StaleState,
    canonical_json,
    hash_json,
    new_id,
    parse_iso,
    utc_now,
)


class EngineError(RuntimeError):
    pass


class ReviewRequired(EngineError):
    def __init__(self, message: str, *, review_id: str | None = None,
                 pending_id: str | None = None) -> None:
        self.review_id = review_id
        self.pending_id = pending_id
        super().__init__(message)


class ModelFailure(EngineError):
    def __init__(self, message: str, *, failure_id: str | None = None,
                 stage: str = "") -> None:
        self.failure_id = failure_id
        self.stage = stage
        super().__init__(message)


class ConflictError(EngineError):
    pass


class ExportPending(EngineError):
    def __init__(self, message: str, *, result: dict[str, Any] | None = None) -> None:
        self.result = result or {}
        super().__init__(message)


class ModelChangeRequired(EngineError):
    pass


def _json(value: str | None, default: Any) -> Any:
    try:
        return json.loads(value) if value else default
    except json.JSONDecodeError:
        return default


@dataclass
class RunOutcome:
    stream_id: str
    run_id: str
    status: str
    observed_seq: int
    stable_seq: int
    total_frames: int
    state_version: int
    processed_now: int = 0
    events_total: int = 0
    events_closed: int = 0
    pending_frames: int = 0
    summary_pending: int = 0
    paused_reason: str = ""
    review_id: str = ""
    failure_id: str = ""
    export_revision: str = ""
    notes: list[str] = field(default_factory=list)
    calls: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "stream_id": self.stream_id,
            "run_id": self.run_id,
            "status": self.status,
            "observed_seq": self.observed_seq,
            "stable_seq": self.stable_seq,
            "total_frames": self.total_frames,
            "state_version": self.state_version,
            "processed_now": self.processed_now,
            "events_total": self.events_total,
            "events_closed": self.events_closed,
            "pending_frames": self.pending_frames,
            "summary_pending": self.summary_pending,
            "paused_reason": self.paused_reason,
            "review_id": self.review_id,
            "failure_id": self.failure_id,
            "export_revision": self.export_revision,
            "notes": self.notes,
            "calls": self.calls,
        }


class EventEngine:
    def __init__(self, settings: Settings, judge: Any | None = None,
                 hooks: dict[str, Callable[..., Any]] | None = None) -> None:
        self.settings = settings
        self.store = EventStore(settings)
        self.judge = judge if judge is not None else EventJudge(settings)
        self.hooks = hooks or {}
        self.identity_cache: dict[str, Any] | None = None

    # ------------------------------------------------------------------ 工具
    def _hook(self, name: str, **payload: Any) -> None:
        callback = self.hooks.get(name)
        if callback is not None:
            callback(**payload)

    def _identity(self) -> dict[str, Any]:
        if self.identity_cache is None:
            if hasattr(self.judge, "identity"):
                self.identity_cache = dict(self.judge.identity())
            else:  # pragma: no cover - 测试替身
                self.identity_cache = {"name": "fake", "digest": "fake"}
        return self.identity_cache

    def _effective_config(self) -> dict[str, Any]:
        if hasattr(self.judge, "effective_config"):
            return dict(self.judge.effective_config())
        return {"judge": type(self.judge).__name__}

    def _prompt_hash(self) -> str:
        if hasattr(self.judge, "prompt_hash"):
            return str(self.judge.prompt_hash())
        return hash_json(self._effective_config())

    def _semantic_fingerprint(self) -> str:
        identity = self._identity()
        if hasattr(self.judge, "semantic_fingerprint"):
            return str(self.judge.semantic_fingerprint(identity))
        return hash_json({"config": self._effective_config(), "identity": identity})

    def ensure_preflight(self) -> dict[str, Any]:
        self.store.initialize()
        if hasattr(self.judge, "ensure_available"):
            identity = dict(self.judge.ensure_available())
        else:
            identity = self._identity()
        self.identity_cache = identity
        config = self._effective_config()
        fingerprint = self._semantic_fingerprint()
        artifact = {
            "checked_at": utc_now(),
            "model_identity": identity,
            "effective_config": config,
            "semantic_fingerprint": fingerprint,
            "prompt_hash": self._prompt_hash(),
            "store": str(self.store.db_path),
            "evidence_root": str(self.store.evidence_root),
            "export_root": str(self.store.export_root),
        }
        atomic_write_text(
            self.store.db_path.parent / "preflight.json",
            json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        )
        return artifact

    def _run_identity_matches(self, run: Any) -> bool:
        prior = _json(run["model_identity_json"], {})
        current = self._identity()
        prior_name = str(prior.get("name") or prior.get("model") or "")
        current_name = str(current.get("name") or current.get("model") or "")
        prior_digest = str(prior.get("digest") or "")
        current_digest = str(current.get("digest") or "")
        if prior_name and current_name and prior_name != current_name:
            return False
        if prior_digest and current_digest and prior_digest != current_digest:
            return False
        return True

    # ------------------------------------------------------------------ 查询
    def _frame(self, run_id: str, seq: int) -> Any:
        row = self.store.query_one(
            "SELECT * FROM run_frames WHERE run_id = ? AND seq = ?", (run_id, seq)
        )
        if row is None:
            raise EngineError(f"运行版本 {run_id} 缺少 seq={seq} 的帧")
        return row

    def _frame_by_id(self, run_id: str, frame_id: str) -> Any:
        row = self.store.query_one(
            "SELECT * FROM run_frames WHERE run_id = ? AND frame_id = ?", (run_id, frame_id)
        )
        if row is None:
            raise EngineError(f"运行版本 {run_id} 缺少帧 {frame_id}")
        return row

    def _event(self, run_id: str, event_id: str | None) -> Any:
        if not event_id:
            return None
        return self.store.query_one(
            "SELECT * FROM events WHERE run_id = ? AND event_id = ?", (run_id, event_id)
        )

    def _current_event(self, run: Any, checkpoint: Any) -> Any:
        return self._event(run["run_id"], checkpoint["current_event_id"])

    def _pending_row(self, run_id: str) -> Any:
        return self.store.query_one(
            "SELECT * FROM pending_intervals WHERE run_id = ? AND status IN ('open','review')"
            " ORDER BY start_seq DESC LIMIT 1",
            (run_id,),
        )

    def _pending(self, run_id: str) -> dict[str, Any] | None:
        raw = self._pending_row(run_id)
        if raw is None:
            return None
        observations = _json(raw["observations_json"], [])
        return {
            "pending_id": raw["pending_id"],
            "start_seq": int(raw["start_seq"]),
            "end_seq": int(raw["end_seq"]),
            "changed_count": int(raw["changed_count"]),
            "status": raw["status"],
            "lookback_count": int(raw["lookback_count"]),
            "observations": observations if isinstance(observations, list) else [],
        }

    def _evidence_path(self, sha256: str) -> Path:
        row = self.store.query_one("SELECT evidence_path FROM blobs WHERE sha256 = ?", (sha256,))
        if row is None:
            raise EngineError(f"证据池缺少内容 {sha256}")
        path = Path(row["evidence_path"])
        if not path.is_file():
            raise EngineError(f"证据文件缺失：{path}")
        return path

    def _image_ref(self, row: Any) -> ImageRef:
        return ImageRef(
            frame_id=row["frame_id"], seq=int(row["seq"]),
            path=self._evidence_path(row["sha256"]), sha256=row["sha256"],
        )

    def _frames_between(self, run_id: str, start: int, end: int) -> list[Any]:
        return list(self.store.query(
            "SELECT * FROM run_frames WHERE run_id = ? AND seq BETWEEN ? AND ? ORDER BY seq",
            (run_id, start, end),
        ))

    def _event_facts(self, run_id: str, event_id: str, active_only: bool = True) -> list[dict[str, Any]]:
        return facts_for_event(self.store, run_id, event_id, active_only=active_only)

    def _call_stats(self, run_id: str) -> int:
        row = self.store.query_one(
            "SELECT COUNT(*) AS n FROM call_attempts WHERE run_id = ?", (run_id,)
        )
        return int(row["n"] or 0)

    # ------------------------------------------------------------------ 版本与入口
    def ingest(
        self,
        batch: PreparedBatch,
        *,
        stream_id: str,
        device_id: str,
        allow_model_change: bool = False,
        rebuild: bool = False,
    ) -> IngestResult:
        from tools.event_ingest import ingest_batch
        self.store.initialize()
        return ingest_batch(
            self.settings, self.store, batch,
            stream_id=stream_id, device_id=device_id,
            semantic_fingerprint=self._semantic_fingerprint(),
            effective_config=self._effective_config(),
            model_identity=self._identity(),
            prompt_hash=self._prompt_hash(),
            allow_model_change=allow_model_change,
            rebuild=rebuild,
        )

    def _rebuild_existing(self, stream_id: str, *, reason: str,
                          allow_model_change: bool,
                          recovery_start_seq: int = 1) -> str:
        active = self.store.active_run(stream_id)
        if active is None:
            raise EngineError(f"时间流 {stream_id} 没有活动版本可重算")
        if not allow_model_change and not self._run_identity_matches(active):
            raise ModelChangeRequired(
                "当前模型身份与活动版本不同；模型替换需要 --allow-model-change 显式确认"
            )
        with self.store.transaction() as conn:
            stream = conn.execute(
                "SELECT * FROM streams WHERE stream_id = ?", (stream_id,)
            ).fetchone()
            frames = list(conn.execute(
                "SELECT * FROM run_frames WHERE run_id = ? ORDER BY seq", (active["run_id"],)
            ))
            new_run = self.store.create_run(
                conn, stream_id=stream_id, parent_run_id=active["run_id"],
                semantic_fingerprint=self._semantic_fingerprint(),
                effective_config=self._effective_config(),
                model_identity=self._identity(), prompt_hash=self._prompt_hash(),
                recovery_start_seq=max(1, int(recovery_start_seq)), rebuild_reason=reason,
                end_requested=int(stream["status"] == "ended" or active["end_requested"]),
            )
            for item in frames:
                conn.execute(
                    "INSERT INTO run_frames(run_id, frame_id, stream_id, seq, capture_time,"
                    " capture_utc, order_key, source_path, sha256, ocr_text, description_text,"
                    " input_metadata_json, input_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (new_run, item["frame_id"], stream_id, item["seq"], item["capture_time"],
                     item["capture_utc"], item["order_key"], item["source_path"], item["sha256"],
                     item["ocr_text"], item["description_text"], item["input_metadata_json"],
                     item["input_hash"]),
                )
            self.store.set_active_run(conn, stream_id, new_run)
        return new_run

    def rebuild(self, stream_id: str, *, allow_model_change: bool = False,
                reason: str = "explicit_rebuild",
                recovery_start_seq: int = 1) -> str:
        """基于既有采集创建新版本；可指定恢复起点以复用已确认前缀。"""
        self.ensure_preflight()
        return self._rebuild_existing(
            stream_id, reason=reason, allow_model_change=allow_model_change,
            recovery_start_seq=recovery_start_seq,
        )

    def resolve_run(self, stream_id: str, run_id: str | None = None, *,
                    allow_model_change: bool = False, create_rebuild: bool = False) -> Any:
        stream = self.store.get_stream(stream_id)
        if stream is None:
            raise EngineError(f"时间流不存在：{stream_id}")
        run = self.store.get_run(run_id) if run_id else self.store.active_run(stream_id)
        if run is None:
            raise EngineError(f"时间流 {stream_id} 没有运行版本")
        if run["stream_id"] != stream_id:
            raise EngineError(f"运行版本 {run['run_id']} 不属于时间流 {stream_id}")
        if run_id and stream["active_run_id"] != run_id and run["status"] in ("active", "paused"):
            raise EngineError(
                f"运行版本 {run_id} 不是活动版本（活动版本 {stream['active_run_id']}）；"
                "请使用 verify/export 显式读取旧版本"
            )
        if not self._run_identity_matches(run):
            if not allow_model_change:
                raise ModelChangeRequired(
                    "当前模型身份与运行版本不同；模型替换需要 --allow-model-change 显式确认"
                )
            run = self.store.get_run(self._rebuild_existing(
                stream_id, reason="model_changed", allow_model_change=True
            ))
        if run["semantic_fingerprint"] != self._semantic_fingerprint():
            if run["status"] in ("active", "paused"):
                if create_rebuild or run["status"] == "paused":
                    run = self.store.get_run(self._rebuild_existing(
                        stream_id, reason="semantic_config_changed",
                        allow_model_change=allow_model_change,
                    ))
                else:
                    # 配置变化但当前操作是普通续跑：安全起见从流首生成新版本。
                    run = self.store.get_run(self._rebuild_existing(
                        stream_id, reason="semantic_config_changed",
                        allow_model_change=allow_model_change,
                    ))
        return run

    def run(
        self,
        stream_id: str,
        *,
        run_id: str | None = None,
        limit: int = 0,
        allow_model_change: bool = False,
        operation: str = "run",
    ) -> RunOutcome:
        self.ensure_preflight()
        self.store.initialize()
        run = self.resolve_run(stream_id, run_id, allow_model_change=allow_model_change)
        stream = self.store.get_stream(stream_id)
        if stream["status"] == "paused" and stream["pause_reason"] == "review":
            review = self.store.query_one(
                "SELECT * FROM review_items WHERE run_id = ? AND status = 'open'"
                " ORDER BY created_at DESC LIMIT 1",
                (run["run_id"],),
            )
            raise ReviewRequired(
                "时间流暂停，需先提交复核解决方案",
                review_id=review["review_id"] if review else None,
                pending_id=review["pending_id"] if review else None,
            )
        if run["status"] == "completed":
            from tools.event_export import EventExporter
            export = EventExporter(self.store).export(stream_id, run["run_id"])
            return self._outcome(stream_id, run["run_id"],
                                 export_revision=export["export_revision"])
        try:
            lease = Lease(self.store, run["run_id"]).acquire()
        except LeaseBusy as exc:
            raise ConflictError(str(exc)) from exc
        try:
            self.store.mark_running_calls_interrupted(run["run_id"])
            # 清除模型失败暂停，允许从失败位置重试；复核暂停必须走 review。
            with self.store.transaction() as conn:
                current_stream = conn.execute(
                    "SELECT * FROM streams WHERE stream_id = ?", (stream_id,)
                ).fetchone()
                if current_stream["status"] == "paused" and current_stream["pause_reason"] != "review":
                    conn.execute(
                        "UPDATE streams SET status = 'active', pause_reason = NULL WHERE stream_id = ?",
                        (stream_id,),
                    )
                conn.execute(
                    "UPDATE runs SET status = 'active' WHERE run_id = ? AND status = 'paused'",
                    (run["run_id"],),
                )
                conn.execute(
                    "UPDATE checkpoints SET lease_owner = ?, lease_epoch = ?, lease_expires_at ="
                    " COALESCE(lease_expires_at, ?) WHERE run_id = ?",
                    (lease.owner, lease.epoch, utc_now(), run["run_id"]),
                )
            run = self.store.get_run(run["run_id"])
            self._copy_prefix(run, lease)
            started = time.perf_counter()
            processed = 0
            notes: list[str] = []
            while True:
                checkpoint = self.store.checkpoint(run["run_id"])
                total = int(self.store.query_one(
                    "SELECT COUNT(*) AS n FROM run_frames WHERE run_id = ?", (run["run_id"],)
                )["n"])
                if checkpoint["observed_seq"] >= total:
                    break
                if limit and processed >= limit:
                    notes.append(f"本次按 --limit 处理 {processed} 帧，保留开放状态")
                    break
                self._hook("before_frame", run=run, seq=int(checkpoint["observed_seq"]) + 1)
                outcome = self._consume_one(run, lease, int(checkpoint["observed_seq"]) + 1)
                processed += 1
                self._hook("after_frame", run=run, seq=outcome.get("seq"), outcome=outcome)
                if outcome.get("paused"):
                    break
            checkpoint = self.store.checkpoint(run["run_id"])
            total = int(self.store.query_one(
                "SELECT COUNT(*) AS n FROM run_frames WHERE run_id = ?", (run["run_id"],)
            )["n"])
            # 摘要失败不推进帧，但必须独立重试。
            self.drain_summaries(run, lease)
            final_run = self.store.get_run(run["run_id"])
            export = None
            export_error = None
            if final_run["end_requested"] and checkpoint["observed_seq"] >= total:
                try:
                    export = self.finalize_locked(run, lease)
                except ReviewRequired:
                    raise
                except ModelFailure:
                    raise
            else:
                try:
                    from tools.event_export import EventExporter
                    export = EventExporter(self.store).export(stream_id, run["run_id"])
                except Exception as exc:  # noqa: BLE001
                    export_error = str(exc)
            checkpoint = self.store.checkpoint(run["run_id"])
            counts = self._counts(run["run_id"])
            outcome = RunOutcome(
                stream_id=stream_id, run_id=run["run_id"],
                status=self.store.get_stream(stream_id)["status"],
                observed_seq=int(checkpoint["observed_seq"]),
                stable_seq=int(checkpoint["stable_seq"]),
                total_frames=total, state_version=int(checkpoint["state_version"]),
                processed_now=processed, events_total=counts["events_total"],
                events_closed=counts["events_closed"], pending_frames=counts["pending_frames"],
                summary_pending=counts["summary_pending"],
                export_revision=(export or {}).get("export_revision", ""),
                notes=notes, calls=self._call_stats(run["run_id"]),
            )
            if not export_error:
                self.store.resolve_failures(run["run_id"])
            if export_error:
                raise ExportPending(f"业务已提交，但导出失败：{export_error}",
                                    result=outcome.as_dict())
            return outcome
        finally:
            lease.stop()

    # ------------------------------------------------------------------ 前缀复用
    def _copy_prefix(self, run: Any, lease: Lease) -> None:
        checkpoint = self.store.checkpoint(run["run_id"])
        if int(checkpoint["observed_seq"]) != 0:
            return
        parent_id = run["parent_run_id"]
        recovery = int(run["recovery_start_seq"])
        if not parent_id or recovery <= 1:
            return
        parent_cp = self.store.query_one(
            "SELECT * FROM checkpoints WHERE run_id = ?", (parent_id,)
        )
        if parent_cp is None or int(parent_cp["stable_seq"]) < recovery - 1:
            self._fallback_recovery(run, "父版本稳定前缀不足以复用")
            return
        parent_events = list(self.store.query(
            "SELECT * FROM events WHERE run_id = ? AND end_seq < ? ORDER BY start_seq",
            (parent_id, recovery),
        ))
        if not parent_events:
            self._fallback_recovery(run, "父版本没有可复用的事件前缀")
            return
        prefix_confirmed = self.store.query_one(
            "SELECT COUNT(*) AS n FROM frame_assignments a JOIN run_frames rf"
            " ON rf.run_id = a.run_id AND rf.frame_id = a.frame_id"
            " WHERE a.run_id = ? AND a.status = 'confirmed' AND rf.seq < ?",
            (parent_id, recovery),
        )["n"]
        if int(prefix_confirmed) != recovery - 1:
            self._fallback_recovery(run, "父版本确认前缀不完整")
            return
        # 每个待复用事件必须有完整连续确认成员。
        for event in parent_events:
            count = self.store.query_one(
                "SELECT COUNT(*) AS n FROM frame_assignments WHERE run_id = ? AND event_id = ?"
                " AND status = 'confirmed'",
                (parent_id, event["event_id"]),
            )["n"]
            if int(count) != int(event["end_seq"]) - int(event["start_seq"]) + 1:
                self._fallback_recovery(run, f"父事件 {event['event_id']} 成员不连续")
                return
        if not parent_events:
            return
        with self.store.transaction() as conn:
            check = conn.execute(
                "SELECT * FROM checkpoints WHERE run_id = ?", (run["run_id"],)
            ).fetchone()
            if int(check["observed_seq"]) != 0:
                return
            self.store.verify_lease(conn, run["run_id"], lease.owner, lease.epoch)
            event_map: dict[str, str] = {}
            for index, event in enumerate(parent_events, 1):
                new_event_id = f"e{index:06d}"
                event_map[event["event_id"]] = new_event_id
                conn.execute(
                    "INSERT INTO events(run_id, event_id, status, start_frame_id, end_frame_id,"
                    " start_seq, end_seq, first_seen, last_seen, subject_json, summary,"
                    " summary_state, summary_revision, continues_from)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                    (run["run_id"], new_event_id, event["status"], event["start_frame_id"],
                     event["end_frame_id"], event["start_seq"], event["end_seq"],
                     event["first_seen"], event["last_seen"], event["subject_json"],
                     event["summary"], event["summary_state"], event["summary_revision"]),
                )
            for event in parent_events:
                target = event_map[event["event_id"]]
                if event["continues_from"]:
                    conn.execute(
                        "UPDATE events SET continues_from = ? WHERE run_id = ? AND event_id = ?",
                        (event_map.get(event["continues_from"]), run["run_id"], target),
                    )
                for assignment in conn.execute(
                    "SELECT * FROM frame_assignments WHERE run_id = ? AND event_id = ?"
                    " AND status = 'confirmed'",
                    (parent_id, event["event_id"]),
                ):
                    conn.execute(
                        "INSERT INTO frame_assignments(run_id, frame_id, status, event_id,"
                        " tentative_event_id) VALUES (?, ?, 'confirmed', ?, NULL)",
                        (run["run_id"], assignment["frame_id"], target),
                    )
            # 复制事实，映射主键和纠错关系。
            fact_map: dict[str, str] = {}
            for event in parent_events:
                target_event = event_map[event["event_id"]]
                facts = list(conn.execute(
                    "SELECT * FROM facts WHERE run_id = ? AND event_id = ? ORDER BY created_at, fact_id",
                    (parent_id, event["event_id"]),
                ))
                for index, fact in enumerate(facts, 1):
                    # 事实 ID 必须跟目标事件 ID 对齐，不能用父版本 start_seq，
                    # 否则复用前缀时可能与新事件的事实 ID 撞号。
                    new_fact_id = f"f{target_event[-6:]}-{index:04d}"
                    fact_map[fact["fact_id"]] = new_fact_id
                    conn.execute(
                        "INSERT INTO facts(run_id, fact_id, event_id, status, fact_json,"
                        " observed_frame_id, supersedes_fact_id, created_at)"
                        " VALUES (?, ?, ?, ?, ?, ?, NULL, ?)",
                        (run["run_id"], new_fact_id, target_event, fact["status"],
                         fact["fact_json"], fact["observed_frame_id"], fact["created_at"]),
                    )
                    for evidence in conn.execute(
                        "SELECT frame_id FROM fact_evidence WHERE run_id = ? AND fact_id = ?",
                        (parent_id, fact["fact_id"]),
                    ):
                        conn.execute(
                            "INSERT INTO fact_evidence(run_id, fact_id, frame_id) VALUES (?, ?, ?)",
                            (run["run_id"], new_fact_id, evidence["frame_id"]),
                        )
                for index, fact in enumerate(facts, 1):
                    if fact["supersedes_fact_id"]:
                        new_fact_id = fact_map[fact["fact_id"]]
                        conn.execute(
                            "UPDATE facts SET supersedes_fact_id = ? WHERE run_id = ? AND fact_id = ?",
                            (fact_map.get(fact["supersedes_fact_id"]), run["run_id"], new_fact_id),
                        )
            conn.execute(
                "UPDATE checkpoints SET state_version = 0, observed_seq = ?, stable_seq = ?,"
                " current_event_id = NULL WHERE run_id = ?",
                (recovery - 1, recovery - 1, run["run_id"]),
            )
        self._hook("prefix_copied", run=run, events=len(parent_events), recovery=recovery)

    def _fallback_recovery(self, run: Any, reason: str) -> None:
        with self.store.transaction() as conn:
            conn.execute(
                "UPDATE runs SET recovery_start_seq = 1,"
                " rebuild_reason = rebuild_reason || ? WHERE run_id = ?",
                (f"；{reason}，回退到流首", run["run_id"]),
            )

    # ------------------------------------------------------------------ 消费一帧
    def _consume_one(self, run: Any, lease: Lease, seq: int) -> dict[str, Any]:
        checkpoint = self.store.checkpoint(run["run_id"])
        expected_version = int(checkpoint["state_version"])
        total = int(self.store.query_one(
            "SELECT COUNT(*) AS n FROM run_frames WHERE run_id = ?", (run["run_id"],)
        )["n"])
        if seq > total:
            return {"seq": seq, "paused": False}
        current = self._frame(run["run_id"], seq)
        previous = self._frame(run["run_id"], seq - 1) if seq > 1 else None
        current_event = self._current_event(run, checkpoint)
        pending = self._pending(run["run_id"])
        if seq == 1 or current_event is None:
            return self._init_event(run, lease, current, checkpoint)
        if previous is not None and not pending and previous["sha256"] == current["sha256"]:
            return self._commit_auto_same(run, lease, previous, current, checkpoint, current_event)
        return self._decide_pair(run, lease, previous, current, checkpoint, current_event, pending)

    def _init_event(self, run: Any, lease: Lease, current: Any,
                    checkpoint: Any) -> dict[str, Any]:
        expected = int(checkpoint["state_version"])
        seq = int(current["seq"])
        context = build_init_context(
            run=run, frame=current, allowed_evidence=[current], settings=self.settings
        )
        allowed_ids = {current["frame_id"]}
        stage = "init"

        def verify(answer: dict[str, Any]) -> None:
            if len(answer["basis"].strip()) < 4:
                raise ValueError("basis 必须说明具体可见证据")
            if not answer["current_page"]:
                raise ValueError("current_page 不能为空")
            if not answer.get("fact_changes"):
                answer["fact_changes"] = [self._synthetic_fact(answer, current, "current")]
            self._validate_changes(
                answer["fact_changes"], action="init", allowed_evidence=allowed_ids,
                evidence_event_map={current["frame_id"]: "current"},
                start_seq=1, current_event=None, new_event=None,
                active_facts={}, require_scope=None,
            )

        try:
            result = self.judge.initialize(
                self.store, run_id=run["run_id"], logical_step_key=f"init:{seq:06d}",
                expected_state_version=expected, images=[self._image_ref(current)],
                context=context, verify=verify,
            )
        except (ModelCallError, ModelResponseError) as exc:
            return self._pause_for_model(run, lease, seq, stage, exc)
        answer = result["answer"]
        self._hook("after_model", run=run, seq=seq, stage=stage, result=result)
        self._hook("before_commit", run=run, seq=seq, stage=stage, result=result)
        observation = self._observation(answer)
        event_id = f"e{self._next_event_number(run['run_id']):06d}"
        subject = self._subject(answer)
        try:
            with self.store.transaction() as conn:
                self.store.verify_lease(conn, run["run_id"], lease.owner, lease.epoch)
                conn.execute(
                    "INSERT INTO events(run_id, event_id, status, start_frame_id, end_frame_id,"
                    " start_seq, end_seq, first_seen, last_seen, subject_json, summary,"
                    " summary_state, summary_revision, continues_from)"
                    " VALUES (?, ?, 'open', ?, NULL, ?, NULL, ?, ?, ?, '', 'pending', 0, NULL)",
                    (run["run_id"], event_id, current["frame_id"], seq, original_time(current),
                     original_time(current), canonical_json(subject)),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO frame_assignments(run_id, frame_id, status, event_id,"
                    " tentative_event_id) VALUES (?, ?, 'confirmed', ?, NULL)",
                    (run["run_id"], current["frame_id"], event_id),
                )
                decision = {
                    "action": "init", "observation": observation,
                    "fact_changes": answer["fact_changes"], "basis": answer["basis"],
                }
                self._insert_decision(
                    conn, run=run, kind="init", cursor_seq=1,
                    input_hash=current["input_hash"], expected_version=expected,
                    action="init", basis=answer["basis"], normalized=decision,
                    call_ids=result["call_ids"],
                )
                self._commit_changes(
                    conn, run_id=run["run_id"], event_id=event_id,
                    changes=answer["fact_changes"], allowed_evidence=allowed_ids,
                    observed_frame_id=current["frame_id"],
                    existing_fact_targets={},
                )
                self.store.update_checkpoint(
                    conn, run["run_id"], expected_version=expected,
                    state_version=expected + 1, observed_seq=seq, stable_seq=seq,
                    current_event_id=event_id, lease_owner=lease.owner,
                    lease_epoch=lease.epoch,
                )
        except StaleState as exc:
            self.store.mark_calls_stale(result["call_ids"])
            raise ConflictError(str(exc)) from exc
        self._hook("after_commit", run=run, seq=seq, stage=stage, event_id=event_id)
        self._ensure_summary(run["run_id"], event_id, lease)
        return {"seq": seq, "paused": False, "action": "init", "event_id": event_id}

    def _commit_auto_same(self, run: Any, lease: Lease, previous: Any, current: Any,
                          checkpoint: Any, current_event: Any) -> dict[str, Any]:
        expected = int(checkpoint["state_version"])
        event = current_event
        decision = {
            "action": "same",
            "auto": True,
            "basis": "相邻图像 SHA-256 完全一致，没有待定区间。",
            "fact_changes": [],
        }
        self._hook("before_commit", run=run, seq=current["seq"], stage="auto_same",
                   result=decision)
        with self.store.transaction() as conn:
            self.store.verify_lease(conn, run["run_id"], lease.owner, lease.epoch)
            self.store.update_checkpoint(
                conn, run["run_id"], expected_version=expected,
                state_version=expected + 1, observed_seq=int(current["seq"]),
                stable_seq=int(current["seq"]), current_event_id=event["event_id"],
                lease_owner=lease.owner, lease_epoch=lease.epoch,
            )
            conn.execute(
                "INSERT OR REPLACE INTO frame_assignments(run_id, frame_id, status, event_id,"
                " tentative_event_id) VALUES (?, ?, 'confirmed', ?, NULL)",
                (run["run_id"], current["frame_id"], event["event_id"]),
            )
            conn.execute(
                "UPDATE events SET last_seen = ? WHERE run_id = ? AND event_id = ?",
                (original_time(current), run["run_id"], event["event_id"]),
            )
            self._insert_decision(
                conn, run=run, kind="pair", cursor_seq=int(current["seq"]),
                input_hash=current["input_hash"], expected_version=expected,
                action="same", basis=decision["basis"], normalized=decision, call_ids=[],
            )
        return {"seq": int(current["seq"]), "paused": False, "action": "same",
                "event_id": event["event_id"], "auto": True}

    def _decide_pair(self, run: Any, lease: Lease, previous: Any, current: Any,
                     checkpoint: Any, current_event: Any, pending: dict[str, Any] | None) -> dict[str, Any]:
        expected = int(checkpoint["state_version"])
        pending_frames = []
        if pending:
            pending_frames = self._frames_between(
                run["run_id"], pending["start_seq"], pending["end_seq"]
            )
        allowed_starts = list(pending_frames) + [current] if pending else [current]
        allowed_evidence_rows: list[Any] = []
        seen_ids: set[str] = set()
        for row in ([previous] if previous is not None else []) + pending_frames + [current]:
            if row["frame_id"] not in seen_ids:
                seen_ids.add(row["frame_id"])
                allowed_evidence_rows.append(row)
        allowed_start_ids = {row["frame_id"] for row in allowed_starts}
        allowed_evidence_ids = {row["frame_id"] for row in allowed_evidence_rows}
        try:
            context, trim = build_pair_context(
                self.store, run_id=run["run_id"], run=run, checkpoint=checkpoint,
                previous=previous, current=current, current_event=current_event,
                pending=pending, allowed_starts=allowed_starts,
                allowed_evidence=allowed_evidence_rows, settings=self.settings,
            )
        except ContextLimit as exc:
            return self._pause_for_model(
                run, lease, int(current["seq"]), "pair",
                ModelResponseError(str(exc), stage="pair"),
            )
        context["context_trim"] = trim
        history_ids = {item["event_id"] for item in context["history_candidates"]}
        stage = "pair"

        def verify(answer: dict[str, Any]) -> None:
            self._validate_answer(
                run_id=run["run_id"], answer=answer, action_required=True,
                allowed_starts=allowed_start_ids,
                allowed_evidence=allowed_evidence_ids, current_event=current_event,
                pending=pending, current=current, history_ids=history_ids,
                history=context["history_candidates"],
                entry_hint=context.get("entry_correspondence"),
                outgoing_hint=context.get("outgoing_message_evidence"),
            )

        try:
            result = self.judge.decide(
                self.store, run_id=run["run_id"], logical_step_key=f"pair:{int(current['seq']):06d}",
                expected_state_version=expected,
                images=[self._image_ref(previous), self._image_ref(current)],
                context=context, verify=verify,
            )
        except (ModelCallError, ModelResponseError) as exc:
            if (isinstance(exc, ModelResponseError)
                    and exc.validation_code == EntryContinuityConflict.code
                    and context.get("entry_correspondence")):
                # 不采纳未通过校验的模型事实；保存图片与调用审计，交后续帧回填。
                reason = f"入口连续性冲突，模型修复耗尽，自动待定：{exc}"
                answer = {
                    "action": "defer", "basis": "入口匹配提示与新事件判断冲突，保留证据待后续帧确认",
                    "uncertainty_reason": reason, "fact_changes": [],
                    "previous_app": "", "previous_page": "unknown", "previous_object": "",
                    "current_app": "", "current_page": "unknown", "current_object": "",
                    "content_subject": "", "owner_action": "",
                    "new_event_start_frame_id": "", "continues_from": "", "ocr_query": "",
                }
                result = {"answer": answer, "call_ids": exc.call_ids,
                          "raw_responses": exc.raw_responses, "automatic_defer": True}
            else:
                return self._pause_for_model(run, lease, int(current["seq"]), stage, exc)
        answer = result["answer"]
        self._hook("after_model", run=run, seq=int(current["seq"]), stage=stage, result=result)
        return self._commit_answer(
            run, lease, previous, current, checkpoint, current_event, pending,
            answer, result, kind="pair", start_ids=allowed_start_ids,
            evidence_ids=allowed_evidence_ids, history=context["history_candidates"],
            stage=stage,
        )

    # ------------------------------------------------------------------ 提交动作
    def _commit_answer(self, run: Any, lease: Lease, previous: Any, current: Any,
                       checkpoint: Any, current_event: Any, pending: dict[str, Any] | None,
                       answer: dict[str, Any], result: dict[str, Any], *, kind: str,
                       start_ids: set[str], evidence_ids: set[str],
                       history: list[dict[str, Any]], stage: str) -> dict[str, Any]:
        expected = int(checkpoint["state_version"])
        action = answer["action"]
        observation = self._observation(answer)
        self._hook("before_commit", run=run, seq=int(current["seq"]), stage=stage,
                   result=result)
        if action == "defer":
            return self._commit_defer(
                run, lease, current, checkpoint, current_event, pending, answer,
                result, kind=kind, stage=stage,
            )
        pending_frames = self._frames_between(
            run["run_id"], pending["start_seq"], pending["end_seq"]
        ) if pending else []
        try:
            start_seq = self._prepare_answer(
                run_id=run["run_id"], answer=answer, current=current,
                current_event=current_event, pending=pending,
                allowed_evidence=evidence_ids, history=history,
            )
        except ValueError as exc:
            return self._pause_for_model(
                run, lease, int(current["seq"]), stage,
                ModelResponseError(str(exc), stage=stage, call_ids=result.get("call_ids", [])),
            )
        continues_from = str(answer.get("continues_from") or "") if action == "new" else ""
        new_event_id = ""
        subject = self._subject(answer)
        try:
            with self.store.transaction() as conn:
                self.store.verify_lease(conn, run["run_id"], lease.owner, lease.epoch)
                if action == "new":
                    old_end = start_seq - 1
                    if old_end < int(current_event["start_seq"]):
                        raise ValueError("新事件起点不能早于当前事件起点")
                    old_end_row = self._frame(run["run_id"], old_end)
                    new_event_id = f"e{self._next_event_number(run['run_id']):06d}"
                    conn.execute(
                        "UPDATE events SET status = 'closed', end_frame_id = ?, end_seq = ?,"
                        " last_seen = ? WHERE run_id = ? AND event_id = ?",
                        (old_end_row["frame_id"], old_end, original_time(old_end_row),
                         run["run_id"], current_event["event_id"]),
                    )
                    conn.execute(
                        "INSERT INTO events(run_id, event_id, status, start_frame_id, end_frame_id,"
                        " start_seq, end_seq, first_seen, last_seen, subject_json, summary,"
                        " summary_state, summary_revision, continues_from)"
                        " VALUES (?, ?, 'open', ?, NULL, ?, NULL, ?, ?, ?, '', 'pending', 0, ?)",
                        (run["run_id"], new_event_id,
                         self._frame(run["run_id"], start_seq)["frame_id"], start_seq,
                         original_time(self._frame(run["run_id"], start_seq)),
                         original_time(current), canonical_json(subject),
                         continues_from or None),
                    )
                    for row in pending_frames:
                        event_id = (
                            current_event["event_id"] if int(row["seq"]) < start_seq
                            else new_event_id
                        )
                        conn.execute(
                            "INSERT OR REPLACE INTO frame_assignments(run_id, frame_id, status,"
                            " event_id, tentative_event_id) VALUES (?, ?, 'confirmed', ?, NULL)",
                            (run["run_id"], row["frame_id"], event_id),
                        )
                    conn.execute(
                        "INSERT OR REPLACE INTO frame_assignments(run_id, frame_id, status,"
                        " event_id, tentative_event_id) VALUES (?, ?, 'confirmed', ?, NULL)",
                        (run["run_id"], current["frame_id"], new_event_id),
                    )
                    current_event_id = new_event_id
                    # 旧事件若获得补充事实，需要重新生成摘要。
                    old_changes = [c for c in answer["fact_changes"] if c["scope"] == "current"]
                    if old_changes:
                        conn.execute(
                            "UPDATE events SET summary_state = 'pending', summary = summary"
                            " WHERE run_id = ? AND event_id = ?",
                            (run["run_id"], current_event["event_id"]),
                        )
                else:
                    for row in pending_frames:
                        conn.execute(
                            "INSERT OR REPLACE INTO frame_assignments(run_id, frame_id, status,"
                            " event_id, tentative_event_id) VALUES (?, ?, 'confirmed', ?, NULL)",
                            (run["run_id"], row["frame_id"], current_event["event_id"]),
                        )
                    conn.execute(
                        "INSERT OR REPLACE INTO frame_assignments(run_id, frame_id, status,"
                        " event_id, tentative_event_id) VALUES (?, ?, 'confirmed', ?, NULL)",
                        (run["run_id"], current["frame_id"], current_event["event_id"]),
                    )
                    conn.execute(
                        "UPDATE events SET last_seen = ?,"
                        " summary_state = CASE WHEN ? THEN 'pending' ELSE summary_state END"
                        " WHERE run_id = ? AND event_id = ?",
                        (original_time(current), 1 if answer["fact_changes"] else 0,
                         run["run_id"], current_event["event_id"]),
                    )
                    current_event_id = current_event["event_id"]
                # 先写判定，再写事实，均在同一事务。
                decision = {
                    "action": action, "observation": observation,
                    "fact_changes": answer["fact_changes"], "basis": answer["basis"],
                    "new_event_start_frame_id": answer.get("new_event_start_frame_id", ""),
                    "continues_from": continues_from,
                    "uncertainty_reason": answer.get("uncertainty_reason", ""),
                }
                self._insert_decision(
                    conn, run=run, kind=kind, cursor_seq=int(current["seq"]),
                    input_hash=current["input_hash"], expected_version=expected,
                    action=action, basis=answer["basis"], normalized=decision,
                    call_ids=result["call_ids"],
                )
                self._commit_changes_split(
                    conn, run_id=run["run_id"], old_event_id=current_event["event_id"],
                    new_event_id=new_event_id if action == "new" else None,
                    changes=answer["fact_changes"], allowed_evidence=evidence_ids,
                    observed_frame_id=current["frame_id"], start_seq=start_seq,
                )
                if pending:
                    conn.execute(
                        "UPDATE pending_intervals SET status = 'resolved', resolution_json = ?,"
                        " updated_at = ? WHERE run_id = ? AND pending_id = ?",
                        (canonical_json({"action": action, "start_seq": start_seq,
                                         "basis": answer["basis"], "kind": kind}),
                         utc_now(), run["run_id"], pending["pending_id"]),
                    )
                self.store.update_checkpoint(
                    conn, run["run_id"], expected_version=expected,
                    state_version=expected + 1, observed_seq=int(current["seq"]),
                    stable_seq=int(current["seq"]), current_event_id=current_event_id,
                    lease_owner=lease.owner, lease_epoch=lease.epoch,
                )
        except StaleState as exc:
            self.store.mark_calls_stale(result["call_ids"])
            raise ConflictError(str(exc)) from exc
        self._hook("after_commit", run=run, seq=int(current["seq"]), stage=stage,
                   event_id=current_event_id)
        if action == "new":
            self._ensure_summary(run["run_id"], current_event["event_id"], lease)
        self._ensure_summary(run["run_id"], current_event_id, lease)
        return {"seq": int(current["seq"]), "paused": False, "action": action,
                "event_id": current_event_id, "start_seq": start_seq,
                "continues_from": continues_from}

    def _commit_defer(self, run: Any, lease: Lease, current: Any, checkpoint: Any,
                      current_event: Any, pending: dict[str, Any] | None,
                      answer: dict[str, Any], result: dict[str, Any], *,
                      kind: str, stage: str) -> dict[str, Any]:
        expected = int(checkpoint["state_version"])
        seq = int(current["seq"])
        duplicate = False
        if pending and pending["observations"]:
            last = pending["observations"][-1]
            duplicate = bool(last.get("sha256") == current["sha256"])
        observation = self._observation(answer)
        observation.update({
            "seq": seq,
            "frame_id": current["frame_id"],
            "capture_time": original_time(current),
            "gap_seconds": self._gap(run["run_id"], seq),
            "duplicate": duplicate,
            "sha256": current["sha256"],
            "basis": answer["basis"],
            "uncertainty_reason": answer.get("uncertainty_reason", ""),
            "fact_changes": answer["fact_changes"],
        })
        observations = list(pending["observations"]) if pending else []
        observations.append(observation)
        changed_count = (pending["changed_count"] if pending else 0) + (0 if duplicate else 1)
        try:
            with self.store.transaction() as conn:
                self.store.verify_lease(conn, run["run_id"], lease.owner, lease.epoch)
                if pending is None:
                    pending_id = new_id("pending")
                    conn.execute(
                        "INSERT INTO pending_intervals(run_id, pending_id, start_seq, end_seq,"
                        " changed_count, observations_json, status, lookback_count, lookback_at,"
                        " resolution_json, updated_at)"
                        " VALUES (?, ?, ?, ?, ?, ?, 'open', 0, NULL, NULL, ?)",
                        (run["run_id"], pending_id, seq, seq, changed_count,
                         canonical_json(observations), utc_now()),
                    )
                else:
                    pending_id = pending["pending_id"]
                    conn.execute(
                        "UPDATE pending_intervals SET end_seq = ?, changed_count = ?,"
                        " observations_json = ?, updated_at = ? WHERE run_id = ? AND pending_id = ?",
                        (seq, changed_count, canonical_json(observations), utc_now(),
                         run["run_id"], pending_id),
                    )
                conn.execute(
                    "INSERT OR REPLACE INTO frame_assignments(run_id, frame_id, status, event_id,"
                    " tentative_event_id) VALUES (?, ?, 'pending', NULL, ?)",
                    (run["run_id"], current["frame_id"], current_event["event_id"]),
                )
                decision = {
                    "action": "defer", "observation": observation,
                    "uncertainty_reason": answer.get("uncertainty_reason", ""),
                    "fact_changes": answer["fact_changes"], "basis": answer["basis"],
                }
                self._insert_decision(
                    conn, run=run, kind=kind, cursor_seq=seq,
                    input_hash=current["input_hash"], expected_version=expected,
                    action="defer", basis=answer["basis"], normalized=decision,
                    call_ids=result["call_ids"],
                )
                self.store.update_checkpoint(
                    conn, run["run_id"], expected_version=expected,
                    state_version=expected + 1, observed_seq=seq,
                    stable_seq=int(checkpoint["stable_seq"]),
                    current_event_id=current_event["event_id"],
                    lease_owner=lease.owner, lease_epoch=lease.epoch,
                )
        except StaleState as exc:
            self.store.mark_calls_stale(result["call_ids"])
            raise ConflictError(str(exc)) from exc
        self._hook("after_commit", run=run, seq=seq, stage=stage, event_id=current_event["event_id"])
        threshold = int(self.settings.get("events.pending_changed_threshold", 10))
        if changed_count >= threshold and (pending is None or pending["lookback_count"] == 0):
            return self._lookback(run, lease, pending_id, threshold)
        return {"seq": seq, "paused": False, "action": "defer",
                "event_id": current_event["event_id"], "changed_count": changed_count}

    # ------------------------------------------------------------------ 回看
    def _lookback(self, run: Any, lease: Lease, pending_id: str, threshold: int) -> dict[str, Any]:
        raw = self.store.query_one(
            "SELECT * FROM pending_intervals WHERE run_id = ? AND pending_id = ?",
            (run["run_id"], pending_id),
        )
        if raw is None:
            return {"seq": 0, "paused": False}
        checkpoint = self.store.checkpoint(run["run_id"])
        expected = int(checkpoint["state_version"])
        current_event = self._current_event(run, checkpoint)
        pending = self._pending(run["run_id"])
        if pending is None or current_event is None:
            return {"seq": int(checkpoint["observed_seq"]), "paused": False}
        frames = self._frames_between(run["run_id"], pending["start_seq"], pending["end_seq"])
        if not frames:
            return {"seq": int(checkpoint["observed_seq"]), "paused": False}
        first = frames[0]
        last = frames[-1]
        for candidate in reversed(frames):
            if candidate["sha256"] != first["sha256"]:
                last = candidate
                break
        selection_reason = "待定起点与最新目标；若最新帧与起点内容相同则取最近的相异帧"
        allowed_starts = frames
        allowed_evidence = frames
        try:
            context = build_lookback_context(
                self.store, run_id=run["run_id"], run=run, first=first, last=last,
                current_event=current_event, pending=pending,
                allowed_starts=allowed_starts, allowed_evidence=allowed_evidence,
                settings=self.settings, selection_reason=selection_reason,
            )
        except ContextLimit as exc:
            return self._pause_for_model(
                run, lease, int(last["seq"]), "lookback",
                ModelResponseError(str(exc), stage="lookback"),
            )
        history_ids = {item["event_id"] for item in context["history_candidates"]}
        stage = "lookback"

        def verify(answer: dict[str, Any]) -> None:
            self._validate_answer(
                run_id=run["run_id"], answer=answer, action_required=True,
                allowed_starts={row["frame_id"] for row in allowed_starts},
                allowed_evidence={row["frame_id"] for row in allowed_evidence},
                current_event=current_event, pending=pending, current=last,
                history_ids=history_ids, history=context["history_candidates"],
            )
        try:
            result = self.judge.lookback(
                self.store, run_id=run["run_id"],
                logical_step_key=f"lookback:{pending_id}:{int(last['seq']):06d}",
                expected_state_version=expected,
                images=[self._image_ref(first), self._image_ref(last)],
                context=context, verify=verify,
            )
        except (ModelCallError, ModelResponseError) as exc:
            return self._pause_for_model(run, lease, int(last["seq"]), stage, exc)
        answer = result["answer"]
        self._hook("after_model", run=run, seq=int(last["seq"]), stage=stage, result=result)
        if answer["action"] == "defer":
            return self._commit_lookback_defer(
                run, lease, pending, current_event, last, answer, result
            )
        return self._commit_answer(
            run, lease, first, last, checkpoint, current_event, pending, answer, result,
            kind="lookback", start_ids={row["frame_id"] for row in allowed_starts},
            evidence_ids={row["frame_id"] for row in allowed_evidence},
            history=context["history_candidates"], stage=stage,
        )

    def _commit_lookback_defer(self, run: Any, lease: Lease, pending: dict[str, Any],
                               current_event: Any, last: Any, answer: dict[str, Any],
                               result: dict[str, Any]) -> dict[str, Any]:
        checkpoint = self.store.checkpoint(run["run_id"])
        expected = int(checkpoint["state_version"])
        review_id = new_id("review")
        reason = answer.get("uncertainty_reason") or answer.get("basis") or "回看仍无法确定归属"
        candidates = [
            {"seq": item.get("seq"), "page": item.get("current_page"),
             "object": item.get("current_object"), "basis": item.get("basis")}
            for item in pending["observations"][-12:]
        ]
        try:
            with self.store.transaction() as conn:
                self.store.verify_lease(conn, run["run_id"], lease.owner, lease.epoch)
                conn.execute(
                    "UPDATE pending_intervals SET status = 'review', lookback_count ="
                    " lookback_count + 1, lookback_at = ?, updated_at = ?"
                    " WHERE run_id = ? AND pending_id = ?",
                    (utc_now(), utc_now(), run["run_id"], pending["pending_id"]),
                )
                conn.execute(
                    "INSERT INTO review_items(run_id, review_id, pending_id, kind, reason,"
                    " candidate_json, state_version, status, resolution_json, operator,"
                    " created_at, resolved_at) VALUES (?, ?, ?, 'pending', ?, ?, ?, 'open',"
                    " NULL, NULL, ?, NULL)",
                    (run["run_id"], review_id, pending["pending_id"], reason,
                     canonical_json(candidates), expected + 1, utc_now()),
                )
                decision = {"action": "defer", "basis": answer["basis"],
                            "uncertainty_reason": reason, "review_id": review_id}
                self._insert_decision(
                    conn, run=run, kind="lookback", cursor_seq=int(last["seq"]),
                    input_hash=last["input_hash"], expected_version=expected,
                    action="defer", basis=answer["basis"], normalized=decision,
                    call_ids=result["call_ids"],
                )
                self.store.update_checkpoint(
                    conn, run["run_id"], expected_version=expected,
                    state_version=expected + 1,
                    observed_seq=int(checkpoint["observed_seq"]),
                    stable_seq=int(checkpoint["stable_seq"]),
                    current_event_id=current_event["event_id"],
                    lease_owner=lease.owner, lease_epoch=lease.epoch,
                )
                conn.execute(
                    "UPDATE runs SET status = 'paused' WHERE run_id = ?", (run["run_id"],)
                )
                conn.execute(
                    "UPDATE streams SET status = 'paused', pause_reason = 'review'"
                    " WHERE stream_id = ?", (run["stream_id"],),
                )
        except StaleState as exc:
            self.store.mark_calls_stale(result["call_ids"])
            raise ConflictError(str(exc)) from exc
        raise ReviewRequired(
            f"回看仍无法确定，时间流已暂停；复核项 {review_id}", review_id=review_id,
            pending_id=pending["pending_id"],
        )

    # ------------------------------------------------------------------ 校验
    def _validate_answer(self, *, run_id: str, answer: dict[str, Any], action_required: bool,
                         allowed_starts: set[str], allowed_evidence: set[str],
                         current_event: Any, pending: dict[str, Any] | None,
                         current: Any, history_ids: set[str],
                         history: list[dict[str, Any]],
                         entry_hint: dict[str, Any] | None = None,
                         outgoing_hint: dict[str, Any] | None = None) -> None:
        action = answer.get("action") or ("init" if not action_required else "")
        if action_required and action not in ("same", "new", "defer"):
            raise ValueError("action 必须是 same/new/defer")
        if entry_hint and action == "new":
            basis = str(answer.get("basis") or "")
            semantic_change = re.search(
                r"内容主体(改变|不同)|联系人(改变|不同)|作品(改变|不同)|事项(改变|不同)|"
                r"无关任务|不同任务|不是同一(内容|对象|任务)|对象(改变|不同)",
                basis,
            )
            if not semantic_change:
                raise EntryContinuityConflict(
                    "entry_correspondence 显示当前作者/标题可在上一帧列表中找到对应；"
                    "点击进入或页面变成详情不是新事件证据。请判 same；若仍需确认请用 defer，"
                    "只有内容主体或事项确实改变才用 new 并在 basis 说明。"
                )
        if outgoing_hint and action in ("same", "new"):
            phrase = str(outgoing_hint.get("new_outgoing_phrase") or "")
            fact_text = " ".join(
                f"{change.get('fact', {}).get('subject','')} "
                f"{change.get('fact', {}).get('action','')} "
                f"{change.get('fact', {}).get('object','')} "
                f"{change.get('fact', {}).get('result','')}"
                for change in (answer.get("fact_changes") or [])
            )
            if not re.search(r"发送|发出|气泡", fact_text) or (phrase and phrase not in fact_text):
                raise ValueError(
                    f"outgoing_message_evidence 核对到新的已发气泡“{phrase}”；"
                    "必须新增机主发送事实并在 result 中写明实际文字，摘要写已发送。"
                )
        if len(answer.get("basis", "").strip()) < 4:
            raise ValueError("basis 必须说明具体可见证据")
        if answer.get("current_page") not in (None, "") and not isinstance(answer["current_page"], str):
            raise ValueError("页面类型不合法")
        changes = answer.get("fact_changes")
        if not isinstance(changes, list):
            raise ValueError("fact_changes 必须是数组")
        if action == "defer":
            if not str(answer.get("uncertainty_reason") or "").strip():
                raise ValueError("defer 必须说明 uncertainty_reason")
        if action == "new":
            start_id = str(answer.get("new_event_start_frame_id") or "")
            if start_id not in allowed_starts:
                raise ValueError("new 的起点必须是当前帧或待定区间内允许的帧")
        if action != "new" and str(answer.get("continues_from") or ""):
            answer["continues_from"] = ""
        target_history = str(answer.get("continues_from") or "")
        if action == "new" and target_history:
            if target_history not in history_ids:
                raise ValueError("continues_from 引用了未知或非候选历史事件")
            if current_event is not None and target_history == current_event["event_id"]:
                answer["continues_from"] = ""
                target_history = ""
        for change in changes:
            if change.get("op") not in ("add", "correct"):
                raise ValueError("fact_changes.op 必须是 add/correct")
            if change.get("scope") not in ("current", "new"):
                raise ValueError("fact_changes.scope 必须是 current/new")
            evidence = change.get("evidence_frame_ids") or []
            if not isinstance(evidence, list) or not evidence:
                raise ValueError("事实必须至少有一个证据帧")
            unknown = [f for f in evidence if f not in allowed_evidence]
            if unknown:
                raise ValueError(f"事实证据帧不在允许集合中：{','.join(unknown)}")
            fact = change.get("fact") or {}
            for field in ("subject", "action", "object"):
                if not str(fact.get(field) or "").strip():
                    raise ValueError(f"事实字段 {field} 不能为空")
            if change["op"] == "correct" and not str(change.get("target_fact_id") or ""):
                raise ValueError("correct 必须引用已有 target_fact_id")
            if change["op"] == "add" and str(change.get("target_fact_id") or ""):
                change["target_fact_id"] = ""
        if action == "defer":
            return
        self._prepare_answer(
            run_id=run_id, answer=answer, current=current, current_event=current_event,
            pending=pending, allowed_evidence=allowed_evidence, history=history,
        )

    def _prepare_answer(self, *, run_id: str, answer: dict[str, Any], current: Any,
                        current_event: Any, pending: dict[str, Any] | None,
                        allowed_evidence: set[str],
                        history: list[dict[str, Any]]) -> int:
        """归并待定观察事实、归一接续、生成证据归属并完成业务校验。"""
        action = answer.get("action")
        start_seq = int(current["seq"])
        if action == "new":
            start_row = self._frame_by_id(run_id, answer["new_event_start_frame_id"])
            start_seq = int(start_row["seq"])
            if start_seq > int(current["seq"]):
                raise ValueError("新事件起点不能晚于当前帧")
            if current_event is not None and start_seq <= int(current_event["start_seq"]):
                raise ValueError("新事件起点必须晚于当前事件起点")
        if action != "new":
            answer["continues_from"] = ""
            continues = ""
        else:
            continues = str(answer.get("continues_from") or "")
            if current_event is not None and continues == current_event["event_id"]:
                continues = ""
                answer["continues_from"] = ""
        self._normalize_change_scopes(run_id, answer, action, start_seq)
        if action == "new" and not answer.get("fact_changes"):
            answer["fact_changes"] = [self._synthetic_fact(answer, current, "new")]
        self._fill_fact_objects(answer, current_event)
        if pending is not None and action in ("same", "new"):
            answer["fact_changes"] = self._merge_pending_changes(
                run_id, answer.get("fact_changes") or [], pending, action, start_seq
            )
        evidence_event_map: dict[str, str] = {}
        for row in self._frames_between(run_id, 1, int(current["seq"])):
            if action == "new":
                evidence_event_map[row["frame_id"]] = (
                    "old" if int(row["seq"]) < start_seq else "new"
                )
            else:
                evidence_event_map[row["frame_id"]] = "current"
        active_facts = {}
        if current_event is not None:
            active_facts = {
                f["fact_id"]: f for f in self._event_facts(run_id, current_event["event_id"])
            }
        self._validate_changes(
            answer["fact_changes"], action=action, allowed_evidence=allowed_evidence,
            evidence_event_map=evidence_event_map, start_seq=start_seq,
            current_event=current_event, new_event=None,
            active_facts=active_facts, require_scope=None,
        )
        if action == "new" and continues:
            self._validate_continuation(
                continues, history, start_seq,
                current_event["event_id"] if current_event is not None else "",
            )
        return start_seq

    _PAGE_LABELS = {
        "conversation_list": "会话列表", "conversation": "会话页面", "content": "内容页面",
        "video": "视频页面", "article": "文章页面", "attachment": "附件页面",
        "section": "栏目页面", "market_entry": "交易入口", "market_view": "行情页面",
        "list_operation": "列表操作", "desktop": "桌面", "loading": "加载页面",
        "system": "系统页面", "other": "页面", "unknown": "页面",
    }

    def _synthetic_fact(self, answer: dict[str, Any], current: Any,
                        scope: str) -> dict[str, Any]:
        object_name = (
            str(answer.get("current_object") or "").strip()
            or str(answer.get("content_subject") or "").strip()
            or self._PAGE_LABELS.get(str(answer.get("current_page") or ""), "当前页面")
        )
        action = str(answer.get("owner_action") or "").strip()
        if not action or action in ("same", "new", "defer"):
            action = "查看"
        return {
            "op": "add", "scope": scope, "target_fact_id": "",
            "fact": {"subject": "机主", "action": action,
                     "object": object_name, "result": ""},
            "evidence_frame_ids": [current["frame_id"]],
            "_synthesized_fact": True,
        }

    def _fill_fact_objects(self, answer: dict[str, Any], current_event: Any) -> None:
        """模型漏写通用浏览对象时，用当前页面/事件对象补一个可核查占位。

        原始响应保留在 call_attempts；判定记录里保留 _filled_object 标记。
        """
        subject = {}
        if current_event is not None:
            try:
                subject = json.loads(current_event["subject_json"] or "{}")
            except json.JSONDecodeError:
                subject = {}
        fallback = (
            str(answer.get("current_object") or "").strip()
            or str(answer.get("content_subject") or "").strip()
            or str(subject.get("object") or "").strip()
            or str(subject.get("content_subject") or "").strip()
            or self._PAGE_LABELS.get(str(answer.get("current_page") or ""), "当前页面")
        )
        for change in answer.get("fact_changes") or []:
            fact = change.get("fact") or {}
            if not str(fact.get("object") or "").strip():
                fact["object"] = fallback
                change["_filled_object"] = True
                change["fact"] = fact

    def _normalize_change_scopes(self, run_id: str, answer: dict[str, Any],
                                 action: str, start_seq: int) -> None:
        """按证据实际归属归一明显矛盾的 scope，并在判定中保留原始字段。

        scope 是结构化字段，不是语义边界；模型把当前帧证据写成 scope=current
        这类矛盾不应导致整步暂停。原始响应仍保存在 call_attempts。
        """
        for change in answer.get("fact_changes") or []:
            if not isinstance(change, dict):
                continue
            original = change.get("scope")
            evidence = change.get("evidence_frame_ids") or []
            sides: set[str] = set()
            for frame_id in evidence:
                row = self.store.query_one(
                    "SELECT seq FROM run_frames WHERE run_id = ? AND frame_id = ?",
                    (run_id, frame_id),
                )
                if row is None:
                    continue
                if action == "new":
                    sides.add("old" if int(row["seq"]) < start_seq else "new")
                else:
                    sides.add("current")
            if action != "new":
                if original == "new":
                    change["scope"] = "current"
                    change["_normalized_scope"] = "new->current"
                continue
            if len(sides) != 1:
                continue
            side = next(iter(sides))
            wanted = "new" if side == "new" else "current"
            if original != wanted:
                change["scope"] = wanted
                change["_normalized_scope"] = f"{original}->{wanted}"

    def _merge_pending_changes(self, run_id: str, changes: list[dict[str, Any]],
                               pending: dict[str, Any], action: str,
                               start_seq: int) -> list[dict[str, Any]]:
        merged = list(changes)
        seen = {
            (
                change.get("op"), change.get("scope"), str(change.get("target_fact_id") or ""),
                canonical_json(change.get("fact") or {}),
                tuple(sorted(change.get("evidence_frame_ids") or [])),
            )
            for change in merged
        }
        for observation in pending.get("observations", []):
            for change in observation.get("fact_changes") or []:
                if not isinstance(change, dict):
                    continue
                evidence = list(change.get("evidence_frame_ids") or [])
                if not evidence:
                    continue
                sides: set[str] = set()
                valid = True
                for frame_id in evidence:
                    row = self.store.query_one(
                        "SELECT seq FROM run_frames WHERE run_id = ? AND frame_id = ?",
                        (run_id, frame_id),
                    )
                    if row is None:
                        valid = False
                        break
                    if action == "new":
                        sides.add("old" if int(row["seq"]) < start_seq else "new")
                    else:
                        sides.add("current")
                if not valid or len(sides) != 1:
                    continue
                side = next(iter(sides))
                scope = "current" if side in ("old", "current") else "new"
                if change.get("op") == "correct" and scope == "new":
                    # 新事件内尚无已有事实可纠正；留给本轮模型响应处理。
                    continue
                candidate = dict(change)
                candidate["scope"] = scope
                key = (
                    candidate.get("op"), scope, str(candidate.get("target_fact_id") or ""),
                    canonical_json(candidate.get("fact") or {}), tuple(sorted(evidence)),
                )
                if key in seen:
                    continue
                seen.add(key)
                merged.append(candidate)
        return merged

    def _validate_changes(self, changes: list[dict[str, Any]], *, action: str,
                          allowed_evidence: set[str],
                          evidence_event_map: dict[str, str], start_seq: int,
                          current_event: Any, new_event: Any,
                          active_facts: dict[str, dict[str, Any]],
                          require_scope: str | None) -> None:
        for change in changes:
            evidence = change.get("evidence_frame_ids") or []
            unknown = [frame for frame in evidence if frame not in allowed_evidence]
            if unknown:
                raise ValueError(f"事实证据帧不在允许集合中：{','.join(unknown)}")
            if not evidence:
                raise ValueError("事实必须至少有一个证据帧")
            scope = change.get("scope")
            if require_scope and scope != require_scope:
                raise ValueError(f"事实 scope 必须为 {require_scope}")
            if action != "new" and scope == "new":
                raise ValueError("只有 new 可以提交 scope=new 的事实")
            expected_side = "new" if scope == "new" else ("old" if action == "new" else "current")
            if action == "new":
                expected_side = "new" if scope == "new" else "old"
            for frame in evidence:
                side = evidence_event_map.get(frame)
                if side is None:
                    raise ValueError(f"证据帧没有归属：{frame}")
                if action == "new" and side != expected_side:
                    raise ValueError("事实证据与新事件起点不一致")
                if action != "new" and side != "current":
                    raise ValueError("事实证据不在当前事件允许范围")
            if change.get("op") == "correct":
                target = str(change.get("target_fact_id") or "")
                if target not in active_facts:
                    raise ValueError("correct 的 target_fact_id 不是该事件的有效事实")
                fact = change.get("fact") or {}
                if not str(fact.get("object") or "").strip():
                    raise ValueError("纠错事实必须有对象")

    def _validate_continuation(self, target_id: str, history: list[dict[str, Any]],
                               start_seq: int, current_event_id: str) -> None:
        target = next((item for item in history if item["event_id"] == target_id), None)
        if target is None:
            raise ValueError("continues_from 不是最近历史候选")
        if target_id == current_event_id:
            raise ValueError("接续不能自引用")
        if int(target["end_seq"]) >= start_seq:
            raise ValueError("接续目标必须早于新事件起点")
        target_object = str((target.get("subject") or {}).get("object") or "")
        if target_object:
            later = [
                item for item in history
                if int(item["start_seq"]) > int(target["start_seq"])
                and str((item.get("subject") or {}).get("object") or "") == target_object
            ]
            if later:
                raise ValueError("continues_from 应指向最近一次对应事件")

    # ------------------------------------------------------------------ 事实
    def _commit_changes(self, conn: sqlite3.Connection, *, run_id: str, event_id: str,
                        changes: list[dict[str, Any]], allowed_evidence: set[str],
                        observed_frame_id: str,
                        existing_fact_targets: dict[str, dict[str, Any]]) -> None:
        for change in changes:
            if change.get("scope") != "current":
                continue
            self._insert_fact_change(
                conn, run_id=run_id, event_id=event_id, change=change,
                observed_frame_id=observed_frame_id,
                active_facts=existing_fact_targets,
            )

    def _commit_changes_split(self, conn: sqlite3.Connection, *, run_id: str,
                              old_event_id: str, new_event_id: str | None,
                              changes: list[dict[str, Any]], allowed_evidence: set[str],
                              observed_frame_id: str, start_seq: int) -> None:
        old_facts = {
            row["fact_id"]: {"fact_id": row["fact_id"], "fact_json": row["fact_json"]}
            for row in conn.execute(
                "SELECT fact_id, fact_json FROM facts WHERE run_id = ? AND event_id = ?"
                " AND status = 'active'",
                (run_id, old_event_id),
            )
        }
        new_facts: dict[str, Any] = {}
        # 先 add，再 correct，支持同一响应内先追加再修正。
        ordered = sorted(changes, key=lambda c: 0 if c.get("op") == "add" else 1)
        for change in ordered:
            scope = change.get("scope")
            target_event = old_event_id if scope == "current" else new_event_id
            if target_event is None:
                raise ValueError("scope=new 缺少新事件")
            active = old_facts if target_event == old_event_id else new_facts
            self._insert_fact_change(
                conn, run_id=run_id, event_id=target_event, change=change,
                observed_frame_id=observed_frame_id, active_facts=active,
            )

    def _insert_fact_change(self, conn: sqlite3.Connection, *, run_id: str, event_id: str,
                            change: dict[str, Any], observed_frame_id: str,
                            active_facts: dict[str, Any]) -> None:
        fact = change.get("fact") or {}
        evidence = list(dict.fromkeys(change.get("evidence_frame_ids") or []))
        if change.get("op") == "correct":
            target = str(change.get("target_fact_id") or "")
            target_row = conn.execute(
                "SELECT * FROM facts WHERE run_id = ? AND fact_id = ?", (run_id, target)
            ).fetchone()
            if target_row is None or target_row["event_id"] != event_id:
                raise ValueError("纠错目标事实不在此事件")
            if target_row["status"] != "active":
                raise ValueError("纠错目标不是有效事实")
            conn.execute(
                "UPDATE facts SET status = 'corrected' WHERE run_id = ? AND fact_id = ?",
                (run_id, target),
            )
            supersedes = target
        else:
            supersedes = None
            # 完全重复的有效事实不重复写入。
            duplicate = None
            for row in conn.execute(
                "SELECT * FROM facts WHERE run_id = ? AND event_id = ? AND status = 'active'",
                (run_id, event_id),
            ):
                prior = _json(row["fact_json"], {})
                same_text = all(str(prior.get(k, "")) == str(fact.get(k, ""))
                                for k in ("subject", "action", "object", "result"))
                if not same_text:
                    continue
                prior_evidence = {
                    item["frame_id"] for item in conn.execute(
                        "SELECT frame_id FROM fact_evidence WHERE run_id = ? AND fact_id = ?",
                        (run_id, row["fact_id"]),
                    )
                }
                if prior_evidence == set(evidence):
                    duplicate = row["fact_id"]
                    break
            if duplicate:
                return
        count = conn.execute(
            "SELECT COUNT(*) AS n FROM facts WHERE run_id = ? AND event_id = ?",
            (run_id, event_id),
        ).fetchone()["n"]
        fact_id = f"f{event_id[-6:]}-{int(count) + 1:04d}"
        fact_json = canonical_json({
            "subject": fact.get("subject", ""),
            "action": fact.get("action", ""),
            "object": fact.get("object", ""),
            "result": fact.get("result", ""),
            "op": change.get("op"),
            "scope": change.get("scope"),
            "evidence_frame_ids": evidence,
        })
        conn.execute(
            "INSERT INTO facts(run_id, fact_id, event_id, status, fact_json, observed_frame_id,"
            " supersedes_fact_id, created_at) VALUES (?, ?, ?, 'active', ?, ?, ?, ?)",
            (run_id, fact_id, event_id, fact_json, observed_frame_id, supersedes, utc_now()),
        )
        for frame in evidence:
            conn.execute(
                "INSERT OR IGNORE INTO fact_evidence(run_id, fact_id, frame_id) VALUES (?, ?, ?)",
                (run_id, fact_id, frame),
            )
        active_facts[fact_id] = {"fact_id": fact_id, "fact_json": fact_json}

    # ------------------------------------------------------------------ 摘要
    def _fallback_summary(self, facts: list[dict[str, Any]]) -> str:
        """摘要模型多次无法满足一至三句时，用有效事实生成可核查的兜底摘要。"""
        selected = facts[-3:] if facts else []
        parts: list[str] = []
        for fact in selected:
            subject = str(fact.get("subject") or "机主").strip()
            action = str(fact.get("action") or "查看").strip()
            obj = str(fact.get("object") or "当前页面").strip()
            result = str(fact.get("result") or "").replace("。", "，").strip()
            text = f"{subject}{action}{obj}"
            if result:
                text += f"，{result}"
            if text not in parts:
                parts.append(text[:70])
        if not parts:
            return "机主查看了该事件中可见的页面内容。"
        text = "；".join(parts[:3]) + "。"
        return text[:220]

    def _store_summary_fallback(self, *, run_id: str, event_id: str, revision: int,
                                facts: list[dict[str, Any]], error: str) -> bool:
        fallback = self._fallback_summary(facts)
        fallback_ok = True
        try:
            summary_guard(fallback, facts, int(
                self.settings.get("events.summary.max_sentences", 3)
            ))
        except ValueError:
            fallback_ok = False
        with self.store.transaction() as conn:
            if fallback_ok:
                conn.execute(
                    "INSERT INTO summary_jobs(run_id, event_id, revision, status, attempts,"
                    " raw_json, last_error, created_at, updated_at)"
                    " VALUES (?, ?, ?, 'ready', 1, ?, ?, ?, ?)"
                    " ON CONFLICT(run_id, event_id, revision) DO UPDATE SET"
                    " status = 'ready', attempts = summary_jobs.attempts + 1,"
                    " raw_json = excluded.raw_json, last_error = excluded.last_error,"
                    " updated_at = excluded.updated_at",
                    (run_id, event_id, revision,
                     canonical_json({"fallback": True, "summary": fallback,
                                     "model_error": error}),
                     error, utc_now(), utc_now()),
                )
                conn.execute(
                    "UPDATE events SET summary = ?, summary_state = 'ready',"
                    " summary_revision = ? WHERE run_id = ? AND event_id = ?",
                    (fallback, revision, run_id, event_id),
                )
            else:
                conn.execute(
                    "INSERT INTO summary_jobs(run_id, event_id, revision, status, attempts,"
                    " raw_json, last_error, created_at, updated_at)"
                    " VALUES (?, ?, ?, 'failed', 1, '{}', ?, ?, ?)"
                    " ON CONFLICT(run_id, event_id, revision) DO UPDATE SET"
                    " status = 'failed', attempts = summary_jobs.attempts + 1,"
                    " last_error = excluded.last_error, updated_at = excluded.updated_at",
                    (run_id, event_id, revision, error, utc_now(), utc_now()),
                )
                conn.execute(
                    "UPDATE events SET summary_state = 'failed'"
                    " WHERE run_id = ? AND event_id = ?",
                    (run_id, event_id),
                )
        return fallback_ok

    def _ensure_summary(self, run_id: str, event_id: str, lease: Lease,
                        force: bool = False) -> bool:
        run = self.store.get_run(run_id)
        event = self._event(run_id, event_id)
        if run is None or event is None:
            return False
        if event["summary_state"] == "ready" and event["summary"] and not force:
            return True
        facts = self._event_facts(run_id, event_id)
        evidence_rows: list[Any] = []
        seen: set[str] = set()
        for fact in facts:
            for frame_id in fact["evidence_frame_ids"]:
                if frame_id in seen:
                    continue
                seen.add(frame_id)
                row = self.store.query_one(
                    "SELECT * FROM run_frames WHERE run_id = ? AND frame_id = ?",
                    (run_id, frame_id),
                )
                if row is not None:
                    evidence_rows.append(row)
        if not evidence_rows:
            evidence_rows = [
                row for row in self._frames_between(
                    run_id, int(event["start_seq"]), int(event["end_seq"] or event["start_seq"])
                )
            ]
        evidence_rows.sort(key=lambda row: int(row["seq"]))
        pictures: list[Any] = []
        if evidence_rows:
            pictures.append(evidence_rows[0])
            if evidence_rows[-1]["frame_id"] != evidence_rows[0]["frame_id"]:
                pictures.append(evidence_rows[-1])
        revision = int(event["summary_revision"]) + 1
        try:
            context = build_summary_context(
                self.store, run_id=run_id, run=run, event=event, facts=facts,
                evidence_frames=pictures, prior_summary=event["summary"], settings=self.settings,
            )
        except ContextLimit as exc:
            return self._store_summary_fallback(
                run_id=run_id, event_id=event_id, revision=revision,
                facts=facts, error=str(exc),
            )
        with self.store.transaction() as conn:
            conn.execute(
                "INSERT INTO summary_jobs(run_id, event_id, revision, status, attempts,"
                " raw_json, last_error, created_at, updated_at)"
                " VALUES (?, ?, ?, 'running', 1, '{}', NULL, ?, ?)"
                " ON CONFLICT(run_id, event_id, revision) DO UPDATE SET"
                " status = 'running', attempts = summary_jobs.attempts + 1,"
                " last_error = NULL, updated_at = excluded.updated_at",
                (run_id, event_id, revision, utc_now(), utc_now()),
            )
            conn.execute(
                "UPDATE events SET summary_state = 'pending' WHERE run_id = ? AND event_id = ?",
                (run_id, event_id),
            )
        self._hook("before_summary", run=run, event=event, revision=revision)
        stage = "summary"
        try:
            result = self.judge.render_summary(
                self.store, run_id=run_id,
                logical_step_key=f"summary:{event_id}:r{revision}",
                expected_state_version=int(self.store.checkpoint(run_id)["state_version"]),
                images=[self._image_ref(row) for row in pictures],
                context=context, facts=facts,
            )
        except (ModelCallError, ModelResponseError, ContextLimit) as exc:
            return self._store_summary_fallback(
                run_id=run_id, event_id=event_id, revision=revision,
                facts=facts, error=str(exc),
            )
        answer = result["answer"]
        try:
            summary_guard(answer["summary"], facts, int(self.settings.get("events.summary.max_sentences", 3)))
        except ValueError as exc:  # 二次保护，正常已由 judge 校验
            return self._store_summary_fallback(
                run_id=run_id, event_id=event_id, revision=revision,
                facts=facts, error=str(exc),
            )
        with self.store.transaction() as conn:
            conn.execute(
                "UPDATE events SET summary = ?, summary_state = 'ready',"
                " summary_revision = ? WHERE run_id = ? AND event_id = ?",
                (answer["summary"].strip(), revision, run_id, event_id),
            )
            conn.execute(
                "UPDATE summary_jobs SET status = 'ready', raw_json = ?, last_error = NULL,"
                " updated_at = ? WHERE run_id = ? AND event_id = ? AND revision = ?",
                (canonical_json({"summary": answer["summary"], "call_ids": result["call_ids"]}),
                 utc_now(), run_id, event_id, revision),
            )
        self._hook("after_summary_commit", run=run, event=event, revision=revision)
        return True

    def drain_summaries(self, run: Any, lease: Lease) -> int:
        pending = list(self.store.query(
            "SELECT event_id FROM events WHERE run_id = ? AND summary_state <> 'ready'"
            " ORDER BY start_seq",
            (run["run_id"],),
        ))
        failed = 0
        for row in pending:
            if not self._ensure_summary(run["run_id"], row["event_id"], lease):
                failed += 1
        return failed

    # ------------------------------------------------------------------ 复核
    def resolve_review(self, stream_id: str, review_file: Path, *,
                       continue_processing: bool = True,
                       allow_model_change: bool = False) -> dict[str, Any]:
        payload = json.loads(Path(review_file).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise EngineError("复核文件必须是 JSON 对象")
        stream = self.store.get_stream(stream_id)
        if stream is None:
            raise EngineError(f"时间流不存在：{stream_id}")
        run = self.store.active_run(stream_id)
        if run is None:
            raise EngineError(f"时间流 {stream_id} 没有活动版本")
        review_id = str(payload.get("review_id") or "")
        if not review_id:
            raise EngineError("复核文件缺少 review_id")
        review = self.store.query_one(
            "SELECT * FROM review_items WHERE run_id = ? AND review_id = ?",
            (run["run_id"], review_id),
        )
        if review is None:
            raise EngineError(f"复核项不存在：{review_id}")
        if review["status"] != "open":
            raise EngineError(f"复核项已解决：{review_id}")
        checkpoint = self.store.checkpoint(run["run_id"])
        expected = int(checkpoint["state_version"])
        given_version = payload.get("state_version")
        if given_version is None or int(given_version) != expected:
            raise ConflictError(
                f"复核状态版本过期：提交 {given_version}，当前 {expected}"
            )
        pending_row = self.store.query_one(
            "SELECT * FROM pending_intervals WHERE run_id = ? AND pending_id = ?",
            (run["run_id"], review["pending_id"]),
        )
        if pending_row is None:
            raise EngineError("复核项缺少待定区间")
        pending = self._pending(run["run_id"])
        resolution = payload.get("resolution") if isinstance(payload.get("resolution"), dict) else payload
        action = str(resolution.get("action") or "")
        if action not in ("same", "new"):
            raise EngineError("复核解决方案 action 只能是 same/new")
        operator = str(payload.get("operator") or resolution.get("operator") or "operator")
        reason = str(payload.get("reason") or resolution.get("reason") or "人工复核")
        pending_frames_all = self._frames_between(
            run["run_id"], int(pending_row["start_seq"]), int(pending_row["end_seq"])
        )
        current_event = self._current_event(run, checkpoint)
        if current_event is None:
            raise EngineError("复核时没有当前事件")
        review_start_seq = int(current_event["start_seq"])
        if action == "new":
            start_frame_id = str(resolution.get("new_event_start_frame_id") or "")
            start_row = next(
                (row for row in pending_frames_all if row["frame_id"] == start_frame_id), None
            )
            if start_row is None:
                raise EngineError("复核起点不在待定区间")
            review_start_seq = int(start_row["seq"])
        review_changes = list(resolution.get("fact_changes") or [])
        review_changes = self._merge_pending_changes(
            run["run_id"], review_changes, pending, action, review_start_seq
        )
        evidence_map = {}
        for row in self._frames_between(run["run_id"], 1, int(pending_row["end_seq"])):
            evidence_map[row["frame_id"]] = (
                "old" if int(row["seq"]) < review_start_seq else "new"
            ) if action == "new" else "current"
        active_old = {
            f["fact_id"]: f for f in self._event_facts(run["run_id"], current_event["event_id"])
        }
        try:
            self._validate_changes(
                review_changes, action=action,
                allowed_evidence={row["frame_id"] for row in pending_frames_all},
                evidence_event_map=evidence_map, start_seq=review_start_seq,
                current_event=current_event, new_event=None,
                active_facts=active_old, require_scope=None,
            )
        except ValueError as exc:
            raise EngineError(f"复核事实证据不合法：{exc}") from exc
        lease = Lease(self.store, run["run_id"]).acquire()
        try:
            with self.store.transaction() as conn:
                self.store.verify_lease(conn, run["run_id"], lease.owner, lease.epoch)
                current_event = self._current_event(run, checkpoint)
                if current_event is None:
                    raise EngineError("复核时没有当前事件")
                pending_frames = self._frames_between(
                    run["run_id"], int(pending_row["start_seq"]), int(pending_row["end_seq"])
                )
                start_seq = int(current_event["start_seq"])
                new_event_id = ""
                if action == "new":
                    start_frame_id = str(resolution.get("new_event_start_frame_id") or "")
                    if not start_frame_id:
                        raise EngineError("复核 new 解决方案缺少 new_event_start_frame_id")
                    start_row = next(
                        (row for row in pending_frames if row["frame_id"] == start_frame_id), None
                    )
                    if start_row is None:
                        raise EngineError("复核起点不在待定区间")
                    start_seq = int(start_row["seq"])
                    old_end = start_seq - 1
                    if old_end < int(current_event["start_seq"]):
                        raise EngineError("复核起点早于当前事件起点")
                    old_end_row = self._frame(run["run_id"], old_end)
                    conn.execute(
                        "UPDATE events SET status = 'closed', end_frame_id = ?, end_seq = ?,"
                        " last_seen = ? WHERE run_id = ? AND event_id = ?",
                        (old_end_row["frame_id"], old_end, original_time(old_end_row),
                         run["run_id"], current_event["event_id"]),
                    )
                    new_event_id = f"e{self._next_event_number(run['run_id']):06d}"
                    conn.execute(
                        "INSERT INTO events(run_id, event_id, status, start_frame_id, end_frame_id,"
                        " start_seq, end_seq, first_seen, last_seen, subject_json, summary,"
                        " summary_state, summary_revision, continues_from)"
                        " VALUES (?, ?, 'open', ?, NULL, ?, NULL, ?, ?, ?, '', 'pending', 0, NULL)",
                        (run["run_id"], new_event_id, start_row["frame_id"], start_seq,
                         original_time(start_row), original_time(pending_frames[-1]),
                         current_event["subject_json"]),
                    )
                    for row in pending_frames:
                        event_id = (
                            current_event["event_id"] if int(row["seq"]) < start_seq
                            else new_event_id
                        )
                        conn.execute(
                            "INSERT OR REPLACE INTO frame_assignments(run_id, frame_id, status,"
                            " event_id, tentative_event_id) VALUES (?, ?, 'confirmed', ?, NULL)",
                            (run["run_id"], row["frame_id"], event_id),
                        )
                    current_event_id = new_event_id
                else:
                    for row in pending_frames:
                        conn.execute(
                            "INSERT OR REPLACE INTO frame_assignments(run_id, frame_id, status,"
                            " event_id, tentative_event_id) VALUES (?, ?, 'confirmed', ?, NULL)",
                            (run["run_id"], row["frame_id"], current_event["event_id"]),
                        )
                    conn.execute(
                        "UPDATE events SET last_seen = ? WHERE run_id = ? AND event_id = ?",
                        (original_time(pending_frames_all[-1]), run["run_id"],
                         current_event["event_id"]),
                    )
                    current_event_id = current_event["event_id"]
                self._commit_changes_split(
                    conn, run_id=run["run_id"], old_event_id=current_event["event_id"],
                    new_event_id=new_event_id if action == "new" else None,
                    changes=review_changes, allowed_evidence=set(evidence_map),
                    observed_frame_id=pending_frames_all[-1]["frame_id"],
                    start_seq=review_start_seq,
                )
                conn.execute(
                    "UPDATE pending_intervals SET status = 'resolved', resolution_json = ?,"
                    " updated_at = ? WHERE run_id = ? AND pending_id = ?",
                    (canonical_json({"action": action, "reason": reason, "operator": operator,
                                     "start_seq": start_seq, "payload": payload}),
                     utc_now(), run["run_id"], pending_row["pending_id"]),
                )
                conn.execute(
                    "UPDATE review_items SET status = 'resolved', resolution_json = ?,"
                    " operator = ?, resolved_at = ? WHERE run_id = ? AND review_id = ?",
                    (canonical_json({"action": action, "reason": reason, **resolution}),
                     operator, utc_now(), run["run_id"], review_id),
                )
                self._insert_decision(
                    conn, run=run, kind="review", cursor_seq=int(pending_row["end_seq"]),
                    input_hash="human-review", expected_version=expected,
                    action="review", basis=reason,
                    normalized={"action": action, "resolution": resolution,
                                "operator": operator, "review_id": review_id},
                    call_ids=[],
                )
                self.store.update_checkpoint(
                    conn, run["run_id"], expected_version=expected,
                    state_version=expected + 1,
                    observed_seq=int(checkpoint["observed_seq"]),
                    stable_seq=int(pending_row["end_seq"]),
                    current_event_id=current_event_id,
                    lease_owner=lease.owner, lease_epoch=lease.epoch,
                )
                conn.execute(
                    "UPDATE streams SET status = 'active', pause_reason = NULL WHERE stream_id = ?",
                    (stream_id,),
                )
                conn.execute(
                    "UPDATE runs SET status = 'active' WHERE run_id = ?", (run["run_id"],)
                )
                if action == "new":
                    conn.execute(
                        "UPDATE events SET summary_state = 'pending' WHERE run_id = ?"
                        " AND event_id = ?",
                        (run["run_id"], current_event["event_id"]),
                    )
            # 复核后重新生成摘要；人工摘要若提供则直接采用。
            supplied_summary = str(resolution.get("summary") or "").strip()
            if supplied_summary:
                facts = self._event_facts(run["run_id"], current_event_id)
                summary_guard(supplied_summary, facts, int(
                    self.settings.get("events.summary.max_sentences", 3)
                ))
                with self.store.transaction() as conn:
                    conn.execute(
                        "UPDATE events SET summary = ?, summary_state = 'ready',"
                        " summary_revision = summary_revision + 1 WHERE run_id = ? AND event_id = ?",
                        (supplied_summary, run["run_id"], current_event_id),
                    )
            else:
                self._ensure_summary(run["run_id"], current_event_id, lease, force=True)
                if action == "new":
                    self._ensure_summary(run["run_id"], current_event["event_id"], lease)
            self.store.resolve_failures(run["run_id"])
        finally:
            lease.stop()
        result = {
            "stream_id": stream_id, "run_id": run["run_id"], "review_id": review_id,
            "action": action, "operator": operator, "continued": False,
        }
        if continue_processing:
            outcome = self.run(stream_id, run_id=run["run_id"], operation="review",
                               allow_model_change=allow_model_change)
            result["continued"] = True
            result["outcome"] = outcome.as_dict()
        return result

    # ------------------------------------------------------------------ 显式结束
    def finalize(self, stream_id: str, run_id: str | None = None,
                 allow_model_change: bool = False) -> RunOutcome:
        self.ensure_preflight()
        run = self.resolve_run(stream_id, run_id, allow_model_change=allow_model_change)
        stream = self.store.get_stream(stream_id)
        if run["status"] == "completed":
            from tools.event_export import EventExporter
            export = EventExporter(self.store).export(stream_id, run["run_id"])
            return self._outcome(stream_id, run["run_id"], export_revision=export["export_revision"])
        if stream["status"] == "paused" and stream["pause_reason"] == "review":
            review = self.store.query_one(
                "SELECT * FROM review_items WHERE run_id = ? AND status = 'open'"
                " ORDER BY created_at DESC LIMIT 1",
                (run["run_id"],),
            )
            raise ReviewRequired("存在未决复核项，不能发布最终关闭版本",
                                 review_id=review["review_id"] if review else None,
                                 pending_id=review["pending_id"] if review else None)
        lease = Lease(self.store, run["run_id"]).acquire()
        try:
            self.store.mark_running_calls_interrupted(run["run_id"])
            with self.store.transaction() as conn:
                conn.execute(
                    "UPDATE streams SET status = 'active', pause_reason = NULL WHERE stream_id = ?",
                    (stream_id,),
                )
                conn.execute(
                    "UPDATE runs SET status = 'active' WHERE run_id = ?", (run["run_id"],)
                )
            self._copy_prefix(self.store.get_run(run["run_id"]), lease)
            checkpoint = self.store.checkpoint(run["run_id"])
            total = int(self.store.query_one(
                "SELECT COUNT(*) AS n FROM run_frames WHERE run_id = ?", (run["run_id"],)
            )["n"])
            if int(checkpoint["observed_seq"]) < total:
                # 先消费完剩余帧，再判断未决尾段。
                outcome = self.run(stream_id, run_id=run["run_id"],
                                   allow_model_change=allow_model_change, operation="finalize")
                run = self.store.get_run(run["run_id"])
                if run["status"] == "completed":
                    return outcome
                lease.stop()
                lease = Lease(self.store, run["run_id"]).acquire()
                checkpoint = self.store.checkpoint(run["run_id"])
            pending = self._pending(run["run_id"])
            if pending is not None:
                review_id = self._create_review_for_pending(run, checkpoint, pending)
                raise ReviewRequired(
                    f"显式结束时存在未决尾段，已保存暂定归属并生成复核项 {review_id}",
                    review_id=review_id, pending_id=pending["pending_id"],
                )
            self.drain_summaries(run, lease)
            checkpoint = self.store.checkpoint(run["run_id"])
            remaining = self.store.query_one(
                "SELECT COUNT(*) AS n FROM events WHERE run_id = ?"
                " AND summary_state <> 'ready'",
                (run["run_id"],),
            )["n"]
            if int(remaining) > 0:
                raise ModelFailure("仍有事件摘要未就绪，不能发布最终快照", stage="finalize")
            export = self.finalize_locked(run, lease)
            return self._outcome(stream_id, run["run_id"],
                                 export_revision=export["export_revision"])
        finally:
            lease.stop()

    def finalize_locked(self, run: Any, lease: Lease) -> dict[str, Any]:
        checkpoint = self.store.checkpoint(run["run_id"])
        expected = int(checkpoint["state_version"])
        total = int(self.store.query_one(
            "SELECT COUNT(*) AS n FROM run_frames WHERE run_id = ?", (run["run_id"],)
        )["n"])
        if int(checkpoint["observed_seq"]) < total:
            raise EngineError("仍有未观察帧，不能最终关闭")
        pending = self._pending(run["run_id"])
        if pending is not None:
            review_id = self._create_review_for_pending(run, checkpoint, pending)
            raise ReviewRequired(
                f"存在未决尾段，不能发布最终快照；复核项 {review_id}",
                review_id=review_id, pending_id=pending["pending_id"],
            )
        current_event = self._current_event(run, checkpoint)
        self._hook("before_finalize", run=run, checkpoint=checkpoint)
        with self.store.transaction() as conn:
            self.store.verify_lease(conn, run["run_id"], lease.owner, lease.epoch)
            if current_event is not None:
                last = self._frame(run["run_id"], int(checkpoint["observed_seq"]))
                conn.execute(
                    "UPDATE events SET status = 'closed', end_frame_id = ?, end_seq = ?,"
                    " last_seen = ? WHERE run_id = ? AND event_id = ?",
                    (last["frame_id"], int(last["seq"]), original_time(last),
                     run["run_id"], current_event["event_id"]),
                )
            conn.execute(
                "UPDATE runs SET status = 'completed', end_requested = 1 WHERE run_id = ?",
                (run["run_id"],),
            )
            conn.execute(
                "UPDATE streams SET status = 'ended', pause_reason = NULL WHERE stream_id = ?",
                (run["stream_id"],),
            )
            self.store.update_checkpoint(
                conn, run["run_id"], expected_version=expected,
                state_version=expected + 1, observed_seq=int(checkpoint["observed_seq"]),
                stable_seq=int(checkpoint["observed_seq"]),
                current_event_id=checkpoint["current_event_id"],
                lease_owner=lease.owner, lease_epoch=lease.epoch,
            )
        from tools.event_export import EventExporter
        return EventExporter(self.store).export(run["stream_id"], run["run_id"])

    def _create_review_for_pending(self, run: Any, checkpoint: Any,
                                   pending: dict[str, Any]) -> str:
        existing = self.store.query_one(
            "SELECT * FROM review_items WHERE run_id = ? AND pending_id = ? AND status = 'open'",
            (run["run_id"], pending["pending_id"]),
        )
        if existing is not None:
            return existing["review_id"]
        review_id = new_id("review")
        candidates = [
            {"seq": item.get("seq"), "page": item.get("current_page"),
             "object": item.get("current_object"), "basis": item.get("basis")}
            for item in pending["observations"][-12:]
        ]
        with self.store.transaction() as conn:
            conn.execute(
                "INSERT INTO review_items(run_id, review_id, pending_id, kind, reason,"
                " candidate_json, state_version, status, resolution_json, operator,"
                " created_at, resolved_at) VALUES (?, ?, ?, 'pending', ?, ?, ?, 'open',"
                " NULL, NULL, ?, NULL)",
                (run["run_id"], review_id, pending["pending_id"],
                 "显式结束或处理结束时仍有未决帧", canonical_json(candidates),
                 int(checkpoint["state_version"]), utc_now()),
            )
            conn.execute(
                "UPDATE pending_intervals SET status = 'review', updated_at = ?"
                " WHERE run_id = ? AND pending_id = ?",
                (utc_now(), run["run_id"], pending["pending_id"]),
            )
            conn.execute(
                "UPDATE runs SET status = 'paused' WHERE run_id = ?", (run["run_id"],)
            )
            conn.execute(
                "UPDATE streams SET status = 'paused', pause_reason = 'review'"
                " WHERE stream_id = ?", (run["stream_id"],),
            )
        return review_id

    # ------------------------------------------------------------------ 失败处理
    def _pause_for_model(self, run: Any, lease: Lease, seq: int, stage: str,
                         exc: Exception) -> dict[str, Any]:
        state_version = int(self.store.checkpoint(run["run_id"])["state_version"])
        call_ids = getattr(exc, "call_ids", []) or []
        failure_id = self.store.save_failure(
            run_id=run["run_id"], seq=seq, kind=stage, phase="model",
            error={"message": str(exc), "type": type(exc).__name__, "call_ids": call_ids},
            state_version=state_version,
        )
        with self.store.transaction() as conn:
            self.store.verify_lease(conn, run["run_id"], lease.owner, lease.epoch)
            conn.execute(
                "UPDATE checkpoints SET state_version = state_version + 1 WHERE run_id = ?",
                (run["run_id"],),
            )
            conn.execute(
                "UPDATE runs SET status = 'paused' WHERE run_id = ?", (run["run_id"],)
            )
            conn.execute(
                "UPDATE streams SET status = 'paused', pause_reason = 'model_failure'"
                " WHERE stream_id = ?", (run["stream_id"],),
            )
        raise ModelFailure(
            f"模型阶段 {stage} 失败，已保存失败位置 seq={seq}：{exc}",
            failure_id=failure_id, stage=stage,
        )

    # ------------------------------------------------------------------ 计数
    def _counts(self, run_id: str) -> dict[str, int]:
        events = self.store.query_one(
            "SELECT COUNT(*) AS total, SUM(CASE WHEN status='closed' THEN 1 ELSE 0 END) AS closed"
            " FROM events WHERE run_id = ?", (run_id,)
        )
        pending = self.store.query_one(
            "SELECT COUNT(*) AS n FROM frame_assignments WHERE run_id = ? AND status = 'pending'",
            (run_id,),
        )
        summary = self.store.query_one(
            "SELECT COUNT(*) AS n FROM events WHERE run_id = ? AND summary_state <> 'ready'",
            (run_id,),
        )
        return {
            "events_total": int(events["total"] or 0),
            "events_closed": int(events["closed"] or 0),
            "pending_frames": int(pending["n"] or 0),
            "summary_pending": int(summary["n"] or 0),
        }

    def _outcome(self, stream_id: str, run_id: str, *, export_revision: str = "") -> RunOutcome:
        checkpoint = self.store.checkpoint(run_id)
        total = int(self.store.query_one(
            "SELECT COUNT(*) AS n FROM run_frames WHERE run_id = ?", (run_id,)
        )["n"])
        counts = self._counts(run_id)
        stream = self.store.get_stream(stream_id)
        return RunOutcome(
            stream_id=stream_id, run_id=run_id, status=stream["status"],
            observed_seq=int(checkpoint["observed_seq"]), stable_seq=int(checkpoint["stable_seq"]),
            total_frames=total, state_version=int(checkpoint["state_version"]),
            events_total=counts["events_total"], events_closed=counts["events_closed"],
            pending_frames=counts["pending_frames"], summary_pending=counts["summary_pending"],
            export_revision=export_revision,
            calls=self._call_stats(run_id),
        )

    # ------------------------------------------------------------------ 小工具
    def _next_event_number(self, run_id: str) -> int:
        row = self.store.query_one(
            "SELECT COUNT(*) AS n FROM events WHERE run_id = ?", (run_id,)
        )
        return int(row["n"] or 0) + 1

    def _insert_decision(self, conn: sqlite3.Connection, *, run: Any, kind: str,
                         cursor_seq: int, input_hash: str, expected_version: int,
                         action: str, basis: str, normalized: dict[str, Any],
                         call_ids: list[str]) -> str:
        key = hash_json({
            "run_id": run["run_id"], "kind": kind, "cursor_seq": cursor_seq,
            "input_hash": input_hash, "expected_version": expected_version,
            "action": action,
        })
        decision_id = new_id("decision")
        conn.execute(
            "INSERT OR IGNORE INTO decisions(decision_id, run_id, decision_key, kind,"
            " cursor_seq, input_hash, expected_state_version, observed_action, basis,"
            " normalized_response_json, call_ids_json, committed_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (decision_id, run["run_id"], key, kind, cursor_seq, input_hash, expected_version,
             action, basis, canonical_json(normalized), canonical_json(call_ids), utc_now()),
        )
        return decision_id

    def _observation(self, answer: dict[str, Any]) -> dict[str, Any]:
        return {
            "previous_app": answer.get("previous_app", ""),
            "previous_page": answer.get("previous_page", ""),
            "previous_object": answer.get("previous_object", ""),
            "current_app": answer.get("current_app", ""),
            "current_page": answer.get("current_page", ""),
            "current_object": answer.get("current_object", ""),
            "content_subject": answer.get("content_subject", ""),
            "owner_action": answer.get("owner_action", ""),
        }

    def _subject(self, answer: dict[str, Any]) -> dict[str, Any]:
        observation = self._observation(answer)
        return {
            "app": observation["current_app"],
            "page": observation["current_page"],
            "object": observation["current_object"],
            "content_subject": observation["content_subject"],
            "owner_action": observation["owner_action"],
        }

    def _gap(self, run_id: str, seq: int) -> float:
        if seq <= 1:
            return 0.0
        prev = self._frame(run_id, seq - 1)
        cur = self._frame(run_id, seq)
        return round((parse_iso(cur["capture_utc"]) - parse_iso(prev["capture_utc"])).total_seconds(), 3)
