"""一致导出：不可变快照、manifest、current 指针、硬链接优先和复制兜底。

快照内不再生成全局事件索引 ``events.jsonl``：事件目录（``events/<event_id>/``）
中的 event.json、summary.md、frames.jsonl 与图片是唯一事实来源，读取方直接遍历
事件目录即可，避免索引与事件卡两份数据的一致性负担。
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

from src.utils import atomic_write_text, ensure_dir, sha256_file
from tools.event_context import original_time, parse_metadata
from tools.event_store import EventStore, canonical_json, utc_now


class ExportError(RuntimeError):
    pass


class EventExporter:
    def __init__(self, store: EventStore, hooks: dict[str, Any] | None = None) -> None:
        self.store = store
        self.hooks = hooks or {}

    def _hook(self, name: str, **payload: Any) -> None:
        callback = self.hooks.get(name)
        if callback is not None:
            callback(**payload)

    @contextmanager
    def _run_lock(self, run_dir: Path) -> Iterator[None]:
        ensure_dir(run_dir)
        lock_path = run_dir / ".export.lock"
        handle = open(lock_path, "a+", encoding="utf-8")
        try:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            except OSError:
                pass
            yield
        finally:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            handle.close()

    def export(self, stream_id: str, run_id: str | None = None) -> dict[str, Any]:
        run = self.store.get_run(run_id) if run_id else self.store.active_run(stream_id)
        if run is None:
            raise ExportError(f"没有可导出的运行版本：{stream_id}/{run_id or 'active'}")
        if run["stream_id"] != stream_id:
            raise ExportError("运行版本不属于指定时间流")
        checkpoint = self.store.checkpoint(run["run_id"])
        state_version = int(checkpoint["state_version"])
        revision = f"export-{state_version:08d}"
        run_dir = self.store.export_root / stream_id / run["run_id"]
        with self._run_lock(run_dir):
            existing = self.store.query_one(
                "SELECT * FROM export_jobs WHERE run_id = ? AND export_revision = ?",
                (run["run_id"], revision),
            )
            current = self._read_current(run_dir)
            if existing is not None and existing["status"] == "ready":
                snapshot = Path(existing["snapshot_path"] or "")
                if snapshot.is_dir() and current and current.get("export_revision") == revision:
                    if current.get("manifest_sha256") == existing["manifest_hash"]:
                        return self._result(run, revision, snapshot, existing["manifest_hash"],
                                            state_version, reused=True)
            with self.store.transaction() as conn:
                conn.execute(
                    "INSERT INTO export_jobs(run_id, export_revision, requested_state_version,"
                    " snapshot_state_version, status, snapshot_path, manifest_hash, last_error,"
                    " created_at, finished_at) VALUES (?, ?, ?, NULL, 'running', NULL, NULL,"
                    " NULL, ?, NULL) ON CONFLICT(run_id, export_revision) DO UPDATE SET"
                    " status = 'running', requested_state_version = excluded.requested_state_version,"
                    " last_error = NULL",
                    (run["run_id"], revision, state_version, utc_now()),
                )
            try:
                snapshot, manifest_hash = self._build_snapshot(
                    stream_id, run, checkpoint, revision
                )
                self._hook("after_snapshot_before_db_ready", run=run,
                           revision=revision, snapshot=snapshot)
                with self.store.transaction() as conn:
                    conn.execute(
                        "UPDATE export_jobs SET status = 'ready', snapshot_state_version = ?,"
                        " snapshot_path = ?, manifest_hash = ?, finished_at = ?"
                        " WHERE run_id = ? AND export_revision = ?",
                        (state_version, str(snapshot), manifest_hash, utc_now(),
                         run["run_id"], revision),
                    )
                self._hook("after_db_ready_before_pointer", run=run,
                           revision=revision, snapshot=snapshot)
                pointer = self._read_current(run_dir)
                if pointer and int(pointer.get("state_version", -1)) > state_version:
                    with self.store.transaction() as conn:
                        conn.execute(
                            "UPDATE export_jobs SET status = 'superseded', last_error = ?"
                            " WHERE run_id = ? AND export_revision = ?",
                            ("较旧状态不得覆盖较新 current 指针", run["run_id"], revision),
                        )
                    return self._result(run, revision, snapshot, manifest_hash, state_version,
                                        superseded=True)
                self._write_current(
                    run_dir, stream_id, run, revision, state_version, snapshot, manifest_hash
                )
                return self._result(run, revision, snapshot, manifest_hash, state_version)
            except Exception as exc:  # noqa: BLE001
                with self.store.transaction() as conn:
                    conn.execute(
                        "UPDATE export_jobs SET status = 'failed', last_error = ?,"
                        " finished_at = ? WHERE run_id = ? AND export_revision = ?",
                        (str(exc), utc_now(), run["run_id"], revision),
                    )
                raise

    def _result(self, run: Any, revision: str, snapshot: Path, manifest_hash: str,
                state_version: int, *, reused: bool = False, superseded: bool = False,
                warnings: list[str] | None = None) -> dict[str, Any]:
        return {
            "stream_id": run["stream_id"],
            "run_id": run["run_id"],
            "export_revision": revision,
            "state_version": state_version,
            "snapshot": str(snapshot),
            "manifest_sha256": manifest_hash,
            "reused": reused,
            "superseded": superseded,
            "warnings": warnings or [],
        }

    # ------------------------------------------------------------------ 快照
    def _read_snapshot_data(self, run: Any, checkpoint: Any) -> dict[str, Any]:
        conn = self.store.connect(readonly=False)
        try:
            conn.execute("BEGIN")
            run_id = run["run_id"]
            frames = [dict(row) for row in conn.execute(
                "SELECT * FROM run_frames WHERE run_id = ? ORDER BY seq", (run_id,)
            )]
            assignments = {
                row["frame_id"]: dict(row)
                for row in conn.execute(
                    "SELECT * FROM frame_assignments WHERE run_id = ?", (run_id,)
                )
            }
            events = [dict(row) for row in conn.execute(
                "SELECT * FROM events WHERE run_id = ? ORDER BY start_seq", (run_id,)
            )]
            facts = [dict(row) for row in conn.execute(
                "SELECT * FROM facts WHERE run_id = ? ORDER BY created_at, fact_id", (run_id,)
            )]
            evidence_rows = [dict(row) for row in conn.execute(
                "SELECT * FROM fact_evidence WHERE run_id = ?", (run_id,)
            )]
            blobs = {row["sha256"]: dict(row) for row in conn.execute("SELECT * FROM blobs")}
            conn.execute("COMMIT")
            return {
                "run": dict(run), "checkpoint": dict(checkpoint), "frames": frames,
                "assignments": assignments, "events": events, "facts": facts,
                "fact_evidence": evidence_rows, "blobs": blobs,
            }
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except Exception:  # noqa: BLE001
                pass
            raise
        finally:
            conn.close()

    def _build_snapshot(self, stream_id: str, run: Any, checkpoint: Any,
                        revision: str) -> tuple[Path, str]:
        data = self._read_snapshot_data(run, checkpoint)
        run_dir = self.store.export_root / stream_id / run["run_id"]
        snapshots = run_dir / "snapshots"
        ensure_dir(snapshots)
        temp = Path(tempfile.mkdtemp(dir=str(snapshots), prefix=f".tmp-{revision}-"))
        files: list[dict[str, Any]] = []
        try:
            events = data["events"]
            frames = data["frames"]
            assignments = data["assignments"]
            by_id = {row["frame_id"]: row for row in frames}
            facts_by_event: dict[str, list[dict[str, Any]]] = {}
            evidence_by_fact: dict[str, list[str]] = {}
            for row in data["fact_evidence"]:
                evidence_by_fact.setdefault(row["fact_id"], []).append(row["frame_id"])
            for fact in data["facts"]:
                item = dict(fact)
                item["fact"] = json.loads(fact["fact_json"])
                item["evidence_frame_ids"] = sorted(evidence_by_fact.get(fact["fact_id"], []))
                facts_by_event.setdefault(fact["event_id"], []).append(item)
            processed_through = None
            observed = int(checkpoint["observed_seq"])
            if observed > 0:
                row = next((f for f in frames if int(f["seq"]) == observed), None)
                processed_through = row["frame_id"] if row else None
            for event in events:
                event_id = event["event_id"]
                members = [
                    frame for frame in frames
                    if assignments.get(frame["frame_id"], {}).get("event_id") == event_id
                    or assignments.get(frame["frame_id"], {}).get("tentative_event_id") == event_id
                ]
                members.sort(key=lambda row: int(row["seq"]))
                pending = [
                    row["frame_id"] for row in members
                    if assignments.get(row["frame_id"], {}).get("status") == "pending"
                ]
                confirmed = [
                    row["frame_id"] for row in members
                    if assignments.get(row["frame_id"], {}).get("status") == "confirmed"
                ]
                last_confirmed = None
                for row in reversed(members):
                    if assignments.get(row["frame_id"], {}).get("status") == "confirmed":
                        last_confirmed = row["frame_id"]
                        break
                event_dir = temp / "events" / event_id
                images_dir = event_dir / "images"
                ensure_dir(images_dir)
                frame_rows = []
                for frame in members:
                    image_name = f"{int(frame['seq']):06d}_{frame['frame_id']}{self._suffix(frame)}"
                    image_path = images_dir / image_name
                    self._materialize_image(image_path, frame, data["blobs"])
                    assignment = assignments.get(frame["frame_id"], {})
                    frame_rows.append({
                        "frame_id": frame["frame_id"],
                        "seq": int(frame["seq"]),
                        "capture_time": original_time_dict(frame),
                        "source_path": frame["source_path"],
                        "sha256": frame["sha256"],
                        "image": f"images/{image_name}",
                        "assignment_status": assignment.get("status", "unassigned"),
                        "event_id": assignment.get("event_id"),
                        "tentative_event_id": assignment.get("tentative_event_id"),
                        "missing_fields": parse_metadata(frame["input_metadata_json"]).get(
                            "missing_fields", []
                        ),
                        "input_hash": frame["input_hash"],
                    })
                    relative = image_path.relative_to(temp).as_posix()
                    files.append(self._file_entry(image_path, relative))
                atomic_write_text(event_dir / "frames.jsonl", _jsonl(frame_rows))
                event_facts = facts_by_event.get(event_id, [])
                active_facts = [
                    self._fact_export(item) for item in event_facts if item["status"] == "active"
                ]
                corrected_facts = [
                    self._fact_export(item) for item in event_facts if item["status"] == "corrected"
                ]
                subject = _safe_json(event["subject_json"], {})
                card = {
                    "schema_version": 1,
                    "stream_id": stream_id,
                    "run_id": run["run_id"],
                    "event_id": event_id,
                    "status": event["status"],
                    "start_frame_id": event["start_frame_id"],
                    "end_frame_id": event["end_frame_id"],
                    "last_confirmed_frame_id": last_confirmed,
                    "first_seen": event["first_seen"],
                    "last_seen": event["last_seen"],
                    "summary": event["summary"],
                    "summary_state": event["summary_state"],
                    "summary_revision": int(event["summary_revision"]),
                    "subject": subject,
                    "continues_from": event["continues_from"],
                    "facts": active_facts,
                    "corrected_facts": corrected_facts,
                    "pending_frame_ids": pending,
                    "processed_through_frame_id": (
                        processed_through if event["status"] == "open" else event["end_frame_id"]
                    ),
                    "state_version": int(checkpoint["state_version"]),
                    "export_revision": revision,
                    "frame_count": len(members),
                    "confirmed_frame_count": len(confirmed),
                    "pending_count": len(pending),
                }
                atomic_write_text(event_dir / "event.json", _json(card))
                files.append(self._file_entry(event_dir / "event.json",
                                              f"events/{event_id}/event.json"))
                summary_md = (
                    f"# 事件 {event_id}\n\n{event['summary'] or '（摘要尚未生成）'}\n\n"
                    f"- 时间流：{stream_id}\n- 运行版本：{run['run_id']}\n"
                    f"- 状态：{event['status']} / 摘要 {event['summary_state']}\n"
                    f"- 起止帧：{event['start_frame_id']} → "
                    f"{event['end_frame_id'] or last_confirmed or ''}\n"
                    f"- 导出版本：{revision}（state_version {checkpoint['state_version']}）\n"
                    f"- 成员帧：{len(confirmed)} 确定，{len(pending)} 待定\n"
                )
                atomic_write_text(event_dir / "summary.md", summary_md)
                files.append(self._file_entry(event_dir / "summary.md",
                                              f"events/{event_id}/summary.md"))
                files.append(self._file_entry(event_dir / "frames.jsonl",
                                              f"events/{event_id}/frames.jsonl"))
            manifest = {
                "schema_version": 1,
                "stream_id": stream_id,
                "run_id": run["run_id"],
                "export_revision": revision,
                "state_version": int(checkpoint["state_version"]),
                "observed_seq": int(checkpoint["observed_seq"]),
                "stable_seq": int(checkpoint["stable_seq"]),
                "stream_status": self.store.get_stream(stream_id)["status"],
                "run_status": self.store.get_run(run["run_id"])["status"],
                "exported_at": utc_now(),
                "event_count": len(events),
                "frame_count": sum(1 for row in frames if row["frame_id"] in assignments),
                "input_frame_count": len(frames),
                "confirmed_frame_count": sum(
                    1 for row in assignments.values() if row["status"] == "confirmed"
                ),
                "pending_frame_count": sum(
                    1 for row in assignments.values() if row["status"] == "pending"
                ),
                "files": sorted(files, key=lambda item: item["path"]),
            }
            atomic_write_text(temp / "manifest.json", _json(manifest))
            manifest_sha = sha256_file(temp / "manifest.json")
            self._hook("before_publish", run=run, revision=revision, snapshot=temp)
            final = snapshots / revision
            if final.exists():
                stale = snapshots / f".stale-{revision}-{uuid4().hex[:8]}"
                os.replace(final, stale)
                try:
                    shutil.rmtree(stale)
                except OSError:
                    pass
            os.replace(temp, final)
            return final, manifest_sha
        except BaseException:
            shutil.rmtree(temp, ignore_errors=True)
            raise

    def _materialize_image(self, target: Path, frame: dict[str, Any],
                           blobs: dict[str, dict[str, Any]]) -> None:
        blob = blobs.get(frame["sha256"])
        if blob is None:
            raise ExportError(f"缺少内容证据：{frame['sha256']}")
        source = Path(blob["evidence_path"])
        if not source.is_file():
            raise ExportError(f"证据文件缺失：{source}")
        ensure_dir(target.parent)
        if target.exists():
            if sha256_file(target) != frame["sha256"]:
                raise ExportError(f"导出图片内容不符：{target}")
            return
        try:
            os.link(source, target)
        except OSError:
            fd, tmp_name = tempfile.mkstemp(dir=str(target.parent),
                                            prefix=f".{target.name}.", suffix=".part")
            try:
                with os.fdopen(fd, "wb") as handle, open(source, "rb") as src:
                    shutil.copyfileobj(src, handle)
                    handle.flush()
                    os.fsync(handle.fileno())
                if sha256_file(tmp_name) != frame["sha256"]:
                    raise ExportError(f"复制兜底后哈希不符：{source}")
                os.replace(tmp_name, target)
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        if sha256_file(target) != frame["sha256"]:
            raise ExportError(f"导出图片哈希不符：{target}")

    @staticmethod
    def _suffix(frame: dict[str, Any]) -> str:
        meta = parse_metadata(frame.get("input_metadata_json"))
        suffix = str(meta.get("suffix") or "")
        if not suffix:
            suffix = Path(frame.get("source_path") or "").suffix or ".jpg"
        return suffix if suffix.startswith(".") else f".{suffix}"

    @staticmethod
    def _file_entry(path: Path, relative: str) -> dict[str, Any]:
        return {"path": relative, "sha256": sha256_file(path), "size": path.stat().st_size}

    @staticmethod
    def _fact_export(item: dict[str, Any]) -> dict[str, Any]:
        fact = item.get("fact") or {}
        return {
            "fact_id": item["fact_id"],
            "status": item["status"],
            "subject": fact.get("subject", ""),
            "action": fact.get("action", ""),
            "object": fact.get("object", ""),
            "result": fact.get("result", ""),
            "observed_frame_id": item["observed_frame_id"],
            "evidence_frame_ids": item.get("evidence_frame_ids", []),
            "supersedes_fact_id": item.get("supersedes_fact_id"),
            "created_at": item.get("created_at"),
        }

    # ------------------------------------------------------------------ 指针
    def _read_current(self, run_dir: Path) -> dict[str, Any] | None:
        path = run_dir / "current.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def _write_current(self, run_dir: Path, stream_id: str, run: Any, revision: str,
                       state_version: int, snapshot: Path, manifest_hash: str) -> None:
        pointer = {
            "schema_version": 1,
            "stream_id": stream_id,
            "run_id": run["run_id"],
            "export_revision": revision,
            "state_version": state_version,
            "snapshot": f"snapshots/{revision}",
            "manifest_sha256": manifest_hash,
            "updated_at": utc_now(),
        }
        atomic_write_text(run_dir / "current.json", _json(pointer))


def _safe_json(value: str | None, default: Any) -> Any:
    try:
        return json.loads(value) if value else default
    except json.JSONDecodeError:
        return default


def original_time_dict(frame: dict[str, Any]) -> str:
    meta = parse_metadata(frame.get("input_metadata_json"))
    return str(meta.get("capture_time_original") or frame.get("capture_time") or "")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def _jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def read_current(store: EventStore, stream_id: str, run_id: str) -> dict[str, Any] | None:
    path = store.export_root / stream_id / run_id / "current.json"
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None
