"""一致性核验：SQL 不变量、调用/恢复状态与导出文件哈希。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

from src.config import Settings
from src.utils import atomic_write_text, sha256_file
from tools.event_store import EventStore, utc_now


class VerifyResult(dict):
    @property
    def ok(self) -> bool:
        return not self.get("errors")


def _error(result: dict[str, Any], code: str, message: str, **evidence: Any) -> None:
    result["errors"].append({"code": code, "message": message, "evidence": evidence})


def _warning(result: dict[str, Any], code: str, message: str, **evidence: Any) -> None:
    result["warnings"].append({"code": code, "message": message, "evidence": evidence})


def verify_run(
    settings: Settings,
    stream_id: str,
    run_id: str | None = None,
    *,
    expect_final: bool = False,
    check_export: bool = True,
) -> VerifyResult:
    store = EventStore(settings)
    result = VerifyResult({
        "ok": True, "stream_id": stream_id, "run_id": run_id or "",
        "checked_at": utc_now(), "errors": [], "warnings": [], "checks": {},
        "counts": {},
    })
    if not store.db_path.is_file():
        _error(result, "db_missing", f"数据库不存在：{store.db_path}")
        return result
    run = store.get_run(run_id) if run_id else store.active_run(stream_id)
    if run is None:
        _error(result, "run_missing", f"没有可核验的运行版本：{stream_id}/{run_id or 'active'}")
        return result
    if run["stream_id"] != stream_id:
        _error(result, "run_stream_mismatch", "运行版本不属于指定时间流")
        return result
    result["run_id"] = run["run_id"]
    final = bool(expect_final or run["status"] == "completed" or
                 (store.get_stream(stream_id) or {})["status"] == "ended")
    checkpoint = store.checkpoint(run["run_id"])
    frames = store.query(
        "SELECT * FROM run_frames WHERE run_id = ? ORDER BY seq", (run["run_id"],)
    )
    assignments = {
        row["frame_id"]: dict(row) for row in store.query(
            "SELECT * FROM frame_assignments WHERE run_id = ?", (run["run_id"],)
        )
    }
    events = store.query(
        "SELECT * FROM events WHERE run_id = ? ORDER BY start_seq", (run["run_id"],)
    )
    pending = store.query(
        "SELECT * FROM pending_intervals WHERE run_id = ? ORDER BY start_seq",
        (run["run_id"],),
    )
    result["counts"] = {
        "frames": len(frames),
        "observed_seq": int(checkpoint["observed_seq"]),
        "stable_seq": int(checkpoint["stable_seq"]),
        "state_version": int(checkpoint["state_version"]),
        "events": len(events),
        "pending_frames": sum(1 for row in assignments.values() if row["status"] == "pending"),
        "confirmed_frames": sum(1 for row in assignments.values() if row["status"] == "confirmed"),
        "pending_intervals": sum(1 for row in pending if row["status"] in ("open", "review")),
    }

    # 数据库完整性。
    integrity = store.query("PRAGMA integrity_check")
    result["checks"]["integrity_check"] = integrity[0][0] if integrity else ""
    if not integrity or integrity[0][0] != "ok":
        _error(result, "integrity_check", "SQLite integrity_check 未通过", rows=[dict(r) for r in integrity])
    foreign = store.query("PRAGMA foreign_key_check")
    result["checks"]["foreign_key_check"] = len(foreign)
    if foreign:
        _error(result, "foreign_key_check", "SQLite foreign_key_check 未通过",
               rows=[dict(r) for r in foreign[:20]])

    # run_frames 连续性。
    sequence_ok = True
    last_time = None
    last_order = None
    for index, frame in enumerate(frames, 1):
        if int(frame["seq"]) != index:
            sequence_ok = False
            _error(result, "seq_gap", "run_frames.seq 不连续",
                   expected=index, actual=frame["seq"], frame_id=frame["frame_id"])
        if last_time is not None and frame["capture_utc"] < last_time:
            _error(result, "time_regression", "采集时间倒退",
                   frame_id=frame["frame_id"], previous=last_time, current=frame["capture_utc"])
        if last_order is not None and frame["order_key"] < last_order:
            _error(result, "order_regression", "固定排序键倒退",
                   frame_id=frame["frame_id"], previous=last_order, current=frame["order_key"])
        last_time = frame["capture_utc"]
        last_order = frame["order_key"]
    result["checks"]["sequence_contiguous"] = sequence_ok

    # 帧覆盖：observed 范围内必须全部确定归属；未观察帧允许 pending/未分配。
    observed = int(checkpoint["observed_seq"])
    for frame in frames:
        seq = int(frame["seq"])
        assignment = assignments.get(frame["frame_id"])
        if assignment is None:
            if seq <= observed:
                _error(result, "frame_unassigned", "已观察帧没有归属",
                       frame_id=frame["frame_id"], seq=seq)
            elif final:
                _error(result, "frame_unassigned", "最终版本的帧没有归属",
                       frame_id=frame["frame_id"], seq=seq)
            else:
                _warning(result, "frame_unprocessed", "帧已导入但尚未观察",
                         frame_id=frame["frame_id"], seq=seq)
        elif assignment["status"] == "pending":
            if final:
                _error(result, "frame_pending", "最终版本仍有待定帧",
                       frame_id=frame["frame_id"], seq=seq)
            else:
                _warning(result, "frame_pending", "存在待定帧",
                         frame_id=frame["frame_id"], seq=seq)
    assigned_count = len(assignments)
    result["checks"]["assignment_count"] = assigned_count
    if assigned_count != observed:
        _error(result, "observed_assignment_mismatch",
               "checkpoint.observed_seq 与已登记归属数不一致",
               observed_seq=observed, assignments=assigned_count)

    # 稳定前缀。
    prefix = 0
    for frame in frames:
        assignment = assignments.get(frame["frame_id"])
        if assignment is not None and assignment["status"] == "confirmed":
            if int(frame["seq"]) == prefix + 1:
                prefix += 1
            else:
                break
        else:
            break
    result["checks"]["computed_stable_seq"] = prefix
    if prefix != int(checkpoint["stable_seq"]):
        _error(result, "stable_seq_mismatch", "checkpoint.stable_seq 不是最长连续确定前缀",
               checkpoint=int(checkpoint["stable_seq"]), computed=prefix)

    # 验收 SQL 7.1：最终帧覆盖。
    coverage_rows = store.query(
        "SELECT rf.seq, rf.frame_id FROM run_frames AS rf"
        " LEFT JOIN frame_assignments AS a"
        " ON a.run_id = rf.run_id AND a.frame_id = rf.frame_id"
        " WHERE rf.run_id = ? AND (a.status IS NULL OR a.status <> 'confirmed'"
        " OR a.event_id IS NULL)", (run["run_id"],)
    )
    result["checks"]["coverage_unconfirmed"] = len(coverage_rows)
    if coverage_rows and final:
        _error(result, "coverage_incomplete", "最终版本存在未确定归属帧",
               rows=[dict(row) for row in coverage_rows[:20]])

    # 验收 SQL 7.2：事件区间连续。
    interval_rows = store.query(
        "SELECT e.event_id, COUNT(rf.seq) AS n, MIN(rf.seq) AS first_seq,"
        " MAX(rf.seq) AS last_seq FROM events AS e"
        " LEFT JOIN frame_assignments AS a"
        " ON a.run_id = e.run_id AND a.event_id = e.event_id AND a.status = 'confirmed'"
        " LEFT JOIN run_frames AS rf"
        " ON rf.run_id = a.run_id AND rf.frame_id = a.frame_id"
        " WHERE e.run_id = ? GROUP BY e.event_id"
        " HAVING COUNT(rf.seq) = 0 OR COUNT(rf.seq) <> MAX(rf.seq) - MIN(rf.seq) + 1",
        (run["run_id"],)
    )
    result["checks"]["interval_violations"] = len(interval_rows)
    for row in interval_rows:
        _error(result, "event_interval", "事件成员区间不连续", **dict(row))
    ranges: list[tuple[int, int, str]] = []
    for event in events:
        members = [
            int(frame["seq"]) for frame in frames
            if assignments.get(frame["frame_id"], {}).get("event_id") == event["event_id"]
            and assignments[frame["frame_id"]]["status"] == "confirmed"
        ]
        if members:
            if int(event["start_seq"]) != min(members):
                _error(result, "event_start", "start_seq 与成员最小序号不一致",
                       event_id=event["event_id"], start_seq=event["start_seq"], members=members[:3])
            if event["status"] == "closed":
                if event["end_seq"] is None or int(event["end_seq"]) != max(members):
                    _error(result, "event_end", "closed 事件 end_seq 与成员最大序号不一致",
                           event_id=event["event_id"], end_seq=event["end_seq"], actual=max(members))
                if event["end_frame_id"] is None:
                    _error(result, "event_end_frame", "closed 事件缺少 end_frame_id",
                           event_id=event["event_id"])
        elif event["status"] == "closed":
            _error(result, "event_empty", "closed 事件没有确定成员", event_id=event["event_id"])
        ranges.append((int(event["start_seq"]), int(event["end_seq"] or event["start_seq"]),
                       event["event_id"]))
    ranges.sort()
    for previous, current in zip(ranges, ranges[1:]):
        if previous[1] >= current[0]:
            _error(result, "event_overlap", "事件区间重叠",
                   previous=previous, current=current)

    # 验收 SQL 7.3：有效事实有证据且证据归属正确。
    facts = store.query("SELECT * FROM facts WHERE run_id = ?", (run["run_id"],))
    evidence_rows = store.query(
        "SELECT * FROM fact_evidence WHERE run_id = ?", (run["run_id"],)
    )
    evidence_by_fact: dict[str, list[str]] = {}
    for row in evidence_rows:
        evidence_by_fact.setdefault(row["fact_id"], []).append(row["frame_id"])
    fact_by_id = {row["fact_id"]: row for row in facts}
    for fact in facts:
        evidence = evidence_by_fact.get(fact["fact_id"], [])
        if fact["status"] == "active" and not evidence:
            _error(result, "fact_without_evidence", "有效事实没有证据",
                   fact_id=fact["fact_id"], event_id=fact["event_id"])
        assignment = assignments.get(fact["observed_frame_id"])
        if assignment is None:
            _error(result, "fact_observed_unassigned", "事实观测帧没有归属",
                   fact_id=fact["fact_id"], frame_id=fact["observed_frame_id"])
        for frame_id in evidence:
            assignment = assignments.get(frame_id)
            if assignment is None or assignment["status"] != "confirmed":
                _error(result, "fact_evidence_unassigned", "事实证据帧未确定归属",
                       fact_id=fact["fact_id"], frame_id=frame_id)
            elif assignment["event_id"] != fact["event_id"]:
                _error(result, "fact_evidence_other_event", "事实证据归属其他事件",
                       fact_id=fact["fact_id"], frame_id=frame_id,
                       fact_event=fact["event_id"], assignment_event=assignment["event_id"])
        if fact["supersedes_fact_id"]:
            target = fact_by_id.get(fact["supersedes_fact_id"])
            if target is None:
                _error(result, "correction_target_missing", "纠错目标不存在",
                       fact_id=fact["fact_id"], target=fact["supersedes_fact_id"])
            elif target["status"] != "corrected":
                _error(result, "correction_target_status", "纠错目标未标记 corrected",
                       fact_id=fact["fact_id"], target=fact["supersedes_fact_id"])
    # 纠错链自引用/循环。
    for fact in facts:
        seen: set[str] = set()
        current = fact["fact_id"]
        while current:
            if current in seen:
                _error(result, "correction_cycle", "纠错链形成循环", fact_id=fact["fact_id"])
                break
            seen.add(current)
            row = fact_by_id.get(current)
            current = row["supersedes_fact_id"] if row else None

    # 验收 SQL 7.4：接续指向已结束且更早的事件。
    continuation_rows = store.query(
        "SELECT e.event_id, e.continues_from FROM events AS e"
        " JOIN run_frames AS start_rf"
        " ON start_rf.run_id = e.run_id AND start_rf.frame_id = e.start_frame_id"
        " LEFT JOIN events AS previous"
        " ON previous.run_id = e.run_id AND previous.event_id = e.continues_from"
        " LEFT JOIN run_frames AS end_rf"
        " ON end_rf.run_id = previous.run_id AND end_rf.frame_id = previous.end_frame_id"
        " WHERE e.run_id = ? AND e.continues_from IS NOT NULL"
        " AND (previous.event_id IS NULL OR previous.status <> 'closed'"
        " OR end_rf.seq IS NULL OR end_rf.seq >= start_rf.seq)",
        (run["run_id"],)
    )
    result["checks"]["continuation_violations"] = len(continuation_rows)
    for row in continuation_rows:
        _error(result, "continuation_invalid", "接续关系不合法", **dict(row))
    event_by_id = {row["event_id"]: row for row in events}
    for event in events:
        seen: set[str] = set()
        current = event["continues_from"]
        while current:
            if current in seen:
                _error(result, "continuation_cycle", "接续链形成循环", event_id=event["event_id"])
                break
            seen.add(current)
            row = event_by_id.get(current)
            current = row["continues_from"] if row else None

    # 完成版本与摘要状态。
    summary_rows = store.query(
        "SELECT event_id, status, summary_state FROM events WHERE run_id = ?"
        " AND (status <> 'closed' OR summary_state <> 'ready')", (run["run_id"],)
    )
    result["checks"]["unfinished_events"] = len(summary_rows)
    if summary_rows:
        if final:
            _error(result, "unfinished_events", "最终版本存在未关闭或摘要未就绪事件",
                   rows=[dict(row) for row in summary_rows])
        else:
            _warning(result, "unfinished_events", "开放版本存在未关闭或摘要未就绪事件",
                     rows=[dict(row) for row in summary_rows])
    if run["status"] == "completed":
        total = len(frames)
        if int(checkpoint["observed_seq"]) != total or int(checkpoint["stable_seq"]) != total:
            _error(result, "completed_cursor", "完成版本未处理全部帧",
                   total=total, observed=int(checkpoint["observed_seq"]),
                   stable=int(checkpoint["stable_seq"]))
        if (store.get_stream(stream_id) or {})["status"] != "ended":
            _error(result, "completed_stream", "完成版本的流状态不是 ended")
    stream = store.get_stream(stream_id)
    if stream and stream["active_run_id"] and stream["active_run_id"] != run["run_id"]:
        if run["status"] in ("active", "paused"):
            _error(result, "active_run_mismatch", "活动版本指针与运行版本不一致",
                   active=stream["active_run_id"], run=run["run_id"])

    # 调用审计：完成版本不应有 running 调用。
    running_calls = store.query(
        "SELECT call_id, logical_step_key, stage FROM call_attempts"
        " WHERE run_id = ? AND status = 'running'", (run["run_id"],)
    )
    result["checks"]["running_calls"] = len(running_calls)
    if running_calls:
        if run["status"] in ("completed",) or final:
            _error(result, "running_calls", "最终版本仍有未结束调用",
                   rows=[dict(row) for row in running_calls])
        else:
            _warning(result, "running_calls", "存在运行中调用",
                     rows=[dict(row) for row in running_calls])

    if check_export:
        _verify_export(store, stream_id, run["run_id"], checkpoint, final, result)

    result["ok"] = not result["errors"]
    report_path = store.export_root / stream_id / run["run_id"] / f"verify-{_stamp()}.json"
    atomic_write_text(report_path, json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    result["report_path"] = str(report_path)
    return result


def _verify_export(store: EventStore, stream_id: str, run_id: str, checkpoint: Any,
                   final: bool, result: dict[str, Any]) -> None:
    run_dir = store.export_root / stream_id / run_id
    current_path = run_dir / "current.json"
    if not current_path.is_file():
        if final:
            _error(result, "export_missing", "最终版本没有 current.json", path=str(current_path))
        else:
            _warning(result, "export_missing", "尚无导出快照", path=str(current_path))
        return
    try:
        current = json.loads(current_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        _error(result, "current_invalid", f"current.json 无法解析：{exc}")
        return
    snapshot = (run_dir / str(current.get("snapshot") or "")).resolve()
    try:
        snapshot.relative_to(run_dir.resolve())
    except ValueError:
        _error(result, "snapshot_path", "快照路径越界", path=str(snapshot))
        return
    manifest_path = snapshot / "manifest.json"
    if not manifest_path.is_file():
        _error(result, "manifest_missing", "快照 manifest 缺失", path=str(manifest_path))
        return
    manifest_hash = sha256_file(manifest_path)
    if manifest_hash != current.get("manifest_sha256"):
        _error(result, "manifest_hash", "current.manifest_sha256 与 manifest 文件不符",
               expected=current.get("manifest_sha256"), actual=manifest_hash)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        _error(result, "manifest_invalid", f"manifest 无法解析：{exc}")
        return
    for key in ("stream_id", "run_id", "export_revision"):
        if manifest.get(key) != current.get(key):
            _error(result, "pointer_manifest_mismatch", f"current 与 manifest 的 {key} 不一致",
                   current=current.get(key), manifest=manifest.get(key))
    if int(manifest.get("state_version", -1)) != int(current.get("state_version", -2)):
        _error(result, "state_version_mismatch", "current 与 manifest 的 state_version 不一致")
    if final and int(current.get("state_version", -1)) != int(checkpoint["state_version"]):
        _error(result, "export_stale", "最终导出不是当前状态版本",
               export_version=current.get("state_version"),
               checkpoint=int(checkpoint["state_version"]))
    expected_revision = f"export-{int(current.get('state_version', -1)):08d}"
    if current.get("export_revision") != expected_revision:
        _error(result, "revision", "导出修订号与状态版本不符",
               revision=current.get("export_revision"), expected=expected_revision)
    files = manifest.get("files") or []
    listed = set()
    for item in files:
        path = snapshot / str(item.get("path") or "")
        if not path.is_file():
            _error(result, "export_file_missing", "manifest 列出的文件不存在", path=str(path))
            continue
        if sha256_file(path) != item.get("sha256"):
            _error(result, "export_file_hash", "导出文件哈希不符", path=str(path))
        if int(path.stat().st_size) != int(item.get("size", -1)):
            _error(result, "export_file_size", "导出文件大小不符", path=str(path))
        listed.add(str(item.get("path")))
        if str(item.get("path")).startswith("events/") and path.suffix.lower() in (
            ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"
        ):
            try:
                with Image.open(path) as image:
                    image.verify()
            except Exception as exc:  # noqa: BLE001
                _error(result, "export_image_decode", f"导出图片无法解码：{exc}",
                       path=str(path))
    # 事件卡版本一致性、帧唯一性：直接遍历快照内的事件目录（已取消全局事件索引）。
    events_root = snapshot / "events"
    event_dirs = (
        sorted(path for path in events_root.iterdir() if path.is_dir())
        if events_root.is_dir() else []
    )
    frame_ids: list[str] = []
    for event_dir in event_dirs:
        card_path = event_dir / "event.json"
        if not card_path.is_file():
            _error(result, "event_card_missing", "事件目录缺少 event.json", path=str(card_path))
            continue
        card = json.loads(card_path.read_text(encoding="utf-8"))
        for key, expected in (("run_id", current.get("run_id")),
                              ("export_revision", current.get("export_revision")),
                              ("state_version", current.get("state_version"))):
            if card.get(key) != expected:
                _error(result, "event_card_version", f"事件卡 {key} 与 current 不一致",
                       event_id=event_dir.name, value=card.get(key), expected=expected)
        frames_path = event_dir / "frames.jsonl"
        if not frames_path.is_file():
            _error(result, "event_frames_missing", "事件帧清单缺失", path=str(frames_path))
            continue
        for frame_line in frames_path.read_text(encoding="utf-8").splitlines():
            if not frame_line.strip():
                continue
            frame = json.loads(frame_line)
            frame_ids.append(frame["frame_id"])
            image_path = event_dir / str(frame.get("image") or "")
            if not image_path.is_file():
                _error(result, "event_image_missing", "事件图片缺失", path=str(image_path))
            elif sha256_file(image_path) != frame.get("sha256"):
                _error(result, "event_image_hash", "事件图片哈希与帧记录不符",
                       path=str(image_path))
    if len(frame_ids) != len(set(frame_ids)):
        _error(result, "export_duplicate_frame", "同一帧在导出中出现多次")
    db_frames = store.query(
        "SELECT frame_id, sha256 FROM run_frames WHERE run_id = ?", (run_id,)
    )
    observed_frames = store.query(
        "SELECT rf.frame_id FROM run_frames rf JOIN frame_assignments a"
        " ON a.run_id = rf.run_id AND a.frame_id = rf.frame_id WHERE rf.run_id = ?",
        (run_id,),
    )
    if final and len(frame_ids) != len(db_frames):
        _error(result, "export_frame_count", "最终导出帧数与数据库不一致",
               export=len(frame_ids), database=len(db_frames))
    elif not final and len(frame_ids) != len(observed_frames):
        _error(result, "export_frame_count", "开放导出帧数与已登记归属数不一致",
               export=len(frame_ids), observed=len(observed_frames))
    db_by_id = {row["frame_id"]: row["sha256"] for row in db_frames}
    for frame_id in frame_ids:
        if frame_id not in db_by_id:
            _error(result, "export_unknown_frame", "导出包含数据库之外的帧", frame_id=frame_id)
    if final:
        if int(manifest.get("pending_frame_count", -1)) != 0:
            _error(result, "export_pending", "最终快照仍有待定帧",
                   pending=manifest.get("pending_frame_count"))
        if int(manifest.get("frame_count", -1)) != len(db_frames):
            _error(result, "export_final_count", "最终快照帧数不等于输入帧数",
                   export=manifest.get("frame_count"), database=len(db_frames))
    result["checks"]["export_files"] = len(files)
    result["checks"]["export_frames"] = len(frame_ids)
    result["checks"]["export_revision"] = current.get("export_revision")


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def write_verify_report(result: VerifyResult, path: Path) -> None:
    atomic_write_text(path, json.dumps(result, ensure_ascii=False, indent=2) + "\n")
