"""批次导入：稳定采集身份、固定时间清单、独立原图证据池与预检。

预检不推进业务游标。只有全部致命问题排除后，才把证据和登记写入数据库。
可读截图缺少 OCR/单帧描述时继续处理，并记录 missing_fields。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from zoneinfo import ZoneInfo

from PIL import Image

from src.config import Settings
from src.ocr_engine import OCREngine
from src.scanner import scan_images
from memory_core.device_state import normalize_device_state
from src.utils import SUPPORTED_IMAGE_SUFFIXES, ensure_dir, parse_capture_time, sha256_file
from tools.event_store import (
    EventStore,
    canonical_json,
    hash_json,
    new_id,
    utc_now,
)

MEDIA_TYPES = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "BMP": "image/bmp",
    "TIFF": "image/tiff",
    "GIF": "image/gif",
}


class PreflightError(RuntimeError):
    """预检发现致命问题，批次不得推进。"""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("；".join(problems[:8]))


@dataclass
class PreparedFrame:
    source_key: str
    capture_original: str
    capture_utc: str
    capture_source: str
    image_path: Path
    image_field: str
    ocr_path: Path | None
    ocr_ref: str
    ocr_text: str | None
    description_path: Path | None
    description_ref: str
    description_text: str | None
    sha256: str
    media_type: str
    suffix: str
    size_bytes: int
    width: int
    height: int
    missing_fields: list[str] = field(default_factory=list)
    order_key: str = ""
    input_hash: str = ""
    frame_id: str = ""
    input_metadata: dict[str, Any] = field(default_factory=dict)

    def run_frame_metadata(self) -> dict[str, Any]:
        state = self.input_metadata.get("device_state") or {}
        return {
            **({"device_state": state} if state else {}),
            "capture_time_original": self.capture_original,
            "capture_time_source": self.capture_source,
            "timezone": self.input_metadata.get("timezone", ""),
            "missing_fields": list(self.missing_fields),
            "ocr_ref": self.ocr_ref,
            "description_ref": self.description_ref,
            "image_field": self.image_field,
            "image_abs": str(self.image_path),
            "size_bytes": self.size_bytes,
            "width": self.width,
            "height": self.height,
            "media_type": self.media_type,
            "suffix": self.suffix,
        }

    def compute_hash(self) -> str:
        ocr_hash = hash_text(self.ocr_text)
        desc_hash = hash_text(self.description_text)
        state = self.input_metadata.get("device_state") or {}
        return hash_json({
            **({"device_state": state} if state else {}),
            "sha256": self.sha256,
            "capture_utc": self.capture_utc,
            "source_key": self.source_key,
            "ocr_sha256": ocr_hash,
            "description_sha256": desc_hash,
        })


@dataclass
class PreparedBatch:
    rows: list[PreparedFrame]
    manifest_hash: str
    manifest_json: str
    batch_id: str
    input_root: Path
    manifest_path: Path | None
    warnings: list[str] = field(default_factory=list)


@dataclass
class IngestResult:
    stream_id: str
    run_id: str
    created_run: bool
    rebuild_reason: str
    recovery_start_seq: int
    parent_run_id: str | None
    added_frames: int
    total_frames: int
    batch_id: str
    manifest_hash: str
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "stream_id": self.stream_id,
            "run_id": self.run_id,
            "created_run": self.created_run,
            "rebuild_reason": self.rebuild_reason,
            "recovery_start_seq": self.recovery_start_seq,
            "parent_run_id": self.parent_run_id,
            "added_frames": self.added_frames,
            "total_frames": self.total_frames,
            "batch_id": self.batch_id,
            "manifest_hash": self.manifest_hash,
            "warnings": self.warnings,
            "notes": self.notes,
        }


def hash_text(value: str | None) -> str:
    if not value:
        return ""
    from src.utils import sha256_bytes
    return sha256_bytes(value.encode("utf-8"))


def _timezone(settings: Settings) -> ZoneInfo:
    name = str(settings.get("events.default_timezone", "Asia/Shanghai"))
    try:
        return ZoneInfo(name)
    except Exception as exc:  # noqa: BLE001
        raise PreflightError([f"配置的时区不可用：{name}（{exc}）"]) from exc


def _resolve_path(value: str, root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path)


def _safe_inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _probe_image(path: Path) -> tuple[str, int, int, int]:
    try:
        with Image.open(path) as img:
            fmt = (img.format or "").upper()
            img.verify()
        with Image.open(path) as img:
            width, height = img.size
        return fmt, width, height, path.stat().st_size
    except Exception as exc:  # noqa: BLE001
        raise PreflightError([f"截图损坏或无法解码：{path}（{exc}）"]) from exc


def _read_text(path: Path | None) -> str | None:
    if path is None:
        return None
    if not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def _ocr_text(path: Path | None) -> str | None:
    raw = _read_text(path)
    if raw is None:
        return None
    try:
        text = OCREngine.extract_complete_text(raw).strip()
    except Exception:  # noqa: BLE001 - OCR Markdown 不完整时退回全文
        text = ""
    if not text:
        match = re.search(
            r"##\s*Complete OCR Text\s*\n+(.*?)(?:\n+##\s+|\Z)", raw, re.S
        )
        if match:
            text = match.group(1).strip()
    if not text:
        text = raw.split("<!--")[0].strip()
    return text or None


def _description_text(path: Path | None) -> str | None:
    raw = _read_text(path)
    if raw is None:
        return None
    text = raw.split("<!--")[0].strip()
    return text or None


def order_key(capture_utc: str, source_key: str, name: str | None = None) -> str:
    """固定排序键：UTC 时间 → 原始文件名（去数字重名后缀）→ 无后缀在前 → 后缀数值 → source_key。"""
    stem = Path(name or source_key).stem
    match = re.match(r"^(.*?)(?:_(\d+))?$", stem)
    base = (match.group(1) if match else stem) or stem
    suffix = int(match.group(2)) if match and match.group(2) is not None else -1
    return f"{capture_utc}|{base}|{0 if suffix < 0 else 1}|{suffix if suffix >= 0 else 0:09d}|{source_key}"


def _parse_capture(value: str, default_tz: ZoneInfo) -> tuple[str, str, str, str]:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("缺少 capture_time")
    text = value.strip()
    try:
        stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"非法采集时间：{text}") from exc
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=default_tz)
        source = "default_timezone"
    else:
        source = "explicit"
    utc = stamp.astimezone(timezone.utc)
    return stamp.isoformat(), utc.isoformat(), source, str(stamp.tzinfo)


def load_manifest(
    settings: Settings,
    manifest_path: Path,
    *,
    input_root: Path | None = None,
    batch_id: str | None = None,
) -> PreparedBatch:
    manifest_path = Path(manifest_path).resolve()
    if not manifest_path.is_file():
        raise PreflightError([f"输入清单不存在：{manifest_path}"])
    root = (input_root or manifest_path.parent).resolve()
    default_tz = _timezone(settings)
    warnings: list[str] = []
    problems: list[str] = []
    rows: list[PreparedFrame] = []
    raw_rows: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for line_no, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f"清单第 {line_no} 行不是合法 JSON：{exc}")
            continue
        if not isinstance(raw, dict):
            problems.append(f"清单第 {line_no} 行必须是对象")
            continue
        raw_rows.append(raw)
        source_key = str(raw.get("source_key") or "").strip()
        if not source_key:
            problems.append(f"清单第 {line_no} 行缺少 source_key")
            continue
        if source_key in seen:
            problems.append(f"source_key 重复：{source_key}（第 {seen[source_key]} 与 {line_no} 行）")
            continue
        seen[source_key] = line_no
        try:
            capture_original, capture_utc, capture_source, tz_name = _parse_capture(
                str(raw.get("capture_time") or ""), default_tz
            )
        except ValueError as exc:
            problems.append(f"{source_key}：{exc}")
            continue
        image_field = str(raw.get("image") or "").strip()
        if not image_field:
            problems.append(f"{source_key}：缺少 image")
            continue
        image_path = _resolve_path(image_field, root)
        if input_root is not None and not _safe_inside(image_path, root):
            problems.append(f"{source_key}：图片路径越界：{image_field}")
            continue
        if not image_path.is_file():
            problems.append(f"{source_key}：图片不存在：{image_path}")
            continue
        try:
            fmt, width, height, size_bytes = _probe_image(image_path)
        except PreflightError as exc:
            problems.extend(exc.problems)
            continue
        suffix = image_path.suffix.lower() or ".jpg"
        if suffix not in SUPPORTED_IMAGE_SUFFIXES:
            problems.append(f"{source_key}：不支持的图片格式：{suffix}")
            continue
        media_type = MEDIA_TYPES.get(fmt, "application/octet-stream")
        sha = sha256_file(image_path)
        ocr_field = str(raw.get("ocr") or "").strip()
        desc_field = str(raw.get("description") or "").strip()
        ocr_path = _resolve_path(ocr_field, root) if ocr_field else None
        desc_path = _resolve_path(desc_field, root) if desc_field else None
        if input_root is not None:
            for label, candidate in (("ocr", ocr_path), ("description", desc_path)):
                if candidate is not None and not _safe_inside(candidate, root):
                    problems.append(f"{source_key}：{label} 路径越界")
        ocr_text = _ocr_text(ocr_path)
        desc_text = _description_text(desc_path)
        missing: list[str] = []
        if ocr_text is None:
            missing.append("ocr")
        if desc_text is None:
            missing.append("description")
        if missing:
            warnings.append(f"{source_key} 缺少 {','.join(missing)}，继续处理并记录缺失项")
        prepared = PreparedFrame(
            source_key=source_key,
            capture_original=capture_original,
            capture_utc=capture_utc,
            capture_source=capture_source,
            image_path=image_path,
            image_field=image_field,
            ocr_path=ocr_path,
            ocr_ref=ocr_field,
            ocr_text=ocr_text,
            description_path=desc_path,
            description_ref=desc_field,
            description_text=desc_text,
            sha256=sha,
            media_type=media_type,
            suffix=suffix,
            size_bytes=size_bytes,
            width=width,
            height=height,
            missing_fields=missing,
            input_metadata={"timezone": tz_name,
                            "device_state": normalize_device_state(raw.get("device_state"))},
            frame_id=str(raw.get("frame_id") or "").strip(),
        )
        prepared.order_key = order_key(capture_utc, source_key, image_path.name)
        prepared.input_hash = prepared.compute_hash()
        prepared.input_metadata = prepared.run_frame_metadata()
        rows.append(prepared)
    if problems:
        raise PreflightError(problems)
    if not rows:
        raise PreflightError(["输入清单没有有效截图"])
    rows.sort(key=lambda row: (row.capture_utc, row.order_key))
    manifest_hash = hash_json([
        {k: v for k, v in raw.items()}
        for raw in sorted(raw_rows, key=lambda r: str(r.get("source_key") or ""))
    ])
    manifest_json = canonical_json(raw_rows)
    batch = batch_id or f"batch-{manifest_hash[:16]}"
    return PreparedBatch(
        rows=rows,
        manifest_hash=manifest_hash,
        manifest_json=manifest_json,
        batch_id=batch,
        input_root=root,
        manifest_path=manifest_path,
        warnings=warnings,
    )


def load_directory(
    settings: Settings,
    image_root: Path,
    *,
    ocr_root: Path | None = None,
    description_root: Path | None = None,
    recursive: bool = True,
    batch_id: str | None = None,
) -> PreparedBatch:
    image_root = Path(image_root).resolve()
    if not image_root.is_dir():
        raise PreflightError([f"输入目录不存在：{image_root}"])
    default_tz = _timezone(settings)
    ocr_root = Path(ocr_root or settings.path("paths.ocr_result", "data/ocr_result")).resolve()
    description_root = Path(description_root or settings.path("paths.vlm_result", "data/vlm_result")).resolve()
    records = scan_images(image_root, recursive=recursive)
    rows: list[PreparedFrame] = []
    warnings: list[str] = []
    problems: list[str] = []
    raw_rows: list[dict[str, Any]] = []
    for record in records:
        if not record.readable:
            problems.append(f"截图损坏或无法解码：{record.path}（{record.error}）")
            continue
        stamp = parse_capture_time(record.name)
        if stamp == "未提供":
            problems.append(f"无法从文件名确定采集时间：{record.path}")
            continue
        try:
            capture_original, capture_utc, capture_source, tz_name = _parse_capture(
                stamp, default_tz
            )
        except ValueError as exc:
            problems.append(f"{record.rel_path}：{exc}")
            continue
        rel = Path(record.rel_path)
        ocr_path = ocr_root / rel.with_suffix(".md")
        desc_path = description_root / rel.with_suffix(".md")
        ocr_text = _ocr_text(ocr_path)
        desc_text = _description_text(desc_path)
        missing = []
        if ocr_text is None:
            missing.append("ocr")
        if desc_text is None:
            missing.append("description")
        if missing:
            warnings.append(f"{record.rel_path} 缺少 {','.join(missing)}，继续处理并记录缺失项")
        sha = record.sha256 or sha256_file(record.path)
        media_type = MEDIA_TYPES.get((record.image_format or "").upper(), "application/octet-stream")
        prepared = PreparedFrame(
            source_key=record.rel_path,
            capture_original=capture_original,
            capture_utc=capture_utc,
            capture_source=f"filename_{capture_source}",
            image_path=record.path,
            image_field=record.rel_path,
            ocr_path=ocr_path if ocr_path.is_file() else None,
            ocr_ref=ocr_path.relative_to(ocr_root).as_posix() if ocr_path.is_file() else "",
            ocr_text=ocr_text,
            description_path=desc_path if desc_path.is_file() else None,
            description_ref=desc_path.relative_to(description_root).as_posix() if desc_path.is_file() else "",
            description_text=desc_text,
            sha256=sha,
            media_type=media_type,
            suffix=record.suffix,
            size_bytes=record.size_bytes,
            width=record.width or 0,
            height=record.height or 0,
            missing_fields=missing,
            input_metadata={"timezone": tz_name},
        )
        prepared.order_key = order_key(capture_utc, record.rel_path, record.name)
        prepared.input_hash = prepared.compute_hash()
        prepared.input_metadata = prepared.run_frame_metadata()
        rows.append(prepared)
        raw_rows.append({
            "source_key": record.rel_path,
            "capture_time": capture_original,
            "image": record.rel_path,
            "ocr": prepared.ocr_ref,
            "description": prepared.description_ref,
        })
    if problems:
        raise PreflightError(problems)
    if not rows:
        raise PreflightError(["输入目录没有有效截图"])
    rows.sort(key=lambda row: (row.capture_utc, row.order_key))
    manifest_hash = hash_json(raw_rows)
    return PreparedBatch(
        rows=rows,
        manifest_hash=manifest_hash,
        manifest_json=canonical_json(raw_rows),
        batch_id=batch_id or f"batch-{manifest_hash[:16]}",
        input_root=image_root,
        manifest_path=None,
        warnings=warnings,
    )


def _evidence_path(store: EventStore, sha: str, suffix: str) -> Path:
    return store.evidence_root / "sha256" / sha[:2] / f"{sha}{suffix}"


def _publish_evidence(store: EventStore, row: PreparedFrame) -> tuple[Path, int]:
    """把原图复制到内容哈希证据池；已有文件必须内容一致。"""
    existing = store.query_one("SELECT * FROM blobs WHERE sha256 = ?", (row.sha256,))
    if existing is not None:
        path = Path(existing["evidence_path"])
        if not path.is_file() or sha256_file(path) != row.sha256:
            raise PreflightError([f"证据池文件损坏或缺失：{path}"])
        return path, int(existing["size_bytes"])
    target = _evidence_path(store, row.sha256, row.suffix)
    ensure_dir(target.parent)
    if target.is_file():
        if sha256_file(target) != row.sha256:
            raise PreflightError([f"证据池已有同名文件内容不符：{target}"])
        return target, target.stat().st_size
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as handle, open(row.image_path, "rb") as source:
            shutil.copyfileobj(source, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if sha256_file(tmp_name) != row.sha256:
            raise PreflightError([f"证据复制后哈希不符：{row.image_path}"])
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target, target.stat().st_size


def _latest_run_frame(store: EventStore, stream_id: str, frame_id: str) -> Any:
    return store.query_one(
        "SELECT rf.*, r.created_at AS run_created FROM run_frames rf"
        " JOIN runs r ON r.run_id = rf.run_id"
        " WHERE rf.stream_id = ? AND rf.frame_id = ?"
        " ORDER BY r.created_at DESC LIMIT 1",
        (stream_id, frame_id),
    )


def _event_containing_or_before(store: EventStore, run_id: str, seq: int) -> Any:
    rows = store.query(
        "SELECT * FROM events WHERE run_id = ? ORDER BY start_seq", (run_id,)
    )
    chosen = None
    for row in rows:
        if int(row["start_seq"]) < seq:
            chosen = row
        else:
            break
    if chosen is None:
        return None
    return chosen


def _recovery_for_position(store: EventStore, run_id: str, seq: int) -> int:
    event = _event_containing_or_before(store, run_id, seq)
    if event is None:
        return 1
    return int(event["start_seq"])


def ingest_batch(
    settings: Settings,
    store: EventStore,
    batch: PreparedBatch,
    *,
    stream_id: str,
    device_id: str,
    semantic_fingerprint: str,
    effective_config: dict[str, Any],
    model_identity: dict[str, Any],
    prompt_hash: str,
    allow_model_change: bool = False,
    rebuild: bool = False,
) -> IngestResult:
    """登记批次和稳定身份，决定追加活动版本或创建新版本。

    证据文件在数据库事务前完成复制与校验；数据库只登记已核验的 blob。
    """
    store.initialize()
    blob_info: dict[str, tuple[Path, int]] = {}
    for row in batch.rows:
        blob_info[row.sha256] = _publish_evidence(store, row)
    notes: list[str] = []
    warnings = list(batch.warnings)
    with store.transaction() as conn:
        stream = store.ensure_stream(conn, stream_id, device_id)
        if stream["status"] == "ended" and not rebuild:
            raise PreflightError([
                f"时间流 {stream_id} 已显式结束，不能追加新采集；请新建时间流或显式 rebuild"
            ])
        active = store.active_run(stream_id)
        existing_frames = {
            row["source_key"]: row
            for row in conn.execute(
                "SELECT * FROM frames WHERE stream_id = ?", (stream_id,)
            )
        }
        # 同一批次重复导入：哈希相同则幂等返回。
        prior_batch = conn.execute(
            "SELECT * FROM batches WHERE batch_id = ?", (batch.batch_id,)
        ).fetchone()
        if prior_batch is not None and not rebuild:
            if prior_batch["manifest_hash"] != batch.manifest_hash:
                raise PreflightError([
                    f"批次 {batch.batch_id} 已用不同清单导入，拒绝覆盖"
                ])
            run_id = prior_batch["run_id"]
            if stream["active_run_id"]:
                run_id = stream["active_run_id"]
            current_hashes = {
                row["source_key"]: row["input_hash"]
                for row in conn.execute(
                    "SELECT f.source_key, rf.input_hash FROM run_frames rf"
                    " JOIN frames f ON f.frame_id = rf.frame_id WHERE rf.run_id = ?",
                    (run_id,),
                )
            }
            unchanged = all(
                current_hashes.get(row.source_key) == row.input_hash
                for row in batch.rows
            )
            if unchanged:
                run = store.get_run(run_id)
                total = conn.execute(
                    "SELECT COUNT(*) AS n FROM run_frames WHERE run_id = ?", (run_id,)
                ).fetchone()["n"]
                return IngestResult(
                    stream_id=stream_id, run_id=run_id, created_run=False,
                    rebuild_reason=str(run["rebuild_reason"]) if run else "",
                    recovery_start_seq=int(run["recovery_start_seq"]) if run else 1,
                    parent_run_id=run["parent_run_id"] if run else None,
                    added_frames=0, total_frames=int(total), batch_id=batch.batch_id,
                    manifest_hash=batch.manifest_hash, warnings=warnings,
                    notes=["批次已导入，未重复登记"],
                )

        # 身份映射与内容变化检测。
        added_frames = 0
        modified = False
        modified_keys: list[str] = []
        latest_by_key: dict[str, Any] = {}
        for row in batch.rows:
            prior_frame = existing_frames.get(row.source_key)
            if prior_frame is not None:
                if row.frame_id and row.frame_id != prior_frame["frame_id"]:
                    raise PreflightError([
                        f"{row.source_key} 已登记为 {prior_frame['frame_id']}，清单给出的 frame_id 不同"
                    ])
                row.frame_id = prior_frame["frame_id"]
                latest = _latest_run_frame(store, stream_id, row.frame_id)
                if latest is not None:
                    latest_by_key[row.source_key] = latest
                    if latest["input_hash"] != row.input_hash:
                        modified = True
                        modified_keys.append(row.source_key)
            else:
                row.frame_id = row.frame_id or new_id("frame")
                # 若清单提供了既有 frame_id，必须同流且同 source_key。
                clash = conn.execute(
                    "SELECT * FROM frames WHERE frame_id = ?", (row.frame_id,)
                ).fetchone()
                if clash is not None:
                    raise PreflightError([
                        f"frame_id {row.frame_id} 已存在且不属于 source_key {row.source_key}"
                    ])
                added_frames += 1

        # 活动版本和输入集合。
        run_frames = []
        checkpoint = None
        if active is not None:
            run_frames = list(conn.execute(
                "SELECT * FROM run_frames WHERE run_id = ? ORDER BY seq", (active["run_id"],)
            ))
            checkpoint = conn.execute(
                "SELECT * FROM checkpoints WHERE run_id = ?", (active["run_id"],)
            ).fetchone()

        latest_keys_by_seq = {row["frame_id"]: row for row in run_frames}
        late = False
        late_keys: list[str] = []
        if run_frames:
            last = run_frames[-1]
            for row in batch.rows:
                if row.frame_id in latest_keys_by_seq:
                    if latest_keys_by_seq[row.frame_id]["input_hash"] != row.input_hash:
                        modified = True
                        if row.source_key not in modified_keys:
                            modified_keys.append(row.source_key)
                    continue
                if (row.capture_utc, row.order_key) < (last["capture_utc"], last["order_key"]):
                    late = True
                    late_keys.append(row.source_key)

        semantic_changed = bool(
            active is not None and active["semantic_fingerprint"] != semantic_fingerprint
        )
        model_changed = False
        if active is not None:
            try:
                prior_model = json.loads(active["model_identity_json"])
            except json.JSONDecodeError:
                prior_model = {}
            prior_name = str(prior_model.get("name") or "")
            prior_digest = str(prior_model.get("digest") or "")
            now_name = str(model_identity.get("name") or "")
            now_digest = str(model_identity.get("digest") or "")
            model_changed = bool(
                prior_name and now_name and
                (prior_name != now_name or (prior_digest and now_digest and prior_digest != now_digest))
            )
        if model_changed and not allow_model_change:
            raise PreflightError([
                "检测到模型名称或身份摘要变化；模型替换需要显式确认。"
                "确认后使用 --allow-model-change 生成新版本，旧版本保留。"
            ])

        # 决定是否创建新版本。
        rebuild_reason = ""
        recovery_start_seq = 1
        if active is None:
            rebuild_reason = "new_stream"
        elif rebuild:
            rebuild_reason = "explicit_rebuild"
            recovery_start_seq = 1
        elif semantic_changed:
            rebuild_reason = "semantic_config_changed"
            recovery_start_seq = 1
        elif model_changed:
            rebuild_reason = "model_changed"
            recovery_start_seq = 1
        elif modified:
            rebuild_reason = "input_modified"
            # 以最早修改位置为基准，包含其前一个已开始事件。
            positions = []
            all_rows = {row["frame_id"]: row for row in run_frames}
            for row in batch.rows:
                if row.frame_id in all_rows and all_rows[row.frame_id]["input_hash"] != row.input_hash:
                    positions.append(int(all_rows[row.frame_id]["seq"]))
            recovery_start_seq = _recovery_for_position(
                store, active["run_id"], min(positions) if positions else 1
            )
        elif late:
            rebuild_reason = "late_frame"
            # 计算迟到帧在合并排序中的位置。
            merged = [(r["capture_utc"], r["order_key"], r["frame_id"]) for r in run_frames]
            incoming = {(r.capture_utc, r.order_key, r.frame_id) for r in batch.rows}
            merged = sorted(set(merged) | incoming)
            positions = [
                index + 1 for index, item in enumerate(merged)
                if item[2] in {r.frame_id for r in batch.rows if r.frame_id not in latest_keys_by_seq}
            ]
            recovery_start_seq = _recovery_for_position(
                store, active["run_id"], min(positions) if positions else 1
            )
        elif int(active["end_requested"]):
            rebuild_reason = "ended_stream_rebuild"
            recovery_start_seq = 1

        create_new = active is None or bool(active and (
            rebuild_reason or active["status"] in ("completed", "superseded")
        ))
        if active is not None and active["status"] == "paused" and not rebuild_reason:
            create_new = False
        if create_new and rebuild_reason == "":
            rebuild_reason = "resume_new_run"

        if active is not None and not create_new:
            run_id = active["run_id"]
            # 追加运行帧：只追加当前版本中没有的新帧，按固定顺序排到末尾。
            max_seq = int(conn.execute(
                "SELECT COALESCE(MAX(seq),0) AS n FROM run_frames WHERE run_id = ?",
                (run_id,),
            ).fetchone()["n"])
            appended = [row for row in batch.rows if row.frame_id not in latest_keys_by_seq]
            appended.sort(key=lambda r: (r.capture_utc, r.order_key))
            for offset, row in enumerate(appended, 1):
                store_row(conn, run_id, stream_id, row, max_seq + offset, blob_info)
            total = max_seq + len(appended)
            conn.execute(
                "INSERT OR REPLACE INTO batches(batch_id, run_id, manifest_hash, manifest_json, imported_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (batch.batch_id, run_id, batch.manifest_hash, batch.manifest_json, utc_now()),
            )
            if appended:
                notes.append(f"追加 {len(appended)} 帧到活动版本 {run_id}")
            result = IngestResult(
                stream_id=stream_id, run_id=run_id, created_run=False,
                rebuild_reason="", recovery_start_seq=int(active["recovery_start_seq"]),
                parent_run_id=active["parent_run_id"], added_frames=len(appended),
                total_frames=int(total), batch_id=batch.batch_id,
                manifest_hash=batch.manifest_hash, warnings=warnings, notes=notes,
            )
            clear_failures = conn.execute(
                "SELECT COUNT(*) AS n FROM failures WHERE run_id = ? AND status = 'open'",
                (run_id,),
            ).fetchone()["n"]
            if clear_failures:
                notes.append("活动版本存在未恢复失败记录；resume 时从失败位置重试")
            return result

        # 创建新版本：合并已有采集和新采集，重新分配 seq。
        parent_run_id = active["run_id"] if active is not None else None
        if recovery_start_seq < 1:
            recovery_start_seq = 1
        rows_by_frame: dict[str, dict[str, Any]] = {}
        for prior in run_frames:
            rows_by_frame[prior["frame_id"]] = {
                "frame_id": prior["frame_id"],
                "stream_id": stream_id,
                "capture_utc": prior["capture_utc"],
                "capture_time": prior["capture_time"],
                "order_key": prior["order_key"],
                "source_path": prior["source_path"],
                "sha256": prior["sha256"],
                "ocr_text": prior["ocr_text"],
                "description_text": prior["description_text"],
                "input_metadata_json": prior["input_metadata_json"],
                "input_hash": prior["input_hash"],
            }
        # 合并该流历史版本中的全部采集身份；只以最新版本内容为准。
        for prior in conn.execute(
            "SELECT rf.* FROM run_frames rf JOIN runs r ON r.run_id = rf.run_id"
            " WHERE rf.stream_id = ? ORDER BY r.created_at DESC, rf.seq DESC",
            (stream_id,),
        ):
            rows_by_frame.setdefault(prior["frame_id"], {
                "frame_id": prior["frame_id"], "stream_id": stream_id,
                "capture_utc": prior["capture_utc"], "capture_time": prior["capture_time"],
                "order_key": prior["order_key"], "source_path": prior["source_path"],
                "sha256": prior["sha256"], "ocr_text": prior["ocr_text"],
                "description_text": prior["description_text"],
                "input_metadata_json": prior["input_metadata_json"],
                "input_hash": prior["input_hash"],
            })
        for row in batch.rows:
            rows_by_frame[row.frame_id] = {
                "frame_id": row.frame_id, "stream_id": stream_id,
                "capture_utc": row.capture_utc, "capture_time": row.capture_original,
                "order_key": row.order_key, "source_path": row.image_field,
                "sha256": row.sha256, "ocr_text": row.ocr_text,
                "description_text": row.description_text,
                "input_metadata_json": canonical_json(row.run_frame_metadata()),
                "input_hash": row.input_hash,
            }
        ordered = sorted(rows_by_frame.values(), key=lambda r: (r["capture_utc"], r["order_key"]))
        end_requested = int(stream["status"] == "ended" or (active and active["end_requested"]) or 0)
        new_run = store.create_run(
            conn,
            stream_id=stream_id,
            parent_run_id=parent_run_id,
            semantic_fingerprint=semantic_fingerprint,
            effective_config=effective_config,
            model_identity=model_identity,
            prompt_hash=prompt_hash,
            recovery_start_seq=recovery_start_seq,
            rebuild_reason=rebuild_reason or "new_run",
            end_requested=end_requested,
        )
        # 新采集身份与证据先登记，再写 run_frames（外键要求）。
        for row in batch.rows:
            path, size = blob_info[row.sha256]
            conn.execute(
                "INSERT OR IGNORE INTO blobs(sha256, evidence_path, size_bytes, media_type, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (row.sha256, str(path), int(size), row.media_type, utc_now()),
            )
            existing_frame = conn.execute(
                "SELECT * FROM frames WHERE frame_id = ?", (row.frame_id,)
            ).fetchone()
            if existing_frame is None:
                conn.execute(
                    "INSERT INTO frames(frame_id, stream_id, source_key, first_capture_time, created_at)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (row.frame_id, stream_id, row.source_key, row.capture_original, utc_now()),
                )
            else:
                conn.execute(
                    "UPDATE frames SET first_capture_time = ? WHERE frame_id = ?",
                    (row.capture_original, row.frame_id),
                )
        for seq, item in enumerate(ordered, 1):
            conn.execute(
                "INSERT INTO run_frames(run_id, frame_id, stream_id, seq, capture_time,"
                " capture_utc, order_key, source_path, sha256, ocr_text, description_text,"
                " input_metadata_json, input_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (new_run, item["frame_id"], stream_id, seq, item["capture_time"],
                 item["capture_utc"], item["order_key"], item["source_path"], item["sha256"],
                 item["ocr_text"], item["description_text"], item["input_metadata_json"],
                 item["input_hash"]),
            )
        store.set_active_run(conn, stream_id, new_run)
        conn.execute(
            "INSERT OR REPLACE INTO batches(batch_id, run_id, manifest_hash, manifest_json, imported_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (batch.batch_id, new_run, batch.manifest_hash, batch.manifest_json, utc_now()),
        )
        if rebuild_reason:
            notes.append(f"创建新版本 {new_run}：{rebuild_reason}，恢复起点 seq={recovery_start_seq}")
        result = IngestResult(
            stream_id=stream_id, run_id=new_run, created_run=True,
            rebuild_reason=rebuild_reason, recovery_start_seq=recovery_start_seq,
            parent_run_id=parent_run_id, added_frames=added_frames,
            total_frames=len(ordered), batch_id=batch.batch_id,
            manifest_hash=batch.manifest_hash, warnings=warnings, notes=notes,
        )
        return result


def store_row(
    conn: Any,
    run_id: str,
    stream_id: str,
    row: PreparedFrame,
    seq: int,
    blob_info: dict[str, tuple[Path, int]],
) -> None:
    path, size = blob_info[row.sha256]
    conn.execute(
        "INSERT OR IGNORE INTO blobs(sha256, evidence_path, size_bytes, media_type, created_at)"
        " VALUES (?, ?, ?, ?, ?)",
        (row.sha256, str(path), int(size), row.media_type, utc_now()),
    )
    existing = conn.execute("SELECT * FROM frames WHERE frame_id = ?", (row.frame_id,)).fetchone()
    if existing is None:
        conn.execute(
            "INSERT INTO frames(frame_id, stream_id, source_key, first_capture_time, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (row.frame_id, stream_id, row.source_key, row.capture_original, utc_now()),
        )
    conn.execute(
        "INSERT INTO run_frames(run_id, frame_id, stream_id, seq, capture_time, capture_utc,"
        " order_key, source_path, sha256, ocr_text, description_text, input_metadata_json,"
        " input_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (run_id, row.frame_id, stream_id, seq, row.capture_original, row.capture_utc,
         row.order_key, row.image_field, row.sha256, row.ocr_text, row.description_text,
         canonical_json(row.run_frame_metadata()), row.input_hash),
    )


# 新版本创建时需要先登记新的采集身份；放在事务内完成。
def register_identities(
    store: EventStore,
    conn: Any,
    stream_id: str,
    rows: Iterable[PreparedFrame],
) -> None:
    for row in rows:
        existing = conn.execute(
            "SELECT * FROM frames WHERE frame_id = ?", (row.frame_id,)
        ).fetchone()
        if existing is None:
            conn.execute(
                "INSERT INTO frames(frame_id, stream_id, source_key, first_capture_time, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (row.frame_id, stream_id, row.source_key, row.capture_original, utc_now()),
            )
