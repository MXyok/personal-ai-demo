"""Persistent, single-worker receipt and understanding of live screenshots."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import re
import sqlite3
import tempfile
import threading
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from memory_core.device_state import normalize_device_state
from retrieval.config import RetrievalConfig
from src.ocr_engine import OCREngine
from src.scanner import ImageRecord
from src.vlm_engine import VLMEngine
from tools.ssim import score_image

LOGGER = logging.getLogger(__name__)
FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}
TERMINAL = {"ingested", "failed", "filtered_lock", "filtered_duplicate"}
FILENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,123}\.(?:jpg|jpeg|png)", re.I)
SCHEMA = """
CREATE TABLE IF NOT EXISTS live_frames(
    ingest_id TEXT PRIMARY KEY, source_key TEXT NOT NULL UNIQUE, filename TEXT NOT NULL,
    sha256 TEXT NOT NULL, captured_at TEXT NOT NULL, received_at TEXT NOT NULL, updated_at TEXT NOT NULL,
    image_rel_path TEXT NOT NULL, ocr_rel_path TEXT NOT NULL DEFAULT '',
    desc_rel_path TEXT NOT NULL DEFAULT '', manifest_name TEXT NOT NULL DEFAULT '',
    device_state_json TEXT NOT NULL, stage TEXT NOT NULL, ocr_ms INTEGER NOT NULL DEFAULT 0,
    vlm_ms INTEGER NOT NULL DEFAULT 0, total_ms INTEGER NOT NULL DEFAULT 0,
    error TEXT NOT NULL DEFAULT '', vlm_excerpt TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS live_queue ON live_frames(stage,captured_at,ingest_id);
CREATE INDEX IF NOT EXISTS live_sha ON live_frames(sha256);
"""


class LiveInputError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def capture_time(value: str | None) -> str:
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00")) if value else datetime.now(timezone.utc)
        if stamp.utcoffset() is None:
            raise ValueError
        return stamp.astimezone(timezone.utc).isoformat(timespec="microseconds")
    except (ValueError, OverflowError) as exc:
        raise LiveInputError("采集时间必须使用带时区的 ISO 8601") from exc


def atomic_write(target: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(prefix=".tmp_", suffix=target.suffix,
                                     dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


class LiveIngestService:
    def __init__(self, config: RetrievalConfig, *, wake: threading.Event | None = None,
                 ocr=None, vlm=None, lock_check=None):
        settings = self.settings = config.raw
        self.input_root = settings.path("layered.formal_watch.input_root", "data/live_capture/live_input").resolve()
        self.manifests = settings.path("layered.formal_watch.manifest_dir", "data/live_capture/manifests").resolve()
        self.incoming = settings.path("layered.live_ingest.incoming_dir", "data/live_capture/incoming").resolve()
        if len({self.input_root, self.manifests, self.incoming}) != 3:
            raise ValueError("实时截图、待处理目录和清单目录必须分开")
        self.device_id = str(settings.get("layered.formal_watch.device_id") or config.default_device_id or "live-default")
        identity = json.dumps([str(config.source_db.resolve()),
                               settings.get("layered.formal_watch.stream_id"), self.device_id])
        scope = "live-" + hashlib.sha256(identity.encode()).hexdigest()[:24]
        base = settings.path("layered.data_dir", "data/layered") / scope
        self.db = base / "live_ingest.sqlite3"
        for directory in (base, self.input_root, self.manifests, self.incoming):
            directory.mkdir(parents=True, exist_ok=True)
        for directory in ("images", "ocr", "vlm"):
            self.file(directory).mkdir(exist_ok=True)
        self.max_bytes = min(20, max(1, int(settings.get("layered.live_ingest.max_upload_mb", 20)))) * 1024**2
        self.wait_seconds = min(60, max(0, float(settings.get("layered.live_ingest.sync_wait_timeout_seconds", 0))))
        self.poll_seconds = max(0.1, float(settings.get("layered.live_ingest.poll_seconds", 1)))
        self.wake = wake or threading.Event()
        self.ready = threading.Event()
        self.ocr = ocr
        self.vlm = vlm
        self.lock_check = lock_check or self._is_lock
        self._stable: dict[Path, tuple[int, int, int]] = {}
        self._processing = threading.Lock()
        self.on_processed = None
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def file(self, relative: str) -> Path:
        path = (self.input_root / relative).resolve()
        if not path.is_relative_to(self.input_root):
            raise LiveInputError("文件路径超出实时输入目录")
        return path

    def receive(self, filename: str, content: bytes, *, captured_at: str | None = None,
                device_id: str | None = None, device_state=None) -> dict:
        if not FILENAME.fullmatch(filename) or ".." in filename:
            raise LiveInputError("只接受安全文件名及 PNG/JPEG 扩展名")
        if not content:
            raise LiveInputError("截图内容为空")
        if len(content) > self.max_bytes:
            raise LiveInputError("截图超过上传大小限制", 413)
        if device_id and device_id != self.device_id:
            raise LiveInputError("截图设备与服务配置不符", 409)
        suffix = Path(filename).suffix.lower()
        try:
            with Image.open(io.BytesIO(content)) as image:
                if image.format != FORMATS[suffix] or image.width * image.height > 40_000_000:
                    raise ValueError
                image.verify()
            with Image.open(io.BytesIO(content)) as image:
                image.load()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            raise LiveInputError("截图格式与扩展名不符或图片已损坏", 415) from exc
        at = capture_time(captured_at)
        sha = hashlib.sha256(content).hexdigest()
        ingest_id = hashlib.sha256(json.dumps([self.device_id, filename, at, sha]).encode()).hexdigest()[:32]
        key = "live-" + ingest_id
        relative = f"images/{key}{suffix}"
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            previous = conn.execute("SELECT * FROM live_frames WHERE ingest_id=?", (ingest_id,)).fetchone()
            if previous is not None:
                return self.public(previous)
            duplicate = self.settings.get("layered.live_ingest.dedupe_sha256", True) is True and conn.execute(
                "SELECT 1 FROM live_frames WHERE sha256=? AND stage NOT IN ('failed','filtered_duplicate')",
                (sha,),
            ).fetchone()
            stamp = utc_now()
            atomic_write(self.file(relative), content)
            conn.execute(
                "INSERT INTO live_frames(ingest_id,source_key,filename,sha256,captured_at,received_at,"
                "updated_at,image_rel_path,device_state_json,stage) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (ingest_id, key, filename, sha, at, stamp, stamp, relative,
                 json.dumps(normalize_device_state(device_state), ensure_ascii=False),
                 "filtered_duplicate" if duplicate else "received"),
            )
        self.ready.set()
        return self.get(ingest_id)

    def poll_incoming(self) -> int:
        received = 0
        current = {}
        for path in sorted(self.incoming.iterdir()):
            if path.name.startswith(".") or path.is_symlink() or not path.is_file() or not FILENAME.fullmatch(path.name):
                continue
            try:
                stat = path.stat()
                size, modified = stat.st_size, stat.st_mtime_ns
                previous = self._stable.get(path)
                count = previous[2] + 1 if previous and previous[:2] == (size, modified) else 0
                current[path] = (size, modified, count)
                if count < 2:
                    continue
                with path.open("rb") as stream:
                    content = stream.read(self.max_bytes + 1)
                final = path.stat()
                if (final.st_size, final.st_mtime_ns) != (size, modified):
                    continue
                at = datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()
                self.receive(path.name, content, captured_at=at)
                final = path.stat()
                if (final.st_size, final.st_mtime_ns) == (size, modified):
                    path.unlink()
                received += 1
            except LiveInputError as exc:
                LOGGER.warning("忽略无效实时截图 (%s)", exc.status)
                quarantine = self.incoming / ".rejected"
                quarantine.mkdir(exist_ok=True)
                if not quarantine.is_symlink():
                    path.replace(quarantine / path.name)
            except OSError as exc:
                LOGGER.warning("实时截图目录读取失败 (%s)", type(exc).__name__)
        self._stable = current
        return received

    def _is_lock(self, path: Path) -> bool:
        reference = self.settings.path("filter.reference")
        if not reference.is_file():
            return False
        options = self.settings.section("filter")
        score = score_image(reference, path, scale=float(options.get("scale", 0.5)),
                            color=bool(options.get("color", False)),
                            window=int(options.get("window", 11)), sigma=float(options.get("sigma", 1.5)))
        return score >= float(options.get("threshold", 0.48))

    def _update(self, ingest_id: str, stage: str, **fields) -> None:
        values = {"stage": stage, "updated_at": utc_now(), **fields}
        columns = ",".join(f"{key}=?" for key in values)
        with closing(self._connect()) as conn, conn:
            conn.execute(f"UPDATE live_frames SET {columns} WHERE ingest_id=?", (*values.values(), ingest_id))

    def step(self) -> bool:
        with self._processing:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT * FROM live_frames WHERE stage IN ('received','ocr_done','vlm_done') "
                    "ORDER BY captured_at,ingest_id LIMIT 1"
                ).fetchone()
            if row is None:
                return False
            try:
                self._process(dict(row))
            except (Exception, SystemExit) as exc:
                self._update(row["ingest_id"], "failed", error=f"处理失败 ({type(exc).__name__})")
            return True

    def _process(self, row: dict) -> None:
        image_path = self.file(row["image_rel_path"])
        ingest_id, key = row["ingest_id"], row["source_key"]
        if row["stage"] == "received" and (json.loads(row["device_state_json"]).get("locked") is True
                or (self.settings.get("layered.live_ingest.filter_lockscreen", True) is True
                    and self.lock_check(image_path))):
            self._update(ingest_id, "filtered_lock")
            return
        with Image.open(image_path) as image:
            record = ImageRecord(image_path, row["image_rel_path"], row["filename"], image_path.suffix,
                                 image_path.stat().st_size, image_path.stat().st_mtime,
                                 image.width, image.height, image.format, row["sha256"])
        ocr_rel, desc_rel = f"ocr/{key}.md", f"vlm/{key}.txt"
        ocr_ms, vlm_ms = row["ocr_ms"], row["vlm_ms"]
        if row["stage"] == "received":
            started = time.perf_counter()
            if self.ocr is None:
                self.ocr = OCREngine(self.settings)
            result = self.ocr.extract(record)
            markdown = self.ocr.render_markdown(record, result)
            atomic_write(self.file(ocr_rel), markdown.encode("utf-8"))
            ocr_ms = round((time.perf_counter() - started) * 1000)
            self._update(ingest_id, "ocr_done", ocr_rel_path=ocr_rel, ocr_ms=ocr_ms)
        if row["stage"] != "vlm_done":
            started = time.perf_counter()
            if self.vlm is None:
                self.vlm = VLMEngine(self.settings)
            markdown = self.file(ocr_rel).read_text(encoding="utf-8")
            result = self.vlm.analyze(record, OCREngine.extract_complete_text(markdown) or markdown,
                                      capture_time=row["captured_at"])
            description = self.vlm.render(record, result, ocr_rel)
            if not result.text.strip():
                raise ValueError("空的 VLM 描述")
            atomic_write(self.file(desc_rel), description.encode("utf-8"))
            vlm_ms = round((time.perf_counter() - started) * 1000)
            self._update(ingest_id, "vlm_done", desc_rel_path=desc_rel, vlm_ms=vlm_ms,
                         total_ms=ocr_ms + vlm_ms, vlm_excerpt=result.text.strip()[:400])
        manifest = row["captured_at"].replace(":", "").replace("+", "_") + f"_{ingest_id}.jsonl"
        item = {"source_key": key, "capture_time": row["captured_at"], "image": row["image_rel_path"],
                "ocr": ocr_rel, "description": desc_rel, "device_state": json.loads(row["device_state_json"])}
        atomic_write(self.manifests / manifest, (json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8"))
        self._update(ingest_id, "manifest_written", manifest_name=manifest)
        self.wake.set()
        if self.on_processed is not None:
            self.on_processed()

    def run(self, stop: threading.Event) -> None:
        next_poll = 0.0
        while not stop.is_set():
            self.ready.clear()
            try:
                if time.monotonic() >= next_poll:
                    self.poll_incoming()
                    next_poll = time.monotonic() + self.poll_seconds
                if self.step():
                    continue
            except Exception as exc:
                LOGGER.warning("实时摄取后台操作失败 (%s)", type(exc).__name__)
            self.ready.wait(self.poll_seconds)

    def reject_manifest(self, name: str) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("UPDATE live_frames SET stage='failed',error=?,updated_at=? "
                         "WHERE manifest_name=? AND stage='manifest_written'",
                         ("清单未通过正式事件预检", utc_now(), name))

    def reconcile(self, microbatch) -> None:
        with closing(self._connect()) as conn:
            received = dict(conn.execute(
                "SELECT source_key,received_at FROM live_frames WHERE stage='manifest_written'"
            ))
        keys = list(received)
        if not keys:
            return
        ingested = microbatch.processed_keys(keys)
        now = datetime.now(timezone.utc)
        with closing(self._connect()) as conn, conn:
            conn.executemany("UPDATE live_frames SET stage='ingested',updated_at=?,total_ms=? WHERE source_key=? "
                             "AND stage='manifest_written'",
                             ((now.isoformat(), max(0, round((now - datetime.fromisoformat(received[key])).total_seconds() * 1000)),
                               key) for key in ingested))

    @staticmethod
    def public(row: sqlite3.Row) -> dict:
        result = {key: row[key] for key in ("ingest_id", "source_key", "captured_at", "received_at", "stage", "ocr_ms",
                                           "vlm_ms", "total_ms", "vlm_excerpt", "error")}
        result["image_url"] = "/api/live/screenshots/" + row["ingest_id"]
        return result

    def get(self, ingest_id: str) -> dict | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM live_frames WHERE ingest_id=?", (ingest_id,)).fetchone()
            return self.public(row) if row else None

    def frames(self, limit: int) -> list[dict]:
        with closing(self._connect()) as conn:
            return [self.public(row) for row in conn.execute(
                "SELECT * FROM live_frames ORDER BY received_at DESC,ingest_id DESC LIMIT ?", (limit,)
            )]

    def stage_counts(self) -> dict[str, int]:
        with closing(self._connect()) as conn:
            return {row["stage"]: row["n"] for row in conn.execute(
                "SELECT stage, COUNT(*) AS n FROM live_frames GROUP BY stage"
            )}

    def screenshot(self, ingest_id: str) -> Path | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT image_rel_path FROM live_frames WHERE ingest_id=?", (ingest_id,)).fetchone()
        if row:
            path = self.file(row["image_rel_path"])
            return path if path.is_file() else None
        return None


def main() -> None:
    from memory_core.service import LayeredMemory

    parser = argparse.ArgumentParser(description="处理实时截图目录及已创建的摄取队列")
    parser.add_argument("--config")
    args = parser.parse_args()
    memory = LayeredMemory(args.config)
    if memory.live is None:
        parser.error("请开启 layered.live_ingest.enabled")
    stop = threading.Event()
    watcher = threading.Thread(target=memory.watch, args=(stop,), daemon=True)
    watcher.start()
    try:
        memory.live.run(stop)
    except KeyboardInterrupt:
        stop.set()
        memory.wake_event.set()
        watcher.join(timeout=2)


if __name__ == "__main__":
    main()
