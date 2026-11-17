"""截图接入：扫描归档、解析时间、去重、登记处理状态。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterable

from episodic_memory.config import EpisodicConfig
from episodic_memory.storage import Repository
from episodic_memory.util import iso_at, now_iso, parse_iso, to_epoch
from src.scanner import scan_images
from src.utils import parse_capture_time

LOGGER = logging.getLogger("episodic.ingestion")

STATUS_PENDING = "PENDING"
STATUS_PROCESSING = "PROCESSING"
STATUS_COMPLETED = "COMPLETED"
STATUS_FAILED = "FAILED"


def _screenshot_id(sha256: str) -> str:
    return f"s-{sha256[:16]}"


class ScreenshotIngestor:
    """把已有截图归档接入 episodic 库。"""

    def __init__(self, repo: Repository, config: EpisodicConfig) -> None:
        self.repo = repo
        self.config = config
        self.tz = config.tz

    # ------------------------------------------------------------------ 扫描
    def scan(self) -> list[Any]:
        root = self.config.screenshots_root
        if not root.is_dir():
            raise SystemExit(f"截图目录不存在：{root}")
        return scan_images(root, recursive=True)

    def ingest(self, *, limit: int = 0, since: str | None = None,
               manifest: str | Path | None = None,
               understanding: Any | None = None,
               progress: Any | None = None) -> dict[str, Any]:
        """登记截图；已有 VLM/OCR 结果时直接生成基础理解。

        ``limit`` 为本次最多新增的截图数；``since`` 为 ISO 时间下界。
        """
        stats = {"scanned": 0, "inserted": 0, "duplicate": 0, "skipped": 0,
                 "completed": 0, "pending": 0, "failed": 0}
        if manifest:
            records = list(self._read_manifest(manifest))
        else:
            records = list(self._scan_records(since=since))
        stats["scanned"] = len(records)
        batch = 0
        try:
            for record in records:
                if limit and stats["inserted"] >= limit:
                    break
                existing = self.repo.find_by_sha(record["sha256"])
                if existing is not None:
                    stats["duplicate"] += 1
                    continue
                record["status"] = STATUS_PENDING
                self.repo.upsert_screenshot(record, commit=False)
                stats["inserted"] += 1
                if understanding is not None:
                    result = understanding.ensure(record["screenshot_id"],
                                                  allow_vision=False, commit=False)
                    if result is not None:
                        stats["completed"] += 1
                    else:
                        stats["pending"] += 1
                else:
                    stats["pending"] += 1
                batch += 1
                if batch >= 200:
                    self.repo.conn.commit()
                    batch = 0
                    if progress:
                        progress(stats)
        finally:
            self.repo.conn.commit()
        LOGGER.info("接入完成：%s", stats)
        return stats

    # ------------------------------------------------------------------ 来源
    def _scan_records(self, *, since: str | None) -> Iterable[dict[str, Any]]:
        since_epoch = to_epoch(since) if since else None
        for record in self.scan():
            captured = parse_capture_time(record.name)
            if captured == "未提供":
                LOGGER.warning("无法解析采集时间，跳过：%s", record.rel_path)
                continue
            epoch = to_epoch(captured)
            if since_epoch is not None and epoch < since_epoch:
                continue
            yield {
                "screenshot_id": _screenshot_id(record.sha256),
                "sha256": record.sha256,
                "image_path": str(record.path),
                "rel_path": record.rel_path,
                "captured_at": iso_at(epoch, self.tz),
                "captured_epoch": epoch,
                "device_id": str(self.config.get("device_id") or ""),
                "source": "archive",
            }

    def _read_manifest(self, path: str | Path) -> Iterable[dict[str, Any]]:
        root = self.config.screenshots_root
        target = Path(path)
        if not target.is_file():
            raise SystemExit(f"清单不存在：{target}")
        for line_no, line in enumerate(target.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            item = json.loads(line)
            image = Path(item.get("image_path") or "")
            if not image.is_absolute():
                image = root / image
            if not image.is_file():
                LOGGER.warning("清单第 %d 行图片不存在，跳过：%s", line_no, image)
                continue
            stamp = item.get("timestamp")
            if not stamp:
                stamp = parse_capture_time(image.name)
            if not stamp or stamp == "未提供":
                LOGGER.warning("清单第 %d 行缺少时间，跳过", line_no)
                continue
            epoch = to_epoch(stamp)
            sha256 = str(item.get("sha256") or "")
            if not sha256:
                from src.utils import sha256_file
                sha256 = sha256_file(image)
            yield {
                "screenshot_id": str(item.get("screenshot_id") or _screenshot_id(sha256)),
                "sha256": sha256,
                "image_path": str(image),
                "rel_path": image.relative_to(root).as_posix() if image.is_relative_to(root) else image.name,
                "captured_at": iso_at(epoch, self.tz),
                "captured_epoch": epoch,
                "device_id": str(item.get("device_id") or self.config.get("device_id") or ""),
                "source": "manifest",
            }

    # ------------------------------------------------------------------ 状态
    def mark(self, screenshot_id: str, status: str, error: str = "") -> None:
        self.repo.set_status(screenshot_id, status, error)

    def pending(self, limit: int = 0) -> list[dict[str, Any]]:
        return self.repo.iter_screenshots(limit=limit, status=STATUS_PENDING,
                                          with_understanding=False)

    def counts(self) -> dict[str, int]:
        rows = self.repo.conn.execute(
            "SELECT status, COUNT(*) FROM screenshots GROUP BY status"
        ).fetchall()
        return {row[0]: row[1] for row in rows}


__all__ = [
    "ScreenshotIngestor", "STATUS_COMPLETED", "STATUS_FAILED", "STATUS_PENDING",
    "STATUS_PROCESSING",
]
