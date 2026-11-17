"""断点续跑：维护 processing_manifest.jsonl 状态记录。

每张图片一条（同一图片多次更新时以最后一行为准）：

* 图片相对路径 + 文件哈希（sha256）+ 大小 + 修改时间；
* OCR 状态（pending / ok / failed / skipped）、时间、错误信息、结果文件；
* VLM 状态、时间、错误信息、结果文件；
* 结果指纹（用于判断“原图或 OCR 结果是否变化”）。

写入方式为追加一行 JSON 并 fsync，单行写入失败不会破坏整个文件；读取时忽略
损坏行。阶段结束后调用 :meth:`Manifest.compact` 压缩为每图片一行。
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from .utils import atomic_write_text, ensure_dir, now_iso

STATUS_PENDING = "pending"
STATUS_OK = "ok"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"


@dataclass
class FileEntry:
    """单张图片的处理状态。"""

    rel_path: str
    sha256: str = ""
    size: int = 0
    mtime: float = 0.0

    ocr_status: str = STATUS_PENDING
    ocr_at: str = ""
    ocr_error: str = ""
    ocr_file: str = ""
    ocr_fingerprint: str = ""
    ocr_attempts: int = 0
    ocr_elapsed: float = 0.0

    vlm_status: str = STATUS_PENDING
    vlm_at: str = ""
    vlm_error: str = ""
    vlm_file: str = ""
    vlm_fingerprint: str = ""
    vlm_input_fingerprint: str = ""
    vlm_attempts: int = 0
    vlm_elapsed: float = 0.0

    updated: str = ""

    def touch(self) -> None:
        self.updated = now_iso()

    def to_json(self) -> str:
        payload = asdict(self)
        payload["updated"] = payload.get("updated") or now_iso()
        return json.dumps(payload, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict) -> "FileEntry":
        known = {key: data[key] for key in cls.__dataclass_fields__ if key in data}
        return cls(**known)


class Manifest:
    """processing_manifest.jsonl 的读写封装。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._entries: dict[str, FileEntry] = {}
        self._dirty: list[FileEntry] = []

    # ------------------------------------------------------------------ 读取
    def load(self) -> "Manifest":
        self._entries = {}
        if not self.path.is_file():
            return self
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue  # 中断时可能留下半行，忽略
                rel_path = data.get("rel_path")
                if not rel_path:
                    continue
                self._entries[rel_path] = FileEntry.from_dict(data)
        return self

    def get(self, rel_path: str) -> FileEntry | None:
        return self._entries.get(rel_path)

    def get_or_create(self, rel_path: str) -> FileEntry:
        entry = self._entries.get(rel_path)
        if entry is None:
            entry = FileEntry(rel_path=rel_path)
            self._entries[rel_path] = entry
        return entry

    @property
    def entries(self) -> dict[str, FileEntry]:
        return self._entries

    # ------------------------------------------------------------------ 写入
    def save(self, entry: FileEntry) -> None:
        entry.touch()
        self._entries[entry.rel_path] = entry
        ensure_dir(self.path.parent)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(entry.to_json() + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def compact(self) -> None:
        """把追加式日志压缩为每图片一行，原子替换。"""
        if not self._entries:
            return
        lines = [entry.to_json() for entry in sorted(self._entries.values(), key=lambda e: e.rel_path)]
        atomic_write_text(self.path, "\n".join(lines) + "\n")

    # ------------------------------------------------------------------ 统计
    def count(self, *, stage: str, status: str) -> int:
        field_name = f"{stage}_status"
        return sum(1 for entry in self._entries.values() if getattr(entry, field_name) == status)

    def reset_ocr(self, entries: Iterable[FileEntry]) -> None:
        for entry in entries:
            entry.ocr_status = STATUS_PENDING
            entry.ocr_error = ""
            entry.ocr_at = ""
            self.save(entry)

    def reset_vlm(self, entries: Iterable[FileEntry]) -> None:
        for entry in entries:
            entry.vlm_status = STATUS_PENDING
            entry.vlm_error = ""
            entry.vlm_at = ""
            self.save(entry)
