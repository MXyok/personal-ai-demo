"""通用工具函数：原子写、哈希、时间格式化、文件名解析等。"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

#: 支持扫描的图片扩展名（含大小写）
SUPPORTED_IMAGE_SUFFIXES: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
)

#: 从文件名中识别采集时间，例如 ``20261027_1714_20.jpg`` / ``screenshot_20261109_200001.png``
_TIME_PATTERN = re.compile(
    r"(?P<y>20\d{2})[-_]?(?P<m>0[1-9]|1[0-2])[-_]?(?P<d>0[1-9]|[12]\d|3[01])"
    r"[_\- T]?(?P<H>[01]\d|2[0-3])[-_:]?(?P<M>[0-5]\d)(?:[-_:]?(?P<S>[0-5]\d))?"
)


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def atomic_write_text(path: str | Path, content: str, encoding: str = "utf-8") -> Path:
    """先写临时文件再原子替换，避免中断产生半截文件。"""
    target = Path(path)
    ensure_dir(target.parent)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def format_duration(seconds: float | None) -> str:
    if seconds is None or seconds != seconds or seconds < 0:  # NaN / 负数
        return "--:--:--"
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_eta(done: int, total: int, avg_seconds: float) -> str:
    if done <= 0 or total <= 0 or avg_seconds <= 0:
        return "--:--:--"
    remaining = max(0, total - done) * avg_seconds
    return format_duration(remaining)


def parse_capture_time(name: str) -> str:
    """从文件名推断采集时间；无法判断时返回 ``未提供``。

    仅做格式还原，不猜测时区；返回 ``YYYY-MM-DD HH:MM:SS``。
    """
    stem = Path(name).name
    match = _TIME_PATTERN.search(stem)
    if not match:
        return "未提供"
    parts = {key: int(value) for key, value in match.groupdict().items() if value is not None}
    try:
        stamp = datetime(
            parts["y"], parts["m"], parts["d"], parts["H"], parts["M"], parts.get("S", 0)
        )
    except ValueError:
        return "未提供"
    return stamp.strftime("%Y-%m-%d %H:%M:%S")


def truncate(text: str, limit: int = 200) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def iter_chunks(items: Iterable, size: int):
    """按批切分迭代器，避免一次性把全部数据读进内存。"""
    batch: list = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def human_bytes(num: int) -> str:
    value = float(num)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f}{unit}" if unit != "B" else f"{int(value)}B"
        value /= 1024
    return f"{value:.1f}TB"


def timestamp_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def seconds_to_clock(seconds: float) -> str:
    return str(timedelta(seconds=int(max(0, seconds))))
