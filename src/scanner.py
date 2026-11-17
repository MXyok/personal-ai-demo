"""图片扫描：递归建立图片清单，记录路径、尺寸、格式、大小、修改时间与哈希。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from PIL import Image

from .utils import SUPPORTED_IMAGE_SUFFIXES, human_bytes, sha256_file


@dataclass
class ImageRecord:
    """一张待处理图片的静态信息。"""

    path: Path
    rel_path: str            # 相对 raw_img 的路径，用 "/" 分隔，作为唯一标识
    name: str
    suffix: str
    size_bytes: int
    mtime: float
    width: int | None = None
    height: int | None = None
    image_format: str | None = None
    sha256: str = ""
    readable: bool = True
    error: str = ""

    @property
    def stem(self) -> str:
        return self.path.stem

    @property
    def size_text(self) -> str:
        if self.width and self.height:
            return f"{self.width}×{self.height}"
        return "未知"

    @property
    def rel_no_suffix(self) -> str:
        return str(Path(self.rel_path).with_suffix(""))

    def as_dict(self) -> dict:
        return {
            "rel_path": self.rel_path,
            "path": str(self.path),
            "name": self.name,
            "suffix": self.suffix,
            "size_bytes": self.size_bytes,
            "mtime": self.mtime,
            "width": self.width,
            "height": self.height,
            "format": self.image_format,
            "sha256": self.sha256,
            "readable": self.readable,
            "error": self.error,
        }


def _read_image_header(path: Path) -> tuple[int | None, int | None, str | None, str]:
    """只读文件头获取尺寸和格式，不完整解码，避免大图占用内存。"""
    try:
        with Image.open(path) as img:
            return img.width, img.height, (img.format or "").lower() or None, ""
    except Exception as exc:  # noqa: BLE001 - 损坏图片不应中断扫描
        return None, None, None, f"{exc.__class__.__name__}: {exc}"


def _iter_files(root: Path, recursive: bool) -> Iterator[Path]:
    if recursive:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for filename in sorted(filenames):
                if filename.startswith("."):
                    continue
                yield Path(dirpath) / filename
    else:
        for item in sorted(root.iterdir()):
            if item.is_file() and not item.name.startswith("."):
                yield item


def scan_images(
    root: str | Path,
    *,
    recursive: bool = True,
    compute_hash: bool = True,
) -> list[ImageRecord]:
    """扫描目录，返回按相对路径稳定排序的图片清单。"""

    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"图片目录不存在：{root_path}")

    records: list[ImageRecord] = []
    for path in _iter_files(root_path, recursive):
        if path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
            continue
        try:
            stat = path.stat()
        except OSError as exc:  # 文件在扫描过程中消失
            records.append(
                ImageRecord(
                    path=path,
                    rel_path=path.relative_to(root_path).as_posix(),
                    name=path.name,
                    suffix=path.suffix.lower(),
                    size_bytes=0,
                    mtime=0.0,
                    readable=False,
                    error=f"{exc.__class__.__name__}: {exc}",
                )
            )
            continue

        width, height, fmt, err = _read_image_header(path)
        digest = ""
        if compute_hash:
            try:
                digest = sha256_file(path)
            except OSError as exc:
                err = err or f"{exc.__class__.__name__}: {exc}"

        records.append(
            ImageRecord(
                path=path,
                rel_path=path.relative_to(root_path).as_posix(),
                name=path.name,
                suffix=path.suffix.lower(),
                size_bytes=stat.st_size,
                mtime=stat.st_mtime,
                width=width,
                height=height,
                image_format=fmt,
                sha256=digest,
                readable=not err,
                error=err,
            )
        )

    records.sort(key=lambda item: item.rel_path)
    return records


def summarize(records: list[ImageRecord]) -> str:
    total_bytes = sum(item.size_bytes for item in records)
    broken = [item for item in records if not item.readable]
    return (
        f"共发现 {len(records)} 张图片（{human_bytes(total_bytes)}），"
        f"其中可正常读取 {len(records) - len(broken)} 张，损坏/不可读 {len(broken)} 张"
    )
