"""证据图片：缩略图缓存、原图按需、VLM 送图预处理。

* 以 SHA-256 为内容地址，服务端只允许读取源证据池内的文件；
* 缩略图落 ``data/retrieval/thumbnails/<sha>/w<width>.jpg``，原子写入；
* 查看器先加载缩略图，点开原图再请求 ``/api/media/.../image``；
* VLM 送图按配置 scale=0.5 / JPEG90，单次最多两张。
"""

from __future__ import annotations

import io
import os
import threading
from pathlib import Path
from typing import Any

from PIL import Image

from retrieval.config import RetrievalConfig
from retrieval.source import SourceReader

_ALLOWED_WIDTHS = (160, 240, 320, 480, 720, 960)
_lock = threading.Lock()


class MediaUnavailable(RuntimeError):
    pass


def thumbnail_path(config: RetrievalConfig, sha256: str, width: int) -> Path:
    return config.thumbnails_dir / sha256[:2] / sha256 / f"w{width}.jpg"


def ensure_thumbnail(config: RetrievalConfig, source: SourceReader, sha256: str, width: int = 320) -> Path:
    sha = (sha256 or "").strip().lower()
    if len(sha) != 64:
        raise MediaUnavailable("非法证据哈希")
    width = min(_ALLOWED_WIDTHS, key=lambda item: abs(item - int(width or 320)))
    target = thumbnail_path(config, sha, width)
    if target.is_file() and target.stat().st_size > 0:
        return target
    original = source.evidence_path(sha)
    if original is None:
        raise MediaUnavailable("证据文件不存在或不在允许的证据池内")
    with _lock:
        if target.is_file() and target.stat().st_size > 0:
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with Image.open(original) as image:
                image = image.convert("RGB")
                if image.width > width:
                    height = max(1, round(image.height * width / image.width))
                    image = image.resize((width, height), Image.Resampling.LANCZOS)
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=86, optimize=True)
                data = buffer.getvalue()
        except Exception as exc:  # noqa: BLE001
            raise MediaUnavailable(f"缩略图生成失败：{exc}") from exc
        tmp = target.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_bytes(data)
        tmp.replace(target)
    return target


def original_path(source: SourceReader, sha256: str) -> Path:
    path = source.evidence_path(sha256)
    if path is None:
        raise MediaUnavailable("证据文件不存在或不在允许的证据池内")
    return path


def encode_for_vlm(
    config: RetrievalConfig, source: SourceReader, sha256: str, *, max_side: int | None = None
) -> str | None:
    """返回 Ollama images 字段所需的纯 base64；失败返回 None（不阻断文字回答）。"""
    path = source.evidence_path(sha256)
    if path is None:
        return None
    try:
        from tools.imaging import prepare_image

        encoded = prepare_image(
            path,
            scale=float(config.vlm.get("image_scale", 0.5)),
            jpeg_quality=int(config.vlm.get("image_quality", 90)),
            max_side=max_side,
        )
        return encoded.to_base64()
    except Exception:  # noqa: BLE001
        return None


def media_info(config: RetrievalConfig, source: SourceReader, sha256: str) -> dict[str, Any]:
    path = source.evidence_path(sha256)
    if path is None:
        return {"available": False}
    try:
        with Image.open(path) as image:
            width, height = image.size
    except Exception:  # noqa: BLE001
        width = height = None
    return {
        "available": True,
        "sha256": sha256,
        "bytes": path.stat().st_size,
        "width": width,
        "height": height,
        "original_url": f"/api/media/{sha256}/image",
        "thumbnail_url": f"/api/media/{sha256}/thumbnail?w=320",
    }


__all__ = [
    "ensure_thumbnail",
    "original_path",
    "encode_for_vlm",
    "media_info",
    "MediaUnavailable",
]
