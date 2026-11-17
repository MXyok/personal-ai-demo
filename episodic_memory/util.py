"""通用工具：时间、ID、JSON、文本归一化与向量计算。"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence
from uuid import uuid4
from zoneinfo import ZoneInfo

DEFAULT_TZ = ZoneInfo("Asia/Shanghai")

_PUNCT = re.compile(r"[\s\u3000!-/:-@\[-`{-~，。！？、；：（）【】《》〈〉“”‘’…—·]+")


def tzinfo(name: str | None) -> ZoneInfo:
    try:
        return ZoneInfo(str(name or "Asia/Shanghai"))
    except Exception:  # noqa: BLE001
        return DEFAULT_TZ


def now_iso(tz: ZoneInfo | None = None) -> str:
    return datetime.now(tz or DEFAULT_TZ).isoformat(timespec="seconds")


def parse_iso(value: str) -> datetime:
    """解析 ISO 时间；无时区时按 Asia/Shanghai 解释。"""
    text = str(value).strip().replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=DEFAULT_TZ)
    return parsed


def to_epoch(value: str | datetime) -> float:
    moment = parse_iso(value) if isinstance(value, str) else value
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=DEFAULT_TZ)
    return moment.timestamp()


def format_ts(value: str | float | datetime, tz: ZoneInfo | None = None) -> str:
    if isinstance(value, str):
        moment = parse_iso(value)
    elif isinstance(value, (int, float)):
        moment = datetime.fromtimestamp(value, tz or DEFAULT_TZ)
    else:
        moment = value
    return moment.astimezone(tz or DEFAULT_TZ).strftime("%Y-%m-%d %H:%M:%S")


def iso_at(epoch: float, tz: ZoneInfo | None = None) -> str:
    return datetime.fromtimestamp(epoch, tz or DEFAULT_TZ).isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex[:16]}"


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def truncate(text: Any, limit: int = 200) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: max(0, limit - 1)] + "…"


def normalize_entity(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).strip().lower()
    value = _PUNCT.sub("", value)
    return value[:80]


def chunked(items: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    size = max(1, int(size))
    for start in range(0, len(items), size):
        yield items[start:start + size]


def cosine_scores(matrix: Any, vector: Any) -> Any:
    """归一化向量矩阵与查询向量的余弦相似度（numpy）。"""
    import numpy as np

    if matrix is None or vector is None:
        return np.zeros(0, dtype="float32")
    mat = np.asarray(matrix, dtype="float32")
    vec = np.asarray(vector, dtype="float32").reshape(-1)
    if mat.ndim != 2 or mat.shape[0] == 0:
        return np.zeros(mat.shape[0] if mat.ndim == 2 else 0, dtype="float32")
    denom = (np.linalg.norm(mat, axis=1) * (np.linalg.norm(vec) or 1.0))
    denom[denom == 0] = 1.0
    return (mat @ vec) / denom


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


__all__ = [
    "DEFAULT_TZ", "chunked", "cosine_scores", "format_ts", "iso_at", "json_dumps",
    "new_id", "normalize_entity", "now_iso", "parse_iso", "sha256_bytes", "sha256_text",
    "to_epoch", "truncate", "utc_now", "tzinfo",
]
