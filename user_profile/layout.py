"""从 OCR 版面坐标判断聊天气泡的左右归属。

源事件库的 ``facts`` 把聊天里出现的文字都可能标成“机主发送”，但截图里
左侧白色气泡是对方、右侧绿色气泡才是机主。这里只读取既有 OCR 结果的文字块
坐标（``data/ocr_result/<source_key>.md``），做保守的左右判断：

* 只用已有 OCR，不重新跑模型；
* 找不到文本或坐标居中时返回 ``unknown``，不臆造归属；
* 右侧才可作为机主发送的直接支持；左侧内容不能升级为机主动作。

该判断是派生证据，不修改源事件库；冲突会记录在画像覆盖说明中。
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OCR_DIR = ROOT / "data" / "ocr_result"

_BLOCK_RE = re.compile(
    r"^\d{4}\s*\|\s*\[x=(\d+),y=(\d+),(\d+)×(\d+)\]\s*\|\s*score=[\d.]+\s*(.*)$"
)
_SIZE_RE = re.compile(r"Image Size:\s*(\d+)[×x](\d+)")
_lock = threading.Lock()
_cache: dict[str, dict[str, Any]] = {}


@dataclass
class OcrBlock:
    text: str
    x: int
    y: int
    width: int
    height: int

    @property
    def center(self) -> float:
        return self.x + self.width / 2


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "")).strip()


def load_layout(source_key: str, ocr_dir: Path | None = None) -> dict[str, Any]:
    key = str(source_key or "").strip()
    if not key:
        return {"blocks": [], "width": 0, "height": 0, "available": False}
    cache_key = f"{ocr_dir or OCR_DIR}|{key}"
    with _lock:
        if cache_key in _cache:
            return _cache[cache_key]
    directory = Path(ocr_dir) if ocr_dir else OCR_DIR
    path = directory / f"{key}.md"
    result = {"blocks": [], "width": 0, "height": 0, "available": False}
    if path.is_file():
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            text = ""
        size = _SIZE_RE.search(text)
        width = int(size.group(1)) if size else 0
        height = int(size.group(2)) if size else 0
        blocks: list[OcrBlock] = []
        for line in text.splitlines():
            match = _BLOCK_RE.match(line.strip())
            if not match:
                continue
            x, y, w, h = (int(match.group(i)) for i in range(1, 5))
            content = match.group(5).strip()
            if not content:
                continue
            blocks.append(OcrBlock(content, x, y, w, h))
        import re as _re
        stamp_re = _re.compile(r"(上午|下午|昨天|前天|\d{1,2}月\d{1,2}日|\d{1,2}:\d{2})")
        stamps = [
            block for block in blocks
            if width and block.x > width * 0.75 and stamp_re.search(block.text)
        ]
        result = {
            "blocks": blocks, "width": width, "height": height,
            "available": bool(blocks and width),
            "chat_list": len(stamps) >= 3,
        }
    with _lock:
        _cache[cache_key] = result
    return result


def bubble_color(image_path: str | Path | None, block: OcrBlock) -> dict[str, Any]:
    """读取文字块区域的主色，区分绿色/粉色机主气泡与白色对方气泡。"""
    if not image_path:
        return {"color": "unknown"}
    path = Path(image_path)
    if not path.is_file():
        return {"color": "unknown"}
    try:
        from PIL import Image

        with Image.open(path) as image:
            image = image.convert("RGB")
            left = max(0, block.x + 3)
            top = max(0, block.y + 3)
            right = min(image.width, block.x + block.width - 3)
            bottom = min(image.height, block.y + block.height - 3)
            if right <= left or bottom <= top:
                return {"color": "unknown"}
            crop = image.crop((left, top, right, bottom))
            pixels = list(crop.getdata())
    except Exception:  # noqa: BLE001
        return {"color": "unknown"}
    bright = [pixel for pixel in pixels if sum(pixel) / 3 > 150]
    if not bright:
        return {"color": "unknown"}
    r = sum(pixel[0] for pixel in bright) / len(bright)
    g = sum(pixel[1] for pixel in bright) / len(bright)
    b = sum(pixel[2] for pixel in bright) / len(bright)
    if g - r > 18 and g - b > 20:
        color = "green"
    elif r - g > 7 and b - g >= -2 and r > 225:
        color = "pink"
    elif max(r, g, b) - min(r, g, b) < 14:
        color = "neutral"
    else:
        color = "unknown"
    return {"color": color, "mean": [round(r, 1), round(g, 1), round(b, 1)]}


def side_for_text(source_key: str, text: str, *, ocr_dir: Path | None = None,
                  image_path: str | Path | None = None) -> dict[str, Any]:
    """返回 ``right/left/unknown`` 及匹配到的文字块。"""
    layout = load_layout(source_key, ocr_dir)
    body = _norm(text)
    if not layout["available"] or len(body) < 2:
        return {"side": "unknown", "matched": None, "width": layout["width"]}
    if layout.get("chat_list"):
        # 聊天列表的最后一句话/预览不是气泡，不能按左右推断发送方。
        return {"side": "unknown", "matched": None, "width": layout["width"],
                "chat_list": True}
    width = layout["width"]
    candidates = []
    for block in layout["blocks"]:
        norm = _norm(block.text)
        if not norm:
            continue
        if norm in body or body in norm:
            candidates.append(block)
    if not candidates:
        return {"side": "unknown", "matched": None, "width": width}
    block = max(candidates, key=lambda item: (len(_norm(item.text)), item.width))
    center_ratio = block.center / width if width else 0.5
    right_edge_ratio = (block.x + block.width) / width if width else 0.5
    color = bubble_color(image_path, block)
    if color.get("color") in {"green", "pink"}:
        side = "right"
    elif color.get("color") == "neutral":
        side = "left"
    elif center_ratio >= 0.55 and right_edge_ratio >= 0.65:
        side = "right"
    elif center_ratio <= 0.45 or right_edge_ratio <= 0.60:
        side = "left"
    else:
        side = "unknown"
    return {
        "side": side,
        "matched": block.text,
        "x": block.x, "width": block.width,
        "center_ratio": round(center_ratio, 3),
        "right_edge_ratio": round(right_edge_ratio, 3),
        "image_width": width,
        "bubble_color": color.get("color"),
        "bubble_mean": color.get("mean"),
    }


__all__ = ["OcrBlock", "load_layout", "side_for_text"]
