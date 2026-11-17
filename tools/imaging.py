"""图片本地预处理：按比例降低分辨率并编码为 JPEG 字节。

设计约束：

* **分辨率减半在本地完成**：手机截图原始尺寸通常是 1080×2400 ~ 1440×3200 量级，
  直接上传会带来双倍的传输开销与视觉 token 开销。这里在发送前按比例重采样
  （默认 0.5，即分辨率减半），重采样只发生在内存中，不修改、不覆盖原始图片。
* **不落盘**：编码结果保存在内存里，随 HTTP 请求体直接发送给远程服务；
  远程 OCR / VLM 服务只做推理并返回结果，不保存任何图片或文本数据。

本模块只提供“把一张图变成可以发送的 JPEG 字节”这一件事，OCR 与 VLM 两个
调用接口（``ocr.py`` / ``vlm.py``）都复用它，保证两边发送的图片口径一致。
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Union

from PIL import Image, ImageOps

ImageSource = Union[str, Path, bytes]


class ImagePrepError(RuntimeError):
    """图片无法读取或无法编码时抛出。"""


@dataclass(frozen=True)
class EncodedImage:
    """准备好发送的一张图片。"""

    data: bytes           # JPEG 字节
    width: int            # 发送尺寸
    height: int
    original_width: int   # 原始尺寸
    original_height: int
    scale: float          # 实际缩放比例（1.0 表示未缩放）
    mime: str = "image/jpeg"

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    @property
    def original_size(self) -> tuple[int, int]:
        return self.original_width, self.original_height

    @property
    def bytes_len(self) -> int:
        return len(self.data)

    def to_base64(self) -> str:
        """Ollama 的 images 字段需要不带 data URL 前缀的纯 base64。"""
        return base64.b64encode(self.data).decode("ascii")

    def to_data_url(self) -> str:
        return f"data:{self.mime};base64,{self.to_base64()}"

    def describe_scale(self) -> str:
        if abs(self.scale - 0.5) < 1e-6:
            return "一半"
        return f"{self.scale:g} 倍"


def _open_image(source: ImageSource) -> Image.Image:
    if isinstance(source, (bytes, bytearray)):
        try:
            img = Image.open(io.BytesIO(bytes(source)))
            img.load()
        except Exception as exc:  # noqa: BLE001 - 统一抛出可读错误
            raise ImagePrepError(f"无法解码图片字节：{exc}") from exc
        return img

    path = Path(source)
    if not path.is_file():
        raise ImagePrepError(f"图片不存在：{path}")
    try:
        img = Image.open(path)
        img.load()
    except Exception as exc:  # noqa: BLE001
        raise ImagePrepError(f"无法解码图片 {path}：{exc}") from exc
    return img


def prepare_image(
    source: ImageSource,
    *,
    scale: float = 0.5,
    jpeg_quality: int = 90,
    max_side: int | None = None,
) -> EncodedImage:
    """把图片按 ``scale`` 缩放（0.5 = 分辨率减半）并编码为 JPEG。

    参数
    ----
    source:
        图片路径，或图片的原始字节；不会被修改。
    scale:
        缩放比例。``0.5`` 表示宽高各减半（总像素变为 1/4），与优化建议一致。
    jpeg_quality:
        JPEG 质量，默认 90，兼顾体积与 OCR / VLM 可读性。
    max_side:
        可选的长边上限（像素）。仅用于极端分辨率图片的兜底保护，命中时会
        在结果中记录实际比例。
    """

    if not 0 < scale <= 1.0:
        raise ValueError(f"scale 必须在 (0, 1] 之间，收到 {scale!r}")

    img = _open_image(source)
    img = ImageOps.exif_transpose(img)  # 尊重手机照片的 EXIF 方向

    original_width, original_height = img.size
    if original_width <= 0 or original_height <= 0:
        raise ImagePrepError("图片尺寸非法")

    target_w = max(1, int(round(original_width * scale)))
    target_h = max(1, int(round(original_height * scale)))

    if max_side and max(target_w, target_h) > max_side:
        shrink = max_side / float(max(target_w, target_h))
        target_w = max(1, int(round(target_w * shrink)))
        target_h = max(1, int(round(target_h * shrink)))

    actual_scale = target_w / float(original_width)
    if (target_w, target_h) != (original_width, original_height):
        img = img.resize((target_w, target_h), Image.LANCZOS)

    if img.mode in ("RGBA", "LA", "P"):
        # 截图里可能带透明通道，压到白底避免 JPEG 出现黑块
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[-1])
        img = background
    elif img.mode != "RGB":
        img = img.convert("RGB")

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    return EncodedImage(
        data=buf.getvalue(),
        width=target_w,
        height=target_h,
        original_width=original_width,
        original_height=original_height,
        scale=actual_scale,
    )
